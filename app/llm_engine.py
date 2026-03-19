from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid
from concurrent.futures import Executor, Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from .config import SETTINGS
from .llm_client import (
    LLMConfigurationError,
    LLMServiceError,
    OpenAICompatibleLLMClient,
    ToolCallResult,
)
from .persistence import StateRepository
from .schemas import (
    AnswerOptionResponse,
    DynamicAnswer,
    DynamicQuestion,
    DynamicQuestionOption,
    FeedbackResponse,
    LLMSessionState,
    PrefetchedDecision,
    QuestionResponse,
    RecommendationItemResponse,
    SessionTurnResponse,
)


LOGGER = logging.getLogger(__name__)

MAX_DYNAMIC_OPTIONS = 5
FAST_PATH_QUESTION_COUNT = 4


class SessionValidationError(ValueError):
    pass


class ToolValidationError(ValueError):
    pass


class QuestionToolOption(BaseModel):
    id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    description: Optional[str] = None

    @field_validator("id", "label")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("blank text is not allowed")
        return value

    @field_validator("description")
    @classmethod
    def strip_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        return value or None


class AskNextQuestionPayload(BaseModel):
    question_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    options: List[QuestionToolOption] = Field(..., min_length=2, max_length=MAX_DYNAMIC_OPTIONS)
    short_rationale: str = Field(..., min_length=1)
    target_uncertainty: str = Field(..., min_length=1)

    @field_validator("question_id", "text", "short_rationale", "target_uncertainty")
    @classmethod
    def normalize_text_fields(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("blank text is not allowed")
        return value


class RecommendationToolItem(BaseModel):
    menu_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    satisfaction_probability: int = Field(..., ge=0, le=100)
    reason: str = Field(..., min_length=1)

    @field_validator("menu_id", "name", "reason")
    @classmethod
    def normalize_text_fields(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("blank text is not allowed")
        return value


class FinishRecommendationPayload(BaseModel):
    confidence_score: int = Field(..., ge=0, le=100)
    recommendations: List[RecommendationToolItem] = Field(..., min_length=3, max_length=3)
    decision_summary: str = Field(..., min_length=1)

    @field_validator("decision_summary")
    @classmethod
    def normalize_summary(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("blank text is not allowed")
        return value


ASK_NEXT_QUESTION_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_next_question",
        "description": "Ask the single next multiple-choice question needed to reduce uncertainty.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "question_id": {"type": "string", "description": "Stable ASCII id for this question."},
                "text": {"type": "string", "description": "Question text shown to the user."},
                "short_rationale": {
                    "type": "string",
                    "description": "Short hidden server summary of why this question reduces uncertainty.",
                },
                "target_uncertainty": {
                    "type": "string",
                    "description": "What unknown preference this question is trying to resolve.",
                },
                "options": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": MAX_DYNAMIC_OPTIONS,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["id", "label"],
                    },
                },
            },
            "required": ["question_id", "text", "options", "short_rationale", "target_uncertainty"],
        },
    },
}


FINISH_RECOMMENDATION_TOOL = {
    "type": "function",
    "function": {
        "name": "finish_recommendation",
        "description": "Finish the session with exactly three menu recommendations.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "confidence_score": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "How confident you are that the top recommendation matches the user.",
                },
                "decision_summary": {
                    "type": "string",
                    "description": "Short summary of the decisive user preferences.",
                },
                "recommendations": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "menu_id": {"type": "string"},
                            "name": {"type": "string"},
                            "satisfaction_probability": {"type": "integer", "minimum": 0, "maximum": 100},
                            "reason": {"type": "string"},
                        },
                        "required": ["menu_id", "name", "satisfaction_probability", "reason"],
                    },
                },
            },
            "required": ["confidence_score", "recommendations", "decision_summary"],
        },
    },
}


FIXED_INTRO_QUESTIONS: List[DynamicQuestion] = [
    DynamicQuestion(
        id="intro_party_size",
        text="몇 명이서 먹어요?",
        options=[
            DynamicQuestionOption(id="solo", label="혼자"),
            DynamicQuestionOption(id="duo", label="2명"),
            DynamicQuestionOption(id="small_group", label="3~4명"),
            DynamicQuestionOption(id="large_group", label="5명 이상"),
        ],
        short_rationale="식사 인원을 먼저 확인해 추천 범위를 크게 좁힌다.",
        target_uncertainty="dining_party_size",
        question_type="intro_fixed",
    ),
    DynamicQuestion(
        id="intro_meal_time",
        text="언제 먹는 식사예요?",
        options=[
            DynamicQuestionOption(id="breakfast", label="아침"),
            DynamicQuestionOption(id="lunch", label="점심"),
            DynamicQuestionOption(id="dinner", label="저녁"),
            DynamicQuestionOption(id="late_night", label="야식"),
        ],
        short_rationale="식사 시간을 확인해 메뉴 범위와 무게감을 조정한다.",
        target_uncertainty="meal_time",
        question_type="intro_fixed",
    ),
    DynamicQuestion(
        id="intro_meal_weight",
        text="오늘은 얼마나 가볍게 먹고 싶어요?",
        options=[
            DynamicQuestionOption(id="light", label="가볍게"),
            DynamicQuestionOption(id="medium", label="적당히"),
            DynamicQuestionOption(id="heavy", label="든든하게"),
        ],
        short_rationale="사용자가 원하는 포만감을 먼저 파악한다.",
        target_uncertainty="meal_weight",
        question_type="intro_fixed",
    ),
]

FAST_BREAKFAST_STRUCTURE_QUESTION = DynamicQuestion(
    id="fast_breakfast_structure",
    text="주식 느낌은 어느 쪽이 더 끌려요?",
    options=[
        DynamicQuestionOption(id="rice_based", label="밥류"),
        DynamicQuestionOption(id="noodle_based", label="면류"),
        DynamicQuestionOption(id="bread_based", label="빵·샌드위치류"),
        DynamicQuestionOption(id="no_preference", label="상관없어요"),
        DynamicQuestionOption(id="not_sure", label="모르겠어요"),
    ],
    short_rationale="아침 식사에서는 주식 형태가 추천 범위를 빠르게 줄인다.",
    target_uncertainty="breakfast_structure",
    question_type="intuitive_context",
)

FAST_SOUP_PREFERENCE_QUESTION = DynamicQuestion(
    id="fast_soup_preference",
    text="국물은 어느 쪽이 더 좋아요?",
    options=[
        DynamicQuestionOption(id="soup_yes", label="국물 있는 거"),
        DynamicQuestionOption(id="soup_no", label="국물 없는 거"),
        DynamicQuestionOption(id="no_preference", label="상관없어요"),
        DynamicQuestionOption(id="not_sure", label="모르겠어요"),
    ],
    short_rationale="점심, 저녁, 야식은 국물 여부가 큰 갈림길이 된다.",
    target_uncertainty="soup_preference",
    question_type="intuitive_sensory",
)

FAST_PATH_INDEX_BY_ID = {
    "intro_party_size": 1,
    "intro_meal_time": 2,
    "intro_meal_weight": 3,
    "fast_breakfast_structure": 4,
    "fast_soup_preference": 4,
}


class LLMConversationEngine:
    def __init__(
        self,
        client: Optional[OpenAICompatibleLLMClient] = None,
        repo: Optional[StateRepository] = None,
        stop_threshold: int = SETTINGS.llm_stop_threshold,
        min_questions: int = SETTINGS.llm_min_questions,
        max_questions: int = SETTINGS.llm_max_questions,
        live_timeout_ms: int = SETTINGS.llm_live_timeout_ms,
        prefetch_enabled: bool = SETTINGS.llm_prefetch_enabled,
        prefetch_workers: int = SETTINGS.llm_prefetch_workers,
        executor: Optional[Executor] = None,
    ) -> None:
        self.client = client or OpenAICompatibleLLMClient()
        self.repo = repo or StateRepository()
        self.stop_threshold = stop_threshold
        self.min_questions = max(min_questions, FAST_PATH_QUESTION_COUNT)
        self.max_questions = max(max_questions, FAST_PATH_QUESTION_COUNT)
        self.live_timeout_ms = live_timeout_ms
        self.prefetch_enabled = prefetch_enabled
        self.sessions: Dict[str, LLMSessionState] = {}
        self._lock = threading.RLock()
        self._prefetch_futures: Dict[str, Future[Any]] = {}
        self._owns_executor = executor is None
        self.executor: Executor = executor or ThreadPoolExecutor(
            max_workers=max(1, prefetch_workers),
            thread_name_prefix="pickly-prefetch",
        )
        self.metrics: Dict[str, Any] = {
            "prefetch_hit_count": 0,
            "prefetch_miss_count": 0,
            "fallback_count": 0,
            "live_llm_count": 0,
            "last_live_llm_duration_ms": None,
            "last_question_transition_ms": None,
        }

    def start_session(self, user_id: str, user_locale: str = "ko-KR") -> SessionTurnResponse:
        session = LLMSessionState(session_id=str(uuid.uuid4()), user_id=user_id, user_locale=user_locale)
        self._refresh_compact_summary(session)
        self._set_pending_question(session, self._intro_question(0), schedule_prefetch=False)
        with self._lock:
            self.sessions[session.session_id] = session
        return self._question_turn_response(session)

    def answer(self, session_id: str, question_id: str, answer_id: str) -> SessionTurnResponse:
        started_at = time.perf_counter()
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionValidationError(f"Unknown session_id: {session_id}")
        if session.finished:
            raise SessionValidationError("Session is already finished.")
        if session.pending_question is None:
            raise SessionValidationError("There is no pending question for this session.")
        if session.pending_question.id != question_id:
            raise SessionValidationError(
                f"Expected answer for question {session.pending_question.id}, got {question_id}."
            )

        current_question = session.pending_question
        selected_option = self._find_option(current_question, answer_id)
        if selected_option is None:
            raise SessionValidationError(f"Invalid answer_id {answer_id} for question {question_id}.")

        current_generation = session.prefetch_generation
        self._apply_answer(session, current_question, selected_option)

        if current_question.question_type == "intro_fixed":
            session.intro_index += 1
            if session.intro_index < len(FIXED_INTRO_QUESTIONS):
                self._set_pending_question(session, self._intro_question(session.intro_index), schedule_prefetch=False)
                return self._finish_question_response(session, started_at)

            session.question_phase = "narrowing"
            self._set_pending_question(session, self._fast_question_four(session), schedule_prefetch=self.prefetch_enabled)
            return self._finish_question_response(session, started_at)

        if session.asked_count >= self.max_questions:
            finish_payload = self._request_finish(session, force_finish=True, max_attempts=2)
            response = self._finalize_session(session, finish_payload)
            self._observe_question_transition(started_at)
            return response

        action = self._resolve_post_answer_action(
            session=session,
            current_question=current_question,
            answer_id=selected_option.id,
            generation=current_generation,
        )
        if isinstance(action, DynamicQuestion):
            self._set_pending_question(session, action, schedule_prefetch=self.prefetch_enabled)
            return self._finish_question_response(session, started_at)

        response = self._finalize_session(session, action)
        self._observe_question_transition(started_at)
        return response

    def feedback(
        self,
        session_id: str,
        rating: int,
        feedback_text: Optional[str] = None,
        accepted_menu_id: Optional[str] = None,
        rejected_menu_id: Optional[str] = None,
    ) -> FeedbackResponse:
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionValidationError(f"Unknown session_id: {session_id}")
        if not session.recommendations:
            raise SessionValidationError("No recommendation has been generated for this session yet.")

        self._invalidate_prefetch(session)

        top_menu_id = session.recommendations[0].menu_id
        accepted_menu_id = accepted_menu_id or top_menu_id
        rejected_menu_id = rejected_menu_id or top_menu_id

        if rating >= 4:
            summary = f"{accepted_menu_id} 추천을 만족으로 기록했습니다."
            self.repo.append_session_log(
                {
                    "type": "feedback_positive",
                    "session": self.repo.serialize_session(session),
                    "rating": rating,
                    "accepted_menu_id": accepted_menu_id,
                    "feedback_text": feedback_text or "",
                }
            )
            return FeedbackResponse(
                session_id=session_id,
                rating=rating,
                accepted=True,
                summary=summary,
                extracted_constraints={"accepted_menu_id": accepted_menu_id},
            )

        if not (feedback_text or "").strip():
            raise SessionValidationError("feedback_text is required when rating is 3 or below.")

        refined_payload = self._request_refinement(
            session=session,
            feedback_text=feedback_text.strip(),
            rejected_menu_id=rejected_menu_id,
            max_attempts=2,
        )
        recommendations = self._to_recommendations(refined_payload)
        session.recommendations = recommendations
        session.confidence_score = refined_payload.confidence_score
        session.last_feedback_summary = refined_payload.decision_summary

        self.repo.append_session_log(
            {
                "type": "feedback_negative",
                "session": self.repo.serialize_session(session),
                "rating": rating,
                "rejected_menu_id": rejected_menu_id,
                "feedback_text": feedback_text,
                "decision_summary": refined_payload.decision_summary,
                "retried_recommendations": [item.model_dump() for item in recommendations],
            }
        )
        return FeedbackResponse(
            session_id=session_id,
            rating=rating,
            accepted=False,
            summary="불만족 피드백을 반영해 추천 3개를 다시 생성했습니다.",
            retried_recommendations=recommendations,
            extracted_constraints={
                "rejected_menu_id": rejected_menu_id,
                "feedback_text": feedback_text,
                "decision_summary": refined_payload.decision_summary,
            },
        )

    @property
    def prefetch_queue_depth(self) -> int:
        with self._lock:
            return len(self._prefetch_futures)

    def _intro_question(self, index: int) -> DynamicQuestion:
        return self._clone_question(FIXED_INTRO_QUESTIONS[index])

    def _fast_question_four(self, session: LLMSessionState) -> DynamicQuestion:
        meal_time = self._answer_id_for_target(session, "meal_time")
        if meal_time == "breakfast":
            return self._clone_question(FAST_BREAKFAST_STRUCTURE_QUESTION)
        return self._clone_question(FAST_SOUP_PREFERENCE_QUESTION)

    def _clone_question(self, template: DynamicQuestion) -> DynamicQuestion:
        return DynamicQuestion(
            id=template.id,
            text=template.text,
            options=[
                DynamicQuestionOption(id=option.id, label=option.label, description=option.description)
                for option in template.options
            ],
            short_rationale=template.short_rationale,
            target_uncertainty=template.target_uncertainty,
            question_type=template.question_type,
        )

    def _find_option(self, question: DynamicQuestion, answer_id: str) -> Optional[DynamicQuestionOption]:
        for option in question.options:
            if option.id == answer_id:
                return option
        return None

    def _apply_answer(
        self,
        session: LLMSessionState,
        current_question: DynamicQuestion,
        selected_option: DynamicQuestionOption,
    ) -> None:
        session.answers.append(
            DynamicAnswer(
                question_id=current_question.id,
                question_text=current_question.text,
                answer_id=selected_option.id,
                answer_label=selected_option.label,
                target_uncertainty=current_question.target_uncertainty,
                question_type=current_question.question_type,
            )
        )
        session.asked_count += 1
        session.pending_question = None

        if current_question.question_type in {"intuitive_context", "intuitive_sensory"}:
            session.narrowing_questions_answered += 1
            session.question_phase = "narrowing"
        if current_question.question_type == "abstract_category":
            session.question_phase = "category"

        self._refresh_compact_summary(session)

    def _set_pending_question(
        self,
        session: LLMSessionState,
        question: DynamicQuestion,
        schedule_prefetch: bool,
    ) -> None:
        self._invalidate_prefetch(session)
        session.pending_question = question
        session.rule_question_index = FAST_PATH_INDEX_BY_ID.get(question.id, 0)
        if question.question_type == "intro_fixed":
            session.question_phase = "intro"
        elif question.question_type == "abstract_category":
            session.question_phase = "category"
        else:
            session.question_phase = "narrowing"

        session.prefetch_generation += 1
        self._refresh_compact_summary(session)

        if schedule_prefetch and self.prefetch_enabled and self._prefetch_supported(question):
            self._schedule_prefetch_for_question(session, question)

    def _invalidate_prefetch(self, session: LLMSessionState) -> None:
        with self._lock:
            keys = list(session.in_flight_jobs.keys())
            for key in keys:
                future = self._prefetch_futures.pop(key, None)
                if future is not None and not future.done():
                    future.cancel()
            session.prefetched_decisions = {}
            session.in_flight_jobs = {}

    def _prefetch_supported(self, question: DynamicQuestion) -> bool:
        if question.id in {"intro_party_size", "intro_meal_time", "intro_meal_weight"}:
            return False
        return len(question.options) <= MAX_DYNAMIC_OPTIONS

    def _schedule_prefetch_for_question(self, session: LLMSessionState, question: DynamicQuestion) -> None:
        generation = session.prefetch_generation
        session_snapshot = copy.deepcopy(session)
        for option in question.options:
            key = self._prefetch_key(question.id, option.id, generation)
            with self._lock:
                session.prefetched_decisions[key] = PrefetchedDecision(
                    key=key,
                    generation=generation,
                    source_question_id=question.id,
                    answer_id=option.id,
                    status="running",
                )
                session.in_flight_jobs[key] = "running"
            future = self.executor.submit(
                self._prefetch_worker,
                session_snapshot,
                question.id,
                option.id,
            )
            with self._lock:
                self._prefetch_futures[key] = future
            future.add_done_callback(
                lambda finished, key=key, session_id=session.session_id, generation=generation: self._store_prefetch_result(
                    session_id,
                    generation,
                    key,
                    finished,
                )
            )

    def _prefetch_worker(
        self,
        session_snapshot: LLMSessionState,
        question_id: str,
        answer_id: str,
    ) -> Dict[str, Any]:
        session = copy.deepcopy(session_snapshot)
        if session.pending_question is None or session.pending_question.id != question_id:
            raise SessionValidationError("Prefetch snapshot lost its pending question.")
        selected_option = self._find_option(session.pending_question, answer_id)
        if selected_option is None:
            raise SessionValidationError(f"Invalid prefetch answer_id {answer_id} for question {question_id}.")

        current_question = session.pending_question
        self._apply_answer(session, current_question, selected_option)

        if session.asked_count >= self.max_questions:
            finish_payload = self._request_finish(session, force_finish=True, max_attempts=2)
            return {"result_type": "finish", "payload": finish_payload.model_dump()}

        action = self._request_decision(session, allow_finish=True, max_attempts=2)
        if isinstance(action, DynamicQuestion):
            return {"result_type": "question", "question": action}
        return {"result_type": "finish", "payload": action.model_dump()}

    def _store_prefetch_result(
        self,
        session_id: str,
        generation: int,
        key: str,
        future: Future[Any],
    ) -> None:
        session = self.sessions.get(session_id)
        if session is None:
            return

        with self._lock:
            self._prefetch_futures.pop(key, None)
            session.in_flight_jobs.pop(key, None)
            if generation != session.prefetch_generation:
                return

        try:
            raw_result = future.result()
        except LLMConfigurationError as exc:
            self._store_prefetch_error(session, generation, key, str(exc), "configuration")
            return
        except (LLMServiceError, ToolValidationError, ValidationError, SessionValidationError) as exc:
            self._store_prefetch_error(session, generation, key, str(exc), "service")
            return
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._store_prefetch_error(session, generation, key, str(exc), "unknown")
            return

        result_type = raw_result["result_type"]
        with self._lock:
            if generation != session.prefetch_generation:
                return
            entry = session.prefetched_decisions.get(key)
            if entry is None:
                return
            entry.status = "ready"
            entry.result_type = result_type
            if result_type == "question":
                entry.question = raw_result["question"]
                entry.finish_payload = None
            else:
                entry.question = None
                entry.finish_payload = raw_result["payload"]

    def _store_prefetch_error(
        self,
        session: LLMSessionState,
        generation: int,
        key: str,
        message: str,
        kind: str,
    ) -> None:
        with self._lock:
            if generation != session.prefetch_generation:
                return
            entry = session.prefetched_decisions.get(key)
            if entry is None:
                return
            entry.status = "error"
            entry.error = message
            entry.error_kind = kind

    def _prefetch_key(self, question_id: str, answer_id: str, generation: int) -> str:
        return f"{question_id}:{answer_id}:{generation}"

    def _resolve_post_answer_action(
        self,
        session: LLMSessionState,
        current_question: DynamicQuestion,
        answer_id: str,
        generation: int,
    ) -> DynamicQuestion | FinishRecommendationPayload:
        budget_sec = max(self.live_timeout_ms / 1000.0, 0.05)
        prefetched = self._consume_prefetched_action(session, current_question, answer_id, generation, budget_sec)
        if prefetched is not None:
            if isinstance(prefetched, DynamicQuestion) and prefetched.id.startswith("fallback_"):
                self.metrics["prefetch_miss_count"] += 1
                self.metrics["fallback_count"] += 1
                self._log_event("prefetch_miss", session_id=session.session_id, question_id=current_question.id, answer_id=answer_id)
                self._log_event("fallback_used", session_id=session.session_id, question_id=current_question.id)
            else:
                self.metrics["prefetch_hit_count"] += 1
                self._log_event("prefetch_hit", session_id=session.session_id, question_id=current_question.id, answer_id=answer_id)
            return prefetched

        self.metrics["prefetch_miss_count"] += 1
        self._log_event("prefetch_miss", session_id=session.session_id, question_id=current_question.id, answer_id=answer_id)

        started_at = time.perf_counter()
        try:
            action = self._request_decision(
                session,
                allow_finish=True,
                max_attempts=1,
                client_timeout_sec=budget_sec,
            )
        except LLMConfigurationError:
            raise
        except LLMServiceError:
            action = self._fallback_question(session)
            self.metrics["fallback_count"] += 1
            self._log_event("fallback_used", session_id=session.session_id, question_id=current_question.id)
        finally:
            duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
            self.metrics["live_llm_count"] += 1
            self.metrics["last_live_llm_duration_ms"] = duration_ms
            self._log_event("live_llm_duration_ms", session_id=session.session_id, duration_ms=duration_ms)

        return action

    def _consume_prefetched_action(
        self,
        session: LLMSessionState,
        current_question: DynamicQuestion,
        answer_id: str,
        generation: int,
        budget_sec: float,
    ) -> Optional[DynamicQuestion | FinishRecommendationPayload]:
        key = self._prefetch_key(current_question.id, answer_id, generation)
        entry = session.prefetched_decisions.get(key)
        if entry is None:
            return None

        if entry.status == "ready":
            return self._prefetched_entry_to_action(entry)

        if entry.status == "error":
            if entry.error_kind == "configuration":
                raise LLMConfigurationError(entry.error or "LLM prefetch configuration error.")
            return None

        future = self._prefetch_futures.get(key)
        if future is None:
            return None

        try:
            future.result(timeout=budget_sec)
        except FutureTimeoutError:
            return self._fallback_question(session)
        except LLMConfigurationError as exc:
            raise exc
        except Exception:
            return None

        refreshed = session.prefetched_decisions.get(key)
        if refreshed is None:
            return None
        if refreshed.status == "ready":
            return self._prefetched_entry_to_action(refreshed)
        if refreshed.status == "error" and refreshed.error_kind == "configuration":
            raise LLMConfigurationError(refreshed.error or "LLM prefetch configuration error.")
        return None

    def _prefetched_entry_to_action(
        self,
        entry: PrefetchedDecision,
    ) -> DynamicQuestion | FinishRecommendationPayload:
        if entry.result_type == "question" and entry.question is not None:
            return copy.deepcopy(entry.question)
        if entry.result_type == "finish" and entry.finish_payload is not None:
            return FinishRecommendationPayload.model_validate(entry.finish_payload)
        raise LLMServiceError("Prefetched decision was incomplete.")

    def _fallback_question(self, session: LLMSessionState) -> DynamicQuestion:
        used_question_ids = {answer.question_id for answer in session.answers}
        if session.pending_question is not None:
            used_question_ids.add(session.pending_question.id)
        for question in self._fallback_candidates(session):
            if question.id in used_question_ids or question.id in session.fallback_question_ids_asked:
                continue
            session.fallback_question_ids_asked.append(question.id)
            return question
        session.fallback_question_ids_asked.append("fallback_flavor_profile")
        return self._fallback_flavor_profile_question()

    def _fallback_candidates(self, session: LLMSessionState) -> List[DynamicQuestion]:
        meal_time = self._answer_id_for_target(session, "meal_time")
        candidates: List[DynamicQuestion] = []
        if meal_time != "breakfast":
            candidates.append(self._fallback_soup_question())
            candidates.append(self._fallback_staple_type_question())
        else:
            candidates.append(self._fallback_staple_type_question())
            candidates.append(self._fallback_soup_question())
        candidates.append(self._fallback_flavor_profile_question())
        candidates.append(self._fallback_texture_question())
        return candidates

    def _fallback_staple_type_question(self) -> DynamicQuestion:
        return DynamicQuestion(
            id="fallback_staple_type",
            text="주식 느낌은 어느 쪽이 더 끌려요?",
            options=[
                DynamicQuestionOption(id="rice_based", label="밥류"),
                DynamicQuestionOption(id="noodle_based", label="면류"),
                DynamicQuestionOption(id="bread_based", label="빵·샌드위치류"),
                DynamicQuestionOption(id="no_preference", label="상관없어요"),
                DynamicQuestionOption(id="not_sure", label="모르겠어요"),
            ],
            short_rationale="주식 형태를 넓게 묻는 fallback 질문이다.",
            target_uncertainty="staple_type",
            question_type="intuitive_context",
        )

    def _fallback_soup_question(self) -> DynamicQuestion:
        return DynamicQuestion(
            id="fallback_soup_question",
            text="국물은 어느 쪽이 더 좋아요?",
            options=[
                DynamicQuestionOption(id="soup_yes", label="국물 있는 거"),
                DynamicQuestionOption(id="soup_no", label="국물 없는 거"),
                DynamicQuestionOption(id="no_preference", label="상관없어요"),
                DynamicQuestionOption(id="not_sure", label="모르겠어요"),
            ],
            short_rationale="아침 이후에도 부담 없이 답할 수 있는 넓은 갈림길이다.",
            target_uncertainty="soup_preference",
            question_type="intuitive_sensory",
        )

    def _fallback_flavor_profile_question(self) -> DynamicQuestion:
        return DynamicQuestion(
            id="fallback_flavor_profile",
            text="맛 느낌은 어느 쪽이 더 끌려요?",
            options=[
                DynamicQuestionOption(id="clean", label="담백한 쪽"),
                DynamicQuestionOption(id="rich", label="진한 쪽"),
                DynamicQuestionOption(id="no_preference", label="상관없어요"),
                DynamicQuestionOption(id="not_sure", label="모르겠어요"),
            ],
            short_rationale="세부 취향이 없을 때도 답하기 쉬운 넓은 flavor 축이다.",
            target_uncertainty="broad_flavor_profile",
            question_type="intuitive_sensory",
        )

    def _fallback_texture_question(self) -> DynamicQuestion:
        return DynamicQuestion(
            id="fallback_texture",
            text="식감은 어느 쪽이 더 끌려요?",
            options=[
                DynamicQuestionOption(id="soft", label="부드러운 쪽"),
                DynamicQuestionOption(id="crisp", label="바삭한 쪽"),
                DynamicQuestionOption(id="no_preference", label="상관없어요"),
                DynamicQuestionOption(id="not_sure", label="모르겠어요"),
            ],
            short_rationale="큰 취향 축을 남긴 채 식감을 넓게 확인한다.",
            target_uncertainty="texture_preference",
            question_type="intuitive_context",
        )

    def _question_turn_response(self, session: LLMSessionState) -> SessionTurnResponse:
        if session.pending_question is None:
            raise SessionValidationError("Internal error: pending_question is missing.")
        return SessionTurnResponse(
            session_id=session.session_id,
            finished=False,
            question=self._question_response(session.pending_question),
            confidence_score=session.confidence_score,
            confidence_target=self.stop_threshold,
            asked_count=session.asked_count,
        )

    def _finish_question_response(self, session: LLMSessionState, started_at: float) -> SessionTurnResponse:
        response = self._question_turn_response(session)
        self._observe_question_transition(started_at)
        return response

    def _finalize_session(
        self,
        session: LLMSessionState,
        finish_payload: FinishRecommendationPayload,
    ) -> SessionTurnResponse:
        session.finished = True
        session.pending_question = None
        session.confidence_score = finish_payload.confidence_score
        session.last_decision_summary = finish_payload.decision_summary
        session.recommendations = self._to_recommendations(finish_payload)
        self._invalidate_prefetch(session)
        self.repo.append_session_log(
            {
                "type": "session_finished",
                "session": self.repo.serialize_session(session),
                "decision_summary": finish_payload.decision_summary,
                "recommendations": [item.model_dump() for item in session.recommendations],
            }
        )
        return SessionTurnResponse(
            session_id=session.session_id,
            finished=True,
            recommendations=session.recommendations,
            posterior_topk=session.recommendations,
            confidence_score=session.confidence_score,
            confidence_target=self.stop_threshold,
            asked_count=session.asked_count,
        )

    def _request_finish(
        self,
        session: LLMSessionState,
        force_finish: bool,
        max_attempts: int,
        client_timeout_sec: Optional[float] = None,
    ) -> FinishRecommendationPayload:
        result = self._run_tool_loop(
            session=session,
            allow_finish=True,
            force_finish=force_finish,
            max_attempts=max_attempts,
            client_timeout_sec=client_timeout_sec,
        )
        if not isinstance(result, FinishRecommendationPayload):
            raise LLMServiceError("LLM returned a question when a final recommendation was required.")
        return result

    def _request_refinement(
        self,
        session: LLMSessionState,
        feedback_text: str,
        rejected_menu_id: str,
        max_attempts: int,
    ) -> FinishRecommendationPayload:
        result = self._run_tool_loop(
            session=session,
            allow_finish=True,
            force_finish=True,
            refinement_feedback=feedback_text,
            rejected_menu_id=rejected_menu_id,
            refinement_only=True,
            max_attempts=max_attempts,
        )
        if not isinstance(result, FinishRecommendationPayload):
            raise LLMServiceError("LLM returned a question during refinement.")
        return result

    def _request_decision(
        self,
        session: LLMSessionState,
        allow_finish: bool,
        max_attempts: int,
        client_timeout_sec: Optional[float] = None,
    ) -> DynamicQuestion | FinishRecommendationPayload:
        return self._run_tool_loop(
            session=session,
            allow_finish=allow_finish,
            force_finish=False,
            max_attempts=max_attempts,
            client_timeout_sec=client_timeout_sec,
        )

    def _run_tool_loop(
        self,
        session: LLMSessionState,
        allow_finish: bool,
        force_finish: bool,
        max_attempts: int,
        refinement_feedback: Optional[str] = None,
        rejected_menu_id: Optional[str] = None,
        refinement_only: bool = False,
        client_timeout_sec: Optional[float] = None,
    ) -> DynamicQuestion | FinishRecommendationPayload:
        retry_note: Optional[str] = None
        tools = [FINISH_RECOMMENDATION_TOOL] if refinement_only else [ASK_NEXT_QUESTION_TOOL]
        if allow_finish and not refinement_only:
            tools.append(FINISH_RECOMMENDATION_TOOL)

        for attempt in range(max_attempts):
            messages = self._build_messages(
                session=session,
                allow_finish=allow_finish,
                force_finish=force_finish,
                refinement_feedback=refinement_feedback,
                rejected_menu_id=rejected_menu_id,
                retry_note=retry_note,
                refinement_only=refinement_only,
            )
            tool_call = self.client.create_tool_call(
                messages=messages,
                tools=tools,
                timeout_sec=client_timeout_sec,
            )
            try:
                return self._coerce_tool_call(
                    session=session,
                    tool_call=tool_call,
                    allow_finish=allow_finish,
                    force_finish=force_finish,
                    rejected_menu_id=rejected_menu_id,
                    refinement_only=refinement_only,
                )
            except (ToolValidationError, ValidationError) as exc:
                if attempt + 1 < max_attempts:
                    retry_note = str(exc)
                    continue
                raise LLMServiceError(f"LLM produced an invalid tool payload: {exc}") from exc

        raise LLMServiceError("LLM did not produce a usable tool response.")

    def _coerce_tool_call(
        self,
        session: LLMSessionState,
        tool_call: ToolCallResult,
        allow_finish: bool,
        force_finish: bool,
        rejected_menu_id: Optional[str],
        refinement_only: bool,
    ) -> DynamicQuestion | FinishRecommendationPayload:
        if tool_call.name == "ask_next_question":
            if refinement_only:
                raise ToolValidationError("Refinement must finish immediately without new questions.")
            payload = AskNextQuestionPayload.model_validate(tool_call.arguments)
            return self._validate_question_payload(session, payload, allow_finish=allow_finish, force_finish=force_finish)

        if tool_call.name == "finish_recommendation":
            if not allow_finish and not refinement_only:
                raise ToolValidationError("The session must ask a question instead of finishing.")
            payload = FinishRecommendationPayload.model_validate(tool_call.arguments)
            return self._validate_finish_payload(
                session,
                payload,
                force_finish=force_finish,
                rejected_menu_id=rejected_menu_id,
                refinement_only=refinement_only,
            )

        raise ToolValidationError(f"Unexpected tool name: {tool_call.name}")

    def _validate_question_payload(
        self,
        session: LLMSessionState,
        payload: AskNextQuestionPayload,
        allow_finish: bool,
        force_finish: bool,
    ) -> DynamicQuestion:
        del allow_finish
        if force_finish or session.asked_count >= self.max_questions:
            raise ToolValidationError("A final recommendation is required once max questions is reached.")
        if session.question_phase == "intro":
            raise ToolValidationError("The intro phase uses fixed server questions only.")

        used_question_ids = {answer.question_id for answer in session.answers}
        if payload.question_id in used_question_ids:
            raise ToolValidationError(f"Question id {payload.question_id} has already been used.")

        question_type = self._classify_question_payload(payload)
        if question_type == "intro_fixed":
            raise ToolValidationError("Fixed intro questions cannot be generated by the LLM.")
        if question_type == "abstract_category" and not self._category_question_allowed(session):
            raise ToolValidationError(
                "Category, cuisine, or ingredient questions are not allowed yet. Ask an easier intuitive question first."
            )
        if session.narrowing_questions_answered <= 2 and not self._is_good_early_llm_question(payload, question_type):
            raise ToolValidationError(
                "The first LLM-generated question after the fast path must stay broad and easy. "
                "Prefer soup/no soup, share style, staple type, meal purpose, or broad flavor profile before spice or narrow categories."
            )

        normalized_options = self._normalize_question_options(payload, question_type)
        if len(normalized_options) > MAX_DYNAMIC_OPTIONS:
            raise ToolValidationError("LLM-generated questions must fit within five options.")
        if question_type in {"intuitive_context", "intuitive_sensory"} and len(normalized_options) < 4:
            raise ToolValidationError("Follow-up intuitive questions must provide at least four usable choices.")

        return DynamicQuestion(
            id=payload.question_id,
            text=payload.text,
            options=[
                DynamicQuestionOption(id=option.id, label=option.label, description=option.description)
                for option in normalized_options
            ],
            short_rationale=payload.short_rationale,
            target_uncertainty=payload.target_uncertainty,
            question_type=question_type,
        )

    def _normalize_question_options(
        self,
        payload: AskNextQuestionPayload,
        question_type: str,
    ) -> List[QuestionToolOption]:
        options = list(payload.options)
        if len(options) > MAX_DYNAMIC_OPTIONS:
            raise ToolValidationError("LLM-generated questions must use at most five options.")

        if question_type in {"intuitive_context", "intuitive_sensory"} and not self._has_no_preference_option(options):
            if len(options) >= MAX_DYNAMIC_OPTIONS:
                raise ToolValidationError(
                    "Intuitive questions should leave room for an '상관없어요' option within the five-option cap."
                )
            options.append(
                QuestionToolOption(
                    id=self._unique_option_id(options, "no_preference"),
                    label="상관없어요",
                    description=None,
                )
            )

        if question_type != "intro_fixed" and not self._has_not_sure_option(options):
            if len(options) >= MAX_DYNAMIC_OPTIONS:
                raise ToolValidationError(
                    "Questions that may be hard to answer must leave room for a '모르겠어요' option within the five-option cap."
                )
            options.append(
                QuestionToolOption(
                    id=self._unique_option_id(options, "not_sure"),
                    label="모르겠어요",
                    description=None,
                )
            )

        if question_type == "abstract_category" and self._looks_like_cuisine_question(payload) and not self._has_southeast_asia_option(options):
            if len(options) >= MAX_DYNAMIC_OPTIONS:
                raise ToolValidationError(
                    "Cuisine-style questions must already leave room for Southeast Asian coverage within the five-option cap."
                )
            options.append(
                QuestionToolOption(
                    id=self._unique_option_id(options, "opt_southeast_asian"),
                    label="동남아",
                    description=None,
                )
            )

        if question_type == "abstract_category" and not self._has_no_match_option(options) and len(options) <= 3:
            options.append(
                QuestionToolOption(
                    id=self._unique_option_id(options, "no_match"),
                    label="딱 맞는 게 없음",
                    description=None,
                )
            )

        for option in options:
            if option.id in {"no_preference", "not_sure", "no_match"} or option.label in {"상관없어요", "모르겠어요", "딱 맞는 게 없음"}:
                option.description = None

        option_ids = [option.id for option in options]
        if len(option_ids) != len(set(option_ids)):
            raise ToolValidationError("Question option ids must remain unique after normalization.")

        return options

    def _classify_question_payload(self, payload: AskNextQuestionPayload) -> str:
        haystack = f"{payload.question_id} {payload.text} {payload.target_uncertainty}".lower()
        option_text = " ".join(f"{option.id} {option.label} {option.description or ''}" for option in payload.options).lower()
        combined = f"{haystack} {option_text}"

        if payload.question_id.startswith("intro_"):
            return "intro_fixed"
        if self._contains_any(
            combined,
            [
                "주재료",
                "재료",
                "단백질",
                "고기 종류",
                "요리 유형",
                "음식 유형",
                "카테고리",
                "계열",
                "나라",
                "국가",
                "cuisine",
                "protein",
                "food type",
                "한식",
                "중식",
                "일식",
                "양식",
                "동남아",
                "돼지고기",
                "소고기",
                "닭고기",
                "해산물",
                "채소",
                "두부",
                "vegetarian",
                "seafood",
                "pork",
                "beef",
                "chicken",
            ],
        ):
            return "abstract_category"
        if self._contains_any(
            combined,
            [
                "끼니",
                "간식",
                "술안주",
                "안주",
                "배달",
                "포장",
                "회식",
                "혼밥",
                "분위기",
                "해장",
                "속 편",
                "속편",
                "목적",
                "상황",
                "나눠먹",
                "1인 1메뉴",
                "밥류",
                "면류",
                "빵",
                "샌드위치",
                "occasion",
                "meal",
                "snack",
            ],
        ):
            return "intuitive_context"
        return "intuitive_sensory"

    def _is_good_early_llm_question(self, payload: AskNextQuestionPayload, question_type: str) -> bool:
        if question_type not in {"intuitive_context", "intuitive_sensory"}:
            return False

        combined = (
            f"{payload.question_id} {payload.text} {payload.target_uncertainty} "
            + " ".join(f"{option.id} {option.label} {option.description or ''}" for option in payload.options)
        ).lower()
        if self._contains_any(
            combined,
            [
                "매운",
                "맵기",
                "spice",
                "spicy",
                "hot",
                "mild",
                "medium",
                "temperature",
                "뜨끈",
                "시원",
                "차가운",
                "따뜻",
                "온도",
            ],
        ):
            return False

        broad_keywords = [
            "국물",
            "밥류",
            "면류",
            "빵",
            "샌드위치",
            "담백",
            "진한",
            "깔끔",
            "flavor",
            "식감",
            "부드러운",
            "바삭한",
            "texture",
        ]
        return self._contains_any(combined, broad_keywords)

    def _looks_like_cuisine_question(self, payload: AskNextQuestionPayload) -> bool:
        haystack = f"{payload.text} {payload.target_uncertainty}".lower()
        cuisine_keywords = [
            "요리",
            "음식 유형",
            "음식종류",
            "종류",
            "카테고리",
            "계열",
            "cuisine",
            "food type",
        ]
        option_text = " ".join(option.label.lower() for option in payload.options)
        region_markers = ["한식", "중식", "일식", "양식", "korean", "chinese", "japanese", "western"]
        return any(keyword in haystack for keyword in cuisine_keywords) or any(marker in option_text for marker in region_markers)

    def _has_southeast_asia_option(self, options: List[QuestionToolOption]) -> bool:
        keywords = ["동남아", "베트남", "태국", "southeast", "seasia"]
        return any(any(keyword in f"{option.id} {option.label} {option.description or ''}".lower() for keyword in keywords) for option in options)

    def _has_no_preference_option(self, options: List[QuestionToolOption]) -> bool:
        keywords = ["상관없", "아무거나", "둘다괜찮", "다괜찮", "no preference", "either"]
        known_ids = {"no_preference", "either", "no_pref"}
        return any(
            option.id.lower() in known_ids or any(keyword in f"{option.id} {option.label} {option.description or ''}".lower() for keyword in keywords)
            for option in options
        )

    def _has_not_sure_option(self, options: List[QuestionToolOption]) -> bool:
        keywords = ["모르겠", "잘모르", "애매", "not sure", "not_sure"]
        known_ids = {"not_sure", "unsure", "dont_know"}
        return any(
            option.id.lower() in known_ids or any(keyword in f"{option.id} {option.label} {option.description or ''}".lower() for keyword in keywords)
            for option in options
        )

    def _has_no_match_option(self, options: List[QuestionToolOption]) -> bool:
        keywords = ["딱 맞는 게 없음", "기타", "다른", "없음", "other", "no match", "something else"]
        known_ids = {"no_match", "other", "opt_other", "something_else"}
        return any(
            option.id.lower() in known_ids or any(keyword in f"{option.id} {option.label} {option.description or ''}".lower() for keyword in keywords)
            for option in options
        )

    def _contains_any(self, haystack: str, keywords: List[str]) -> bool:
        return any(keyword in haystack for keyword in keywords)

    def _unique_option_id(self, options: List[QuestionToolOption], base_id: str) -> str:
        existing = {option.id for option in options}
        if base_id not in existing:
            return base_id
        suffix = 2
        while f"{base_id}_{suffix}" in existing:
            suffix += 1
        return f"{base_id}_{suffix}"

    def _category_question_allowed(self, session: LLMSessionState) -> bool:
        if session.question_phase == "intro":
            return False
        if session.asked_count < FAST_PATH_QUESTION_COUNT:
            return False
        if session.narrowing_questions_answered < 2:
            return False

        narrowing_answers = [
            answer for answer in session.answers if answer.question_type in {"intuitive_context", "intuitive_sensory"}
        ]
        if not narrowing_answers:
            return False
        if all(self._is_not_sure_answer(answer.answer_id, answer.answer_label) for answer in narrowing_answers[-2:]):
            return False
        if self._is_not_sure_answer(narrowing_answers[-1].answer_id, narrowing_answers[-1].answer_label):
            return False
        return True

    def _is_not_sure_answer(self, answer_id: str, answer_label: str) -> bool:
        haystack = f"{answer_id} {answer_label}".lower()
        return "not_sure" in haystack or "모르겠" in haystack or "잘모르" in haystack

    def _validate_finish_payload(
        self,
        session: LLMSessionState,
        payload: FinishRecommendationPayload,
        force_finish: bool,
        rejected_menu_id: Optional[str],
        refinement_only: bool,
    ) -> FinishRecommendationPayload:
        if not refinement_only and session.asked_count < self.min_questions:
            raise ToolValidationError(
                f"At least {self.min_questions} answered questions are required before finishing."
            )
        if not refinement_only and session.narrowing_questions_answered < 1:
            raise ToolValidationError("At least one intuitive narrowing question is required before finishing.")
        if (
            not refinement_only
            and not force_finish
            and session.asked_count < self.max_questions
            and payload.confidence_score < self.stop_threshold
        ):
            raise ToolValidationError(
                f"confidence_score must be at least {self.stop_threshold} before finishing early."
            )

        menu_ids = [item.menu_id for item in payload.recommendations]
        if len(menu_ids) != len(set(menu_ids)):
            raise ToolValidationError("Recommendation menu_ids must be unique.")
        if rejected_menu_id and rejected_menu_id in menu_ids:
            raise ToolValidationError("Refined recommendations must not repeat the rejected menu_id.")

        probs = [item.satisfaction_probability for item in payload.recommendations]
        if probs != sorted(probs, reverse=True):
            raise ToolValidationError("Recommendations must be sorted by satisfaction_probability descending.")

        return payload

    def _build_messages(
        self,
        session: LLMSessionState,
        allow_finish: bool,
        force_finish: bool,
        refinement_feedback: Optional[str],
        rejected_menu_id: Optional[str],
        retry_note: Optional[str],
        refinement_only: bool,
    ) -> List[Dict[str, str]]:
        used_question_ids = [answer.question_id for answer in session.answers]
        current_recommendations = [item.model_dump() for item in session.recommendations]
        rules = {
            "stop_threshold": self.stop_threshold,
            "min_questions": self.min_questions,
            "max_questions": self.max_questions,
            "allow_finish": allow_finish,
            "force_finish": force_finish,
            "refinement_only": refinement_only,
            "question_phase": session.question_phase,
            "rule_question_index": session.rule_question_index,
            "fast_path_question_count": FAST_PATH_QUESTION_COUNT,
            "used_question_ids": used_question_ids,
            "rejected_menu_id": rejected_menu_id,
            "category_question_allowed": self._category_question_allowed(session),
            "allowed_question_types": (
                ["intuitive_context", "intuitive_sensory", "abstract_category"]
                if self._category_question_allowed(session)
                else ["intuitive_context", "intuitive_sensory"]
            ),
        }
        context = {
            "user_locale": session.user_locale,
            "asked_count": session.asked_count,
            "narrowing_questions_answered": session.narrowing_questions_answered,
            "compact_summary": session.compact_summary,
            "current_recommendations": current_recommendations,
            "feedback_text": refinement_feedback,
        }
        system_prompt = (
            "You are Pickly's food recommendation conversation planner. "
            "Always respond with exactly one tool call and never write normal text. "
            "This product helps indecisive users choose food with minimal cognitive load. "
            "Keep questions short, broad-first, and easy to answer from instinct. "
            "Use realistic menu-level Korean recommendations unless the locale strongly suggests otherwise."
        )
        user_prompt = (
            "Conversation policy:\n"
            f"{json.dumps(rules, ensure_ascii=False, indent=2)}\n\n"
            "Conversation summary:\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
            "Question-writing rules:\n"
            "- The server already handled the fixed fast path. Do not recreate those questions.\n"
            "- Use 4 to 5 options and never exceed 5.\n"
            "- Keep the first LLM-generated question broad and easy; avoid spice, temperature, or narrow taxonomy too early.\n"
            "- Good broad axes include soup/no soup, staple type, broad flavor profile, and texture.\n"
            "- Avoid repeating the meaning of meal weight or dining party size with a different wording.\n"
            "- Category or ingredient questions are allowed only when the policy says so.\n"
            "- Intuitive questions should naturally leave room for both '상관없어요' and '모르겠어요'.\n"
            "- If you finish, return exactly three distinct menus sorted by independent satisfaction probability."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if retry_note:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous tool payload was invalid. Fix it and try again.\n"
                        f"Validation error: {retry_note}"
                    ),
                }
            )
        return messages

    def _refresh_compact_summary(self, session: LLMSessionState) -> None:
        intro_preferences: Dict[str, str] = {}
        broad_preferences: Dict[str, str] = {}
        recent_answers: List[Dict[str, str]] = []
        not_sure_targets: List[str] = []
        for answer in session.answers:
            if answer.question_type == "intro_fixed":
                intro_preferences[answer.target_uncertainty] = answer.answer_label
            else:
                broad_preferences[answer.target_uncertainty] = answer.answer_label
            recent_answers.append(
                {
                    "question_id": answer.question_id,
                    "target_uncertainty": answer.target_uncertainty,
                    "answer_label": answer.answer_label,
                }
            )
            if self._is_not_sure_answer(answer.answer_id, answer.answer_label):
                not_sure_targets.append(answer.target_uncertainty)

        session.compact_summary = {
            "intro_preferences": intro_preferences,
            "broad_preferences": broad_preferences,
            "recent_answers": recent_answers[-4:],
            "not_sure_targets": not_sure_targets[-4:],
            "remaining_broad_fallbacks": self._remaining_broad_fallback_ids(session),
        }

    def _remaining_broad_fallback_ids(self, session: LLMSessionState) -> List[str]:
        used_question_ids = {answer.question_id for answer in session.answers}
        if session.pending_question is not None:
            used_question_ids.add(session.pending_question.id)
        return [
            question.id
            for question in self._fallback_candidates(session)
            if question.id not in used_question_ids and question.id not in session.fallback_question_ids_asked
        ]

    def _answer_id_for_target(self, session: LLMSessionState, target_uncertainty: str) -> Optional[str]:
        for answer in reversed(session.answers):
            if answer.target_uncertainty == target_uncertainty:
                return answer.answer_id
        return None

    def _question_response(self, question: DynamicQuestion) -> QuestionResponse:
        return QuestionResponse(
            id=question.id,
            text=question.text,
            options=[
                AnswerOptionResponse(id=option.id, label=option.label, description=option.description)
                for option in question.options
            ],
            target_uncertainty=question.target_uncertainty,
        )

    def _to_recommendations(self, payload: FinishRecommendationPayload) -> List[RecommendationItemResponse]:
        recommendations: List[RecommendationItemResponse] = []
        for index, item in enumerate(payload.recommendations):
            recommendations.append(
                RecommendationItemResponse(
                    menu_id=item.menu_id,
                    name=item.name,
                    role="primary" if index == 0 else "alternate",
                    satisfaction_probability=item.satisfaction_probability,
                    reason=item.reason,
                )
            )
        return recommendations

    def _observe_question_transition(self, started_at: float) -> None:
        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)
        self.metrics["last_question_transition_ms"] = duration_ms
        self._log_event("question_transition_ms", duration_ms=duration_ms)

    def _log_event(self, event: str, **fields: Any) -> None:
        LOGGER.info("%s %s", event, json.dumps(fields, ensure_ascii=False, sort_keys=True))
