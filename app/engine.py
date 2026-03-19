from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .catalog import (
    FoodItem,
    Question,
    answer_index_maps,
    build_feature_matrix,
    food_name_lookup,
    load_catalog,
    seed_positive_counts,
)
from .config import SETTINGS
from .feedback_parser import FeedbackAnalyzer, StructuredFeedback
from .model import (
    QuestionConditionedAnswerModel,
    fine_tune_online,
    pretrain_with_soft_labels,
)
from .persistence import StateRepository
from .schemas import (
    AnswerOptionResponse,
    FeedbackResponse,
    QuestionResponse,
    RecommendationItemResponse,
    SessionAnswer,
    SessionState,
    SessionTurnResponse,
)


class PicklyAkinatorEngine:
    def __init__(self) -> None:
        self.foods, self.questions = load_catalog()
        self.food_idx = {food.id: idx for idx, food in enumerate(self.foods)}
        self.question_idx = {q.id: idx for idx, q in enumerate(self.questions)}
        self.answer_idx = answer_index_maps(self.questions)
        self.food_lookup = food_name_lookup(self.foods)
        self.food_features = build_feature_matrix(self.foods)

        answer_sizes = [len(q.answers) for q in self.questions]
        self.model = QuestionConditionedAnswerModel(
            input_dim=self.food_features.shape[1],
            answer_sizes=answer_sizes,
        )
        self.repo = StateRepository()
        self.feedback_analyzer = FeedbackAnalyzer(self.foods, self.questions)
        self.sessions: Dict[str, SessionState] = {}
        self.online_examples: List[Tuple[int, int, int, float]] = []

        state = self.repo.load_model_state()
        if state is not None:
            self.priors = state["priors"]
            self.positive_counts = state["positive_counts"]
            self.negative_counts = state["negative_counts"]
            self.model.load_state_dict(state["model_state_dict"])
        else:
            self.priors = torch.ones(len(self.foods), dtype=torch.float32)
            self.positive_counts = seed_positive_counts(self.foods, self.questions)
            self.negative_counts = [torch.zeros_like(t) for t in self.positive_counts]
            seed_probs = [counts / counts.sum(dim=-1, keepdim=True) for counts in self.positive_counts]
            pretrain_with_soft_labels(self.model, self.food_features, seed_probs)
            self._save_state()

        self._refresh_cache()

    def _save_state(self) -> None:
        self.repo.save_model_state(
            {
                "priors": self.priors,
                "positive_counts": self.positive_counts,
                "negative_counts": self.negative_counts,
                "model_state_dict": self.model.state_dict(),
            }
        )

    def _refresh_cache(self) -> None:
        with torch.no_grad():
            self.nn_probs = self.model.probs_all(self.food_features)
        self.count_probs = []
        self.hybrid_probs = []
        for pos, neg, nn_prob in zip(self.positive_counts, self.negative_counts, self.nn_probs):
            effective = torch.clamp(pos - SETTINGS.negative_penalty * neg, min=SETTINGS.min_prob)
            count_prob = effective / effective.sum(dim=-1, keepdim=True)
            hybrid = SETTINGS.count_mix_lambda * count_prob + (1.0 - SETTINGS.count_mix_lambda) * nn_prob
            hybrid = torch.clamp(hybrid, min=SETTINGS.min_prob)
            hybrid = hybrid / hybrid.sum(dim=-1, keepdim=True)
            self.count_probs.append(count_prob)
            self.hybrid_probs.append(hybrid)

    def _normalized_priors(self) -> torch.Tensor:
        priors = torch.clamp(self.priors, min=SETTINGS.min_prob)
        return priors / priors.sum()

    def _question_response(self, q: Question) -> QuestionResponse:
        return QuestionResponse(
            id=q.id,
            text=q.text,
            options=[AnswerOptionResponse(id=a.id, label=a.label) for a in q.answers],
        )

    def _constraint_payload(self, session: SessionState) -> Dict[str, Any]:
        return session.llm_constraints if session.llm_constraints else {}

    def _posterior(
        self,
        answers: Sequence[SessionAnswer],
        llm_constraints: Optional[Dict[str, Any]] = None,
        exclude_food_ids: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        logp = torch.log(self._normalized_priors())
        for item in answers:
            q_idx = self.question_idx[item.question_id]
            a_idx = self.answer_idx[item.question_id][item.answer_id]
            logp = logp + torch.log(self.hybrid_probs[q_idx][:, a_idx])

        constraints = llm_constraints or {}
        for c in constraints.get("must_include", []):
            q_idx = self.question_idx.get(c["question_id"])
            a_idx = self.answer_idx.get(c["question_id"], {}).get(c["answer_id"])
            if q_idx is None or a_idx is None:
                continue
            weight = float(c.get("weight", 1.0))
            logp = logp + weight * torch.log(self.hybrid_probs[q_idx][:, a_idx])

        for c in constraints.get("must_avoid", []):
            q_idx = self.question_idx.get(c["question_id"])
            a_idx = self.answer_idx.get(c["question_id"], {}).get(c["answer_id"])
            if q_idx is None or a_idx is None:
                continue
            weight = float(c.get("weight", 1.0))
            penalty = torch.clamp(1.0 - self.hybrid_probs[q_idx][:, a_idx], min=SETTINGS.min_prob)
            logp = logp + weight * torch.log(penalty)

        for food_id in constraints.get("food_boost_ids", []):
            idx = self.food_idx.get(food_id)
            if idx is not None:
                logp[idx] = logp[idx] + 1.1

        for food_id in exclude_food_ids or []:
            idx = self.food_idx.get(food_id)
            if idx is not None:
                logp[idx] = -1e9

        posterior = torch.softmax(logp, dim=0)
        return posterior

    def _entropy(self, prob: torch.Tensor) -> float:
        return float(-(prob * torch.log(torch.clamp(prob, min=SETTINGS.min_prob))).sum().item())

    def _select_next_question(self, session: SessionState) -> Question:
        posterior = self._posterior(session.answers, session.llm_constraints)
        asked = set(session.asked_question_ids)
        current_entropy = self._entropy(posterior)

        best_q = None
        best_ig = -1.0

        for q in self.questions:
            if q.id in asked:
                continue
            q_idx = self.question_idx[q.id]
            likelihoods = self.hybrid_probs[q_idx]
            p_answer = torch.matmul(posterior, likelihoods)
            expected_entropy = 0.0
            for a_idx in range(likelihoods.shape[1]):
                p_a = float(p_answer[a_idx].item())
                if p_a < 1e-8:
                    continue
                posterior_a = posterior * likelihoods[:, a_idx]
                posterior_a = posterior_a / posterior_a.sum()
                expected_entropy += p_a * self._entropy(posterior_a)
            ig = current_entropy - expected_entropy

            # Prefer non-redundant groups early in the session.
            used_groups = {self.questions[self.question_idx[qid]].group for qid in asked}
            if q.group in used_groups:
                ig *= 0.92
            if ig > best_ig:
                best_q = q
                best_ig = ig

        if best_q is None:
            remaining = [q for q in self.questions if q.id not in asked]
            if not remaining:
                return self.questions[0]
            return remaining[0]
        return best_q

    def _matches_answer(self, food: FoodItem, question_id: str, answer_id: str) -> bool:
        if question_id == "q_party":
            if answer_id == "solo":
                return food.min_party <= 1 <= food.max_party
            if answer_id == "duo":
                return food.min_party <= 2 <= food.max_party
            if answer_id == "group":
                return food.max_party >= 3
        if question_id == "q_diet":
            mapping = {"yes": food.diet >= 1, "neutral": True, "no": food.diet == 0}
            return mapping.get(answer_id, False)
        if question_id == "q_spicy":
            mapping = {"high": food.spicy == 2, "medium": food.spicy == 1, "low": food.spicy == 0}
            return mapping.get(answer_id, False)
        if question_id == "q_soup":
            mapping = {"yes": food.soup == 2, "neutral": True, "no": food.soup == 0}
            return mapping.get(answer_id, False)
        if question_id == "q_cuisine":
            return answer_id == "any" or food.cuisine == answer_id
        if question_id == "q_fullness":
            mapping = {"light": food.heaviness == 0, "medium": food.heaviness == 1, "heavy": food.heaviness == 2}
            return mapping.get(answer_id, False)
        if question_id == "q_base":
            return answer_id == "any" or food.base == answer_id or (answer_id == "rice" and food.base == "stew")
        if question_id == "q_temp":
            return answer_id == "any" or food.temperature == answer_id
        return False

    def _answer_label(self, question_id: str, answer_id: str) -> str:
        q = self.questions[self.question_idx[question_id]]
        for a in q.answers:
            if a.id == answer_id:
                return a.label
        return answer_id

    def _build_explanation(
        self,
        food: FoodItem,
        answers: Sequence[SessionAnswer],
        llm_constraints: Optional[Dict[str, Any]] = None,
    ) -> str:
        reasons: List[str] = []
        for item in answers:
            if self._matches_answer(food, item.question_id, item.answer_id):
                label = self._answer_label(item.question_id, item.answer_id)
                if item.question_id == "q_party":
                    reasons.append(f"{label}에 잘 맞음")
                elif item.question_id == "q_cuisine":
                    reasons.append(label)
                else:
                    reasons.append(label)
        constraints = llm_constraints or {}
        for c in constraints.get("must_include", []):
            if self._matches_answer(food, c["question_id"], c["answer_id"]):
                reasons.append(self._answer_label(c["question_id"], c["answer_id"]))
        for food_id in constraints.get("food_boost_ids", []):
            if food_id == food.id:
                reasons.append("피드백에서 직접 언급된 메뉴")
        unique_reasons: List[str] = []
        for r in reasons:
            if r not in unique_reasons:
                unique_reasons.append(r)
        unique_reasons = unique_reasons[:3]
        if not unique_reasons:
            unique_reasons = [food.description]
        return ", ".join(unique_reasons)

    def _recommendations_from_posterior(
        self,
        posterior: torch.Tensor,
        answers: Sequence[SessionAnswer],
        llm_constraints: Optional[Dict[str, Any]] = None,
        topk: int = 3,
    ) -> List[RecommendationItemResponse]:
        values, indices = torch.topk(posterior, k=min(topk, len(self.foods)))
        recs: List[RecommendationItemResponse] = []
        for rank, (score, idx) in enumerate(zip(values.tolist(), indices.tolist())):
            food = self.foods[idx]
            recs.append(
                RecommendationItemResponse(
                    menu_id=food.id,
                    name=food.name,
                    role="primary" if rank == 0 else "alternate",
                    satisfaction_probability=max(0, min(100, int(round(float(score) * 100)))),
                    reason=self._build_explanation(food, answers, llm_constraints),
                )
            )
        return recs

    def start_session(self, user_id: str) -> SessionTurnResponse:
        session_id = str(uuid.uuid4())
        session = SessionState(session_id=session_id, user_id=user_id)
        first_question = self._select_next_question(session)
        session.last_question_id = first_question.id
        self.sessions[session_id] = session
        return SessionTurnResponse(session_id=session_id, finished=False, question=self._question_response(first_question))

    def answer(self, session_id: str, question_id: str, answer_id: str) -> SessionTurnResponse:
        session = self.sessions.get(session_id)
        if session is None:
            raise ValueError(f"Unknown session_id: {session_id}")
        if session.finished:
            raise ValueError("Session is already finished.")
        if session.last_question_id and session.last_question_id != question_id:
            raise ValueError(f"Expected answer for question {session.last_question_id}, got {question_id}.")
        if answer_id not in self.answer_idx[question_id]:
            raise ValueError(f"Invalid answer_id {answer_id} for question {question_id}.")

        session.answers.append(SessionAnswer(question_id=question_id, answer_id=answer_id))
        if question_id not in session.asked_question_ids:
            session.asked_question_ids.append(question_id)

        posterior = self._posterior(session.answers, session.llm_constraints)
        max_prob = float(posterior.max().item())

        should_finish = len(session.answers) >= SETTINGS.max_questions or max_prob >= SETTINGS.stop_threshold
        if should_finish:
            session.finished = True
            recommendations = self._recommendations_from_posterior(posterior, session.answers, session.llm_constraints)
            session.recommended_food_ids = [r.menu_id for r in recommendations]
            self.repo.append_session_log(
                {
                    "type": "session_finished",
                    "session": self.repo.serialize_session(session),
                    "recommendations": [r.model_dump() for r in recommendations],
                }
            )
            return SessionTurnResponse(
                session_id=session_id,
                finished=True,
                recommendations=recommendations,
                posterior_topk=recommendations,
                debug={"top_posterior": round(max_prob, 4)},
            )

        next_question = self._select_next_question(session)
        session.last_question_id = next_question.id
        return SessionTurnResponse(
            session_id=session_id,
            finished=False,
            question=self._question_response(next_question),
            debug={"top_posterior": round(max_prob, 4)},
        )

    def _apply_positive_update(
        self,
        food_id: str,
        session: SessionState,
        rating: int,
    ) -> None:
        food_idx = self.food_idx[food_id]
        weight = 1.0 + 0.25 * max(rating - 4, 0)

        for item in session.answers:
            q_idx = self.question_idx[item.question_id]
            a_idx = self.answer_idx[item.question_id][item.answer_id]
            self.positive_counts[q_idx][food_idx, a_idx] += weight
            self.online_examples.append((food_idx, q_idx, a_idx, weight))

        for c in session.llm_constraints.get("must_include", []):
            q_idx = self.question_idx.get(c["question_id"])
            a_idx = self.answer_idx.get(c["question_id"], {}).get(c["answer_id"])
            if q_idx is None or a_idx is None:
                continue
            c_weight = float(c.get("weight", 1.0))
            self.positive_counts[q_idx][food_idx, a_idx] += c_weight
            self.online_examples.append((food_idx, q_idx, a_idx, c_weight))

        self.priors[food_idx] += 0.15 * weight

        if len(self.online_examples) >= SETTINGS.feedback_train_trigger:
            fine_tune_online(self.model, self.food_features, self.online_examples)
            self.online_examples.clear()

    def _apply_negative_update(self, food_id: str, session: SessionState) -> None:
        food_idx = self.food_idx[food_id]
        for item in session.answers:
            q_idx = self.question_idx[item.question_id]
            a_idx = self.answer_idx[item.question_id][item.answer_id]
            self.negative_counts[q_idx][food_idx, a_idx] += 1.0

    def _refined_recommendations(
        self,
        session: SessionState,
        analysis: StructuredFeedback,
        rejected_food_id: str,
    ) -> List[RecommendationItemResponse]:
        constraint_dict = analysis.to_dict()
        session.llm_constraints = constraint_dict
        exclude_ids = list({rejected_food_id, *session.recommended_food_ids[:1]})
        posterior = self._posterior(session.answers, session.llm_constraints, exclude_food_ids=exclude_ids)
        refined = self._recommendations_from_posterior(
            posterior=posterior,
            answers=session.answers,
            llm_constraints=session.llm_constraints,
            topk=3,
        )
        session.recommended_food_ids = [r.menu_id for r in refined]
        return refined

    def feedback(
        self,
        session_id: str,
        rating: int,
        feedback_text: Optional[str] = None,
        accepted_food_id: Optional[str] = None,
        rejected_food_id: Optional[str] = None,
    ) -> FeedbackResponse:
        session = self.sessions.get(session_id)
        if session is None:
            raise ValueError(f"Unknown session_id: {session_id}")
        if not session.recommended_food_ids:
            raise ValueError("No recommendation has been generated for this session yet.")

        default_top = session.recommended_food_ids[0]
        accepted_food_id = accepted_food_id or default_top
        rejected_food_id = rejected_food_id or default_top

        if rating >= 4:
            self._apply_positive_update(accepted_food_id, session, rating)
            self._refresh_cache()
            self._save_state()
            self.repo.append_session_log(
                {
                    "type": "feedback_positive",
                    "session": self.repo.serialize_session(session),
                    "rating": rating,
                    "accepted_food_id": accepted_food_id,
                    "feedback_text": feedback_text or "",
                }
            )
            name = self.foods[self.food_idx[accepted_food_id]].name
            summary = f"{name} 추천이 만족으로 기록되었고, 동일한 응답 패턴의 확률을 강화했습니다."
            return FeedbackResponse(
                session_id=session_id,
                rating=rating,
                accepted=True,
                summary=summary,
                extracted_constraints=session.llm_constraints or {},
            )

        self._apply_negative_update(rejected_food_id, session)
        analysis = self.feedback_analyzer.analyze(feedback_text or "")
        refined = self._refined_recommendations(session, analysis, rejected_food_id)
        self._refresh_cache()
        self._save_state()
        self.repo.append_session_log(
            {
                "type": "feedback_negative",
                "session": self.repo.serialize_session(session),
                "rating": rating,
                "rejected_food_id": rejected_food_id,
                "feedback_text": feedback_text or "",
                "analysis": analysis.to_dict(),
                "refined_recommendations": [r.model_dump() for r in refined],
            }
        )
        summary = (
            "불만족 피드백을 질문 응답 + 자유 문장으로 해석해 확률 분포를 보정했고, "
            "기존 추천을 제외한 2차 추천을 생성했습니다."
        )
        return FeedbackResponse(
            session_id=session_id,
            rating=rating,
            accepted=False,
            summary=summary,
            retried_recommendations=refined,
            extracted_constraints=analysis.to_dict(),
        )
