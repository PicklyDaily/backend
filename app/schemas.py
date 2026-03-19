from __future__ import annotations

from typing import List, Optional, Dict, Any, Literal
from dataclasses import dataclass, field
from pydantic import BaseModel, Field, model_validator


class StartSessionRequest(BaseModel):
    user_id: str = Field(..., description="Instagram user id or any external user id")
    user_locale: str = "ko-KR"


class AnswerRequest(BaseModel):
    session_id: str
    question_id: str
    answer_id: str


class FeedbackRequest(BaseModel):
    session_id: str
    rating: int = Field(..., ge=1, le=5, description="1-5 user satisfaction")
    feedback_text: Optional[str] = Field(None, description="Free-text dissatisfaction reason")
    accepted_menu_id: Optional[str] = None
    rejected_menu_id: Optional[str] = None
    accepted_food_id: Optional[str] = Field(None, description="Deprecated alias for accepted_menu_id")
    rejected_food_id: Optional[str] = Field(None, description="Deprecated alias for rejected_menu_id")

    @model_validator(mode="after")
    def normalize_menu_ids(self) -> "FeedbackRequest":
        if self.accepted_menu_id is None and self.accepted_food_id is not None:
            self.accepted_menu_id = self.accepted_food_id
        if self.rejected_menu_id is None and self.rejected_food_id is not None:
            self.rejected_menu_id = self.rejected_food_id
        return self


class AnswerOptionResponse(BaseModel):
    id: str
    label: str
    description: Optional[str] = None


class QuestionResponse(BaseModel):
    id: str
    text: str
    options: List[AnswerOptionResponse]
    target_uncertainty: Optional[str] = None


class RecommendationItemResponse(BaseModel):
    menu_id: str
    name: str
    role: Literal["primary", "alternate"]
    satisfaction_probability: int = Field(..., ge=0, le=100)
    reason: str


class SessionTurnResponse(BaseModel):
    session_id: str
    finished: bool
    question: Optional[QuestionResponse] = None
    recommendations: Optional[List[RecommendationItemResponse]] = None
    posterior_topk: Optional[List[RecommendationItemResponse]] = None
    confidence_score: Optional[int] = Field(None, ge=0, le=100)
    confidence_target: int = 85
    asked_count: int = 0
    debug: Optional[Dict[str, Any]] = None


class FeedbackResponse(BaseModel):
    session_id: str
    rating: int
    accepted: bool
    summary: str
    retried_recommendations: Optional[List[RecommendationItemResponse]] = None
    extracted_constraints: Optional[Dict[str, Any]] = None


@dataclass
class SessionAnswer:
    question_id: str
    answer_id: str


@dataclass
class SessionState:
    session_id: str
    user_id: str
    asked_question_ids: List[str] = field(default_factory=list)
    answers: List[SessionAnswer] = field(default_factory=list)
    recommended_food_ids: List[str] = field(default_factory=list)
    finished: bool = False
    last_question_id: Optional[str] = None
    llm_constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DynamicQuestionOption:
    id: str
    label: str
    description: Optional[str] = None


@dataclass
class DynamicQuestion:
    id: str
    text: str
    options: List[DynamicQuestionOption]
    short_rationale: str
    target_uncertainty: str
    question_type: Literal["intro_fixed", "intuitive_context", "intuitive_sensory", "abstract_category"]


@dataclass
class DynamicAnswer:
    question_id: str
    question_text: str
    answer_id: str
    answer_label: str
    target_uncertainty: str
    question_type: Literal["intro_fixed", "intuitive_context", "intuitive_sensory", "abstract_category"]


@dataclass
class PrefetchedDecision:
    key: str
    generation: int
    source_question_id: str
    answer_id: str
    status: Literal["running", "ready", "error"]
    result_type: Optional[Literal["question", "finish"]] = None
    question: Optional[DynamicQuestion] = None
    finish_payload: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_kind: Optional[Literal["configuration", "service", "unknown"]] = None


@dataclass
class LLMSessionState:
    session_id: str
    user_id: str
    user_locale: str = "ko-KR"
    asked_count: int = 0
    intro_index: int = 0
    question_phase: Literal["intro", "narrowing", "category"] = "intro"
    rule_question_index: int = 1
    narrowing_questions_answered: int = 0
    finished: bool = False
    pending_question: Optional[DynamicQuestion] = None
    answers: List[DynamicAnswer] = field(default_factory=list)
    recommendations: List[RecommendationItemResponse] = field(default_factory=list)
    confidence_score: Optional[int] = None
    last_decision_summary: Optional[str] = None
    last_feedback_summary: Optional[str] = None
    compact_summary: Dict[str, Any] = field(default_factory=dict)
    prefetch_generation: int = 0
    prefetched_decisions: Dict[str, PrefetchedDecision] = field(default_factory=dict)
    in_flight_jobs: Dict[str, str] = field(default_factory=dict)
    fallback_question_ids_asked: List[str] = field(default_factory=list)
