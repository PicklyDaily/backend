from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only when torch is absent
    torch = None

from .config import SETTINGS
from .schemas import LLMSessionState, SessionState


class StateRepository:
    def __init__(self) -> None:
        self.state_path = SETTINGS.state_dir / "hybrid_state.pt"
        self.session_log_path = SETTINGS.state_dir / "session_logs.jsonl"

    def save_model_state(self, payload: Dict[str, Any]) -> None:
        if torch is None:
            raise RuntimeError("torch is required to save legacy model state.")
        torch.save(payload, self.state_path)

    def load_model_state(self) -> Dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        if torch is None:
            raise RuntimeError("torch is required to load legacy model state.")
        return torch.load(self.state_path, map_location="cpu")

    def append_session_log(self, row: Dict[str, Any]) -> None:
        with self.session_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def serialize_session(self, session: Any) -> Dict[str, Any]:
        if isinstance(session, LLMSessionState):
            pending_question = None
            if session.pending_question is not None:
                pending_question = {
                    "id": session.pending_question.id,
                    "text": session.pending_question.text,
                    "options": [asdict(option) for option in session.pending_question.options],
                    "short_rationale": session.pending_question.short_rationale,
                    "target_uncertainty": session.pending_question.target_uncertainty,
                    "question_type": session.pending_question.question_type,
                }
            return {
                "session_id": session.session_id,
                "user_id": session.user_id,
                "user_locale": session.user_locale,
                "asked_count": session.asked_count,
                "intro_index": session.intro_index,
                "question_phase": session.question_phase,
                "rule_question_index": session.rule_question_index,
                "narrowing_questions_answered": session.narrowing_questions_answered,
                "finished": session.finished,
                "pending_question": pending_question,
                "answers": [asdict(answer) for answer in session.answers],
                "recommendations": [item.model_dump() for item in session.recommendations],
                "confidence_score": session.confidence_score,
                "last_decision_summary": session.last_decision_summary,
                "last_feedback_summary": session.last_feedback_summary,
                "compact_summary": session.compact_summary,
                "prefetch_generation": session.prefetch_generation,
                "prefetched_decisions": {
                    key: {
                        "generation": value.generation,
                        "source_question_id": value.source_question_id,
                        "answer_id": value.answer_id,
                        "status": value.status,
                        "result_type": value.result_type,
                        "question_id": value.question.id if value.question else None,
                        "error": value.error,
                        "error_kind": value.error_kind,
                    }
                    for key, value in session.prefetched_decisions.items()
                },
                "in_flight_jobs": dict(session.in_flight_jobs),
                "fallback_question_ids_asked": list(session.fallback_question_ids_asked),
            }
        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "asked_question_ids": list(session.asked_question_ids),
            "answers": [asdict(answer) for answer in session.answers],
            "recommended_food_ids": list(session.recommended_food_ids),
            "finished": session.finished,
            "last_question_id": session.last_question_id,
            "llm_constraints": session.llm_constraints,
        }
