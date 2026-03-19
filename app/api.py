from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .config import SETTINGS
from .llm_client import LLMConfigurationError, LLMServiceError
from .llm_engine import LLMConversationEngine, SessionValidationError
from .schemas import (
    AnswerRequest,
    FeedbackRequest,
    FeedbackResponse,
    StartSessionRequest,
    SessionTurnResponse,
)

app = FastAPI(
    title="Pickly Akinator Backend",
    version="0.1.0",
    description="LLM tool-calling based food recommendation backend with dynamic questioning.",
)

ENGINE = LLMConversationEngine()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "engine": "llm_conversation",
        "llm_model": SETTINGS.llm_model,
        "llm_configured": SETTINGS.llm_enabled,
        "stop_threshold": SETTINGS.llm_stop_threshold,
        "max_questions": SETTINGS.llm_max_questions,
        "prefetch_enabled": SETTINGS.llm_prefetch_enabled,
        "prefetch_queue_depth": ENGINE.prefetch_queue_depth,
    }


@app.post("/api/v1/session/start", response_model=SessionTurnResponse, response_model_exclude_none=True)
def start_session(request: StartSessionRequest) -> SessionTurnResponse:
    try:
        return ENGINE.start_session(user_id=request.user_id, user_locale=request.user_locale)
    except SessionValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (LLMConfigurationError, LLMServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/session/answer", response_model=SessionTurnResponse, response_model_exclude_none=True)
def answer_session(request: AnswerRequest) -> SessionTurnResponse:
    try:
        return ENGINE.answer(request.session_id, request.question_id, request.answer_id)
    except SessionValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (LLMConfigurationError, LLMServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/session/feedback", response_model=FeedbackResponse, response_model_exclude_none=True)
def session_feedback(request: FeedbackRequest) -> FeedbackResponse:
    try:
        return ENGINE.feedback(
            session_id=request.session_id,
            rating=request.rating,
            feedback_text=request.feedback_text,
            accepted_menu_id=request.accepted_menu_id,
            rejected_menu_id=request.rejected_menu_id,
        )
    except SessionValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (LLMConfigurationError, LLMServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
