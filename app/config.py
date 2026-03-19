from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_env_file(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    state_dir: Path = project_root / "state"
    device: str = "cpu"
    latent_dim: int = 64
    hidden_dim: int = 96
    dropout: float = 0.10
    count_mix_lambda: float = 0.65
    negative_penalty: float = 0.7
    min_prob: float = 1e-6
    max_questions: int = 5
    stop_threshold: float = 0.56
    online_lr: float = 1e-3
    pretrain_lr: float = 3e-3
    pretrain_steps: int = 180
    online_steps: int = 60
    seed: int = 42
    feedback_train_trigger: int = 8
    llm_enabled: bool = os.getenv("OPENAI_API_KEY") is not None
    llm_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("OPENAI_MODEL", "gpt-5.4-nano")
    llm_reasoning_effort: str | None = os.getenv("OPENAI_REASONING_EFFORT")
    llm_timeout_sec: int = int(os.getenv("LLM_TIMEOUT_SEC", "30"))
    llm_stop_threshold: int = int(os.getenv("LLM_STOP_THRESHOLD", "85"))
    llm_min_questions: int = int(os.getenv("LLM_MIN_QUESTIONS", "2"))
    llm_max_questions: int = int(os.getenv("LLM_MAX_QUESTIONS", "7"))
    llm_live_timeout_ms: int = int(os.getenv("LLM_LIVE_TIMEOUT_MS", "900"))
    llm_prefetch_enabled: bool = os.getenv("LLM_PREFETCH_ENABLED", "true").strip().lower() not in {"0", "false", "no"}
    llm_prefetch_workers: int = int(os.getenv("LLM_PREFETCH_WORKERS", "4"))


SETTINGS = Settings()
SETTINGS.state_dir.mkdir(parents=True, exist_ok=True)
