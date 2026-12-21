from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_CONFIG = {
    "gpt-6.3-astra": {
        "efforts": ["low", "medium", "high", "xhigh", "max"],
    },
    "gpt-6.2-sol": {
        "efforts": ["low", "medium", "high", "xhigh", "max"],
    },
    "gpt-6.1-terra": {
        "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
    },
    "gpt-6-luna": {
        "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
    },
}

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_EFFORT = "medium"
DEFAULT_AGENT_COUNT = 5
MIN_AGENT_COUNT = 2
MAX_AGENT_COUNT = 10

MAX_FILES = 50
MAX_FILE_SIZE = 50 * 1024 * 1024
MAX_PROMPT_BYTES = 4 * 1024 * 1024 - 64 * 1024
OPENAI_FILE_EXPIRY_SECONDS = 30 * 24 * 60 * 60
# A live setup call has a 60-second SDK timeout and file uploads update the
# record after each file. A longer quiet period indicates an interrupted app.
STARTUP_STALE_SECONDS = 5 * 60
# Only successful session-list lookups that find no matching session count as
# misses. Connectivity failures do not consume this recovery budget.
SESSION_CREATION_RECOVERY_MAX_MISSES = 40


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    jobs_dir: Path


def get_settings() -> Settings:
    return Settings(
        api_key=os.getenv("OPENAI_API_KEY") or None,
        jobs_dir=BASE_DIR / "runtime" / "jobs",
    )
