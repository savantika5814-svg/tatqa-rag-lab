from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    eval_cases_path: Path = PROJECT_ROOT / "data" / "eval_cases.json"
    runs_dir: Path = PROJECT_ROOT / "runs"

    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "").strip()
    chat_model: str = os.getenv("OPENROUTER_CHAT_MODEL", "openrouter/free").strip()
    embed_model: str = os.getenv(
        "OPENROUTER_EMBED_MODEL", "openai/text-embedding-3-small"
    ).strip()

    def require_api_key(self) -> str:
        if not self.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. Add it to your .env file before calling OpenRouter."
            )
        return self.openrouter_api_key


settings = Settings()