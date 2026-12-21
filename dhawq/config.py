from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    text_model: str = field(default_factory=lambda: os.getenv("TEXT_MODEL", "gemini-3.5-flash-lite"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "gemini-embedding-001"))
    embed_dim: int = 256
    base_url: str = field(default_factory=lambda: os.getenv(
        "TEXT_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DHAWQ_DATA_DIR", ROOT / "data")))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DHAWQ_DB_PATH", ROOT / "data" / "store.db")))

    @property
    def ai_enabled(self) -> bool:
        return bool(self.gemini_api_key)
