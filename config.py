from __future__ import annotations

import os as _os
import sys
from pydantic import ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve .env relative to this file so the scripts work regardless of the
# working directory they are invoked from.
_ENV_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str
    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "app_code"
    APP_URL: str
    REPO_PATH: str
    TEST_USERNAME: str
    TEST_PASSWORD: str
    APP_ID: str
    DB_HOST: str = "localhost"
    DB_PORT: int = 3306
    DB_NAME: str = "ai_testing_framework"
    DB_USER: str
    DB_PASSWORD: str

#app_code_2000
_REQUIRED_FIELDS = [
    "GEMINI_API_KEY",
    "APP_URL",
    "REPO_PATH",
    "TEST_USERNAME",
    "TEST_PASSWORD",
    "APP_ID",
    "DB_USER",
    "DB_PASSWORD",
]

_SECRET_FIELDS = {"GEMINI_API_KEY", "TEST_PASSWORD", "DB_PASSWORD"}


def validate_config(cfg: Settings) -> None:
    for field in _REQUIRED_FIELDS:
        value = getattr(cfg, field, None)
        if not value:
            print(f"[config] ERROR: required field '{field}' is missing or empty.")
            raise SystemExit(1)


def _mask(field: str, value: str) -> str:
    if field in _SECRET_FIELDS:
        return value[:4] + "***" if len(value) > 4 else "***"
    return value


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        for err in exc.errors():
            field = ".".join(str(l) for l in err["loc"])
            print(f"[config] ERROR: required field '{field}' is missing or empty.")
        raise SystemExit(1)


if __name__ == "__main__":
    cfg = load_settings()
    validate_config(cfg)
    for field in Settings.model_fields:
        raw = getattr(cfg, field)
        print(f"  {field}: {_mask(field, str(raw))}")
