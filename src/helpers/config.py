from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",      # Ignore variables that are not defined below
    )

    # =========================
    # App
    # =========================
    APP_NAME: str
    APP_VERSION: str

    # =========================
    # File Upload
    # =========================
    FILE_ALLOWED_TYPES: List[str]
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int
    FILE_UPLOAD_SUCCESS: str | None = None

    # =========================
    # PostgreSQL
    # =========================
    POSTGRES_USERNAME: str
    POSTGRES_PASSWORD: str
    POSTGRES_HOST: str
    POSTGRES_PORT: int
    POSTGRES_MAIN_DATABASE: str

    # =========================
    # LLM
    # =========================
    GENERATION_BACKEND: str
    EMBEDDING_BACKEND: str

    OPENAI_API_KEY: str | None = None
    OPENAI_API_URL: str | None = None

    COHERE_API_KEY: str | None = None

    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_API_URL: str | None = None

    GENERATION_MODEL_ID_LITERAL: List[str] | None = None
    GENERATION_MODEL_ID: str

    EMBEDDING_MODEL_ID: str
    EMBEDDING_MODEL_SIZE: int

    INPUT_DAFAULT_MAX_CHARACTERS: int
    GENERATION_DAFAULT_MAX_TOKENS: int
    GENERATION_DAFAULT_TEMPERATURE: float

    # =========================
    # Vector DB
    # =========================
    VECTOR_DB_BACKEND_LITERAL: List[str] | None = None

    VECTOR_DB_BACKEND: str
    VECTOR_DB_PATH: str
    VECTOR_DB_DISTANCE_METHOD: str

    VECTOR_DB_PGVEC_INDEX_THRESHOLD: int = 100

    # =========================
    # Language
    # =========================
    PRIMARY_LANG: str = "en"
    DEFAULT_LANG: str = "en"

    # =========================
    # Celery
    # =========================
    CELERY_BROKER_URL: str | None = None
    CELERY_RESULT_BACKEND: str | None = None
    CELERY_TASK_SERIALIZER: str = "json"
    CELERY_TASK_TIME_LIMIT: int = 600
    CELERY_TASK_ACKS_LATE: bool = True
    CELERY_WORKER_CONCURRENCY: int = 2
    CELERY_FLOWER_PASSWORD: str | None = None


def get_settings():
    return Settings()