"""Configuration settings for ContextWatch."""

from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "settings"]


class Settings(BaseSettings):
    """Application settings loaded from the environment."""

    # Database
    DATABASE_URL: str
    SYNC_DATABASE_URL: str
    # Model
    MODEL_BASE_NAME: str
    LORA_ADAPTER_PATH: str
    LORA_RANK: int
    LORA_ALPHA: float
    POISON_DETECTOR_PATH: str = "artifacts/models/poison_detector.pkl"
    POISON_DETECTOR_ENABLED: bool = True
    POISON_THRESHOLD: float = 0.6
    SEQUENCE_DETECTOR_PATH: str = "artifacts/models/mcphunt_sequence_detector.pt"
    SEQUENCE_DETECTOR_ENABLED: bool = True
    SESSION_TRACKER_MAX_SESSIONS: int = 10_000
    # App
    APP_ENV: str
    API_KEY: str = ""
    CORS_ALLOW_ORIGINS: str = "http://localhost:8501"
    MAX_UPLOAD_BYTES: int = 10_000_000
    STORE_RAW_LOGS: bool = False
    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str
    NEO4J_ENABLED: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
