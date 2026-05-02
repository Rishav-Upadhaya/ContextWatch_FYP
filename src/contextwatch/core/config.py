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
    # App
    APP_ENV: str
    LOG_LEVEL: str
    API_PORT: int
    # Streamlit
    API_BASE_URL: str
<<<<<<< HEAD
    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "contextwatch"
    NEO4J_ENABLED: bool = True
=======
>>>>>>> ca0c33c (fyp0)

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
