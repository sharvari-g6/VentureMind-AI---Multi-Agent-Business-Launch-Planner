
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = (
        "VentureMind AI – Multi-Agent Business Launch Planner"
    )

    APP_VERSION: str = "1.0.0"

    DEBUG: bool = True

    GROQ_MODEL: str = "openai/gpt-oss-20b"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
