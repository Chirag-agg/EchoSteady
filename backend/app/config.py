from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    deepgram_api_key: SecretStr
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1"
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def split_csv(cls, v):
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v


def mask_key(value: str) -> str:
    """Return a short, non-reversible identifier for a secret.

    Shows the first 3 characters and the length, e.g. "sm-ab****(len=20)".
    Safe to log. Never log raw secret values.
    """
    if not value:
        return "<empty>"
    head = value[:3]
    return f"{head}****(len={len(value)})"


def log_key_presence(settings: "Settings") -> dict[str, str]:
    """Return a dict of {env_var: masked_value} for startup logging."""
    return {
        "DEEPGRAM_API_KEY": mask_key(settings.deepgram_api_key.get_secret_value()),
        "OLLAMA_BASE_URL": settings.ollama_base_url,
        "OLLAMA_MODEL": settings.ollama_model,
    }


settings = Settings()
