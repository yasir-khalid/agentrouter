"""Settings, read from the environment and `.env`."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTROUTER_", env_file=".env", extra="ignore")

    # Models
    model: str = ""
    interpreter_model: str = ""
    planner_model: str = ""
    writer_model: str = ""
    judge_model: str = ""
    base_url: str = ""
    api_key: str = ""
    structured_method: str = "function_calling"
    model_timeout_s: float = 60.0
    embedding_model: str = ""
    embedding_base_url: str = ""

    # Storage
    database_url: str = "sqlite:///data/agentrouter.db"
    registry_dir: Path = Path("registry")
    snapshot_dir: Path = Path("data/snapshots")

    # Limits enforced in code
    max_tasks: int = 5
    max_depth: int = 3
    max_rounds: int = 2
    question_ttl_s: float = 24 * 3600
    retry_backoff_s: float = 0.5
    max_result_chars: int = 8000
    max_message_chars: int = 8000

    # Large catalogues
    shortlist_above: int = 30
    shortlist_k: int = 6

    # Server
    host: str = "127.0.0.1"
    port: int = 8080

    def model_for(self, role: str) -> str:
        return getattr(self, f"{role}_model", "") or self.model


def load_settings(**overrides) -> Settings:
    load_dotenv()  # provider keys such as ANTHROPIC_API_KEY are read by LangChain itself
    return Settings(**overrides)
