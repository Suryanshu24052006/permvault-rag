import os
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast, get_args

from permvault_core.store import PagesVariant

MIN_SECRET_CHARS = 32


@dataclass(frozen=True, slots=True)
class Settings:
    jwt_secret: str
    env: str = "production"
    jwt_issuer: str = "permvault"
    jwt_audience: str = "permvault-api"
    web_origin: str = "http://localhost:3000"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    db_path: Path = Path("data/permvault.db")
    results_path: Path = Path("evals/results.json")
    pages_variant: PagesVariant = "bin"
    llm: str = "stub"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""

    def __post_init__(self) -> None:
        if len(self.jwt_secret) < MIN_SECRET_CHARS:
            raise ValueError(
                f"PERMVAULT_JWT_SECRET must have at least {MIN_SECRET_CHARS} characters"
            )
        if self.pages_variant not in get_args(PagesVariant):
            raise ValueError("PERMVAULT_PAGES_VARIANT must be fp32, int8 or bin")
        if self.llm not in {"stub", "openai"}:
            raise ValueError("PERMVAULT_LLM must be stub or openai")
        if self.llm == "openai" and not (self.llm_base_url and self.llm_model):
            raise ValueError("PERMVAULT_LLM=openai needs a base URL and a model name")

    @property
    def demo(self) -> bool:
        return self.env == "demo"

    def __repr__(self) -> str:
        return f"Settings(env={self.env!r}, llm={self.llm!r})"  # never print secrets

    @classmethod
    def from_env(cls) -> Self:
        env = os.environ
        return cls(
            jwt_secret=env.get("PERMVAULT_JWT_SECRET", ""),
            env=env.get("PERMVAULT_ENV", "production"),
            web_origin=env.get("PERMVAULT_WEB_ORIGIN", "http://localhost:3000"),
            qdrant_url=env.get("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=env.get("QDRANT_API_KEY") or None,
            db_path=Path(env.get("PERMVAULT_DB", "data/permvault.db")),
            results_path=Path(env.get("PERMVAULT_RESULTS", "evals/results.json")),
            pages_variant=cast(PagesVariant, env.get("PERMVAULT_PAGES_VARIANT", "bin")),
            llm=env.get("PERMVAULT_LLM", "stub"),
            llm_base_url=env.get("PERMVAULT_LLM_BASE_URL", ""),
            llm_model=env.get("PERMVAULT_LLM_MODEL", ""),
            llm_api_key=env.get("PERMVAULT_LLM_API_KEY", ""),
        )
