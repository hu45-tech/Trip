"""Application configuration management."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List
from uuid import UUID

from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings

# Load environment variables from default shell environment first.
load_dotenv()

# Load backend-local .env if present.
backend_env = Path(__file__).parent.parent.parent / ".env"
if backend_env.exists():
    load_dotenv(backend_env, override=False)

# Load optional HelloAgents .env if project is colocated.
helloagents_env = Path(__file__).parent.parent.parent.parent / "HelloAgents" / ".env"
if helloagents_env.exists():
    load_dotenv(helloagents_env, override=False)


class Settings(BaseSettings):
    """Strongly-typed runtime settings."""

    app_name: str = "智能旅行助手"
    app_version: str = "1.0.0"
    debug: bool = False

    host: str = "127.0.0.1"
    port: int = 8000

    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000"

    amap_api_key: str = ""
    amap_mcp_timeout: float = 60.0
    amap_mcp_circuit_breaker_seconds: float = 60.0

    unsplash_access_key: str = os.getenv("UNSPLASH_ACCESS_KEY", "")
    unsplash_secret_key: str = os.getenv("UNSPLASH_SECRET_KEY", "")

    llm_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = os.getenv("LLM_MODEL_ID", "")
    # Dedicated model for judge/eval (separate from generation model).
    judge_model: str = "glm-4.7"
    embedding_provider: str = "ollama"
    embedding_base_url: str = "http://localhost:11435"
    embedding_dimensions: int = 1024
    embedding_timeout: float = 5.0
    llm_embedding_model: str = "bge-m3"
    info_gathering_use_llm: bool = False
    memory_curator_use_llm: bool = True
    memory_curator_model: str = ""
    memory_curator_min_weight: float = 0.15
    travel_orchestrator_use_llm: bool = True
    travel_orchestrator_model: str = ""
    info_scout_use_llm: bool = True
    route_strategist_use_llm: bool = True
    enable_langsmith_tracing: bool = False
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "trip-planner"
    langsmith_endpoint: str = ""
    langsmith_workspace_id: str = ""
    rag_debug: bool = False
    schedule_use_mcp_route: bool = False
    predicthq_api_key: str = ""
    predicthq_base_url: str = "https://api.predicthq.com"
    predicthq_radius_km: float = 30.0
    predicthq_limit: int = 5
    predicthq_timeout: float = 10.0
    predicthq_event_categories: str = "conferences,expos,concerts,festivals,performing-arts,community,sports"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/trip_planner"
    database_echo: bool = False

    @field_validator(
        "debug",
        "info_gathering_use_llm",
        "memory_curator_use_llm",
        "travel_orchestrator_use_llm",
        "info_scout_use_llm",
        "route_strategist_use_llm",
        "enable_langsmith_tracing",
        "langsmith_tracing",
        "rag_debug",
        "schedule_use_mcp_route",
        "database_echo",
        mode="before",
    )
    @classmethod
    def parse_bool_like(cls, value):
        """Accept shell-style truthy/falsy strings and tolerate release/dev labels."""
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if not normalized:
                return False
            if normalized in {"1", "true", "yes", "y", "on", "debug", "dev", "development"}:
                return True
            if normalized in {"0", "false", "no", "n", "off", "release", "prod", "production"}:
                return False
        return value

    @field_validator("langsmith_workspace_id", mode="before")
    @classmethod
    def validate_langsmith_workspace_id(cls, value):
        """Reject project names passed as the optional LangSmith workspace UUID."""
        if value is None or not str(value).strip():
            return ""
        try:
            return str(UUID(str(value).strip()))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(
                "LANGSMITH_WORKSPACE_ID must be a workspace UUID; "
                "use LANGSMITH_PROJECT for the project name"
            ) from exc

    @property
    def openai_api_key(self) -> str:
        """Backward-compatible alias for llm_api_key."""
        return self.llm_api_key

    @property
    def openai_base_url(self) -> str:
        """Backward-compatible alias for llm_base_url."""
        return self.llm_base_url

    @property
    def openai_model(self) -> str:
        """Backward-compatible alias for llm_model."""
        return self.llm_model

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"

    def get_cors_origins_list(self) -> List[str]:
        """Split comma-separated CORS origins into normalized list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()


def _bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on", "debug", "dev", "development"}
    return bool(value)


def _langsmith_api_key(settings_obj: Settings | None = None) -> str:
    settings_obj = settings_obj or settings
    return settings_obj.langsmith_api_key or os.getenv("LANGSMITH_API_KEY", "")


def is_langsmith_tracing_requested(settings_obj: Settings | None = None) -> bool:
    settings_obj = settings_obj or settings
    return bool(
        settings_obj.enable_langsmith_tracing
        or settings_obj.langsmith_tracing
        or _bool_like(os.getenv("LANGSMITH_TRACING"))
        or _bool_like(os.getenv("LANGSMITH_TRACING_V2"))
    )


def is_langsmith_tracing_enabled(settings_obj: Settings | None = None) -> bool:
    return is_langsmith_tracing_requested(settings_obj) and bool(_langsmith_api_key(settings_obj))


def configure_langsmith_environment(settings_obj: Settings | None = None) -> None:
    """Configure LangSmith env vars for LangChain/LangGraph auto tracing."""
    settings_obj = settings_obj or settings
    requested = is_langsmith_tracing_requested(settings_obj)
    api_key = _langsmith_api_key(settings_obj)
    if requested and api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ.setdefault("LANGSMITH_TRACING_V2", "true")
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = settings_obj.langsmith_project or "trip-planner"
        if settings_obj.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = settings_obj.langsmith_endpoint
        if settings_obj.langsmith_workspace_id:
            os.environ["LANGSMITH_WORKSPACE_ID"] = settings_obj.langsmith_workspace_id
    elif requested and not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGSMITH_TRACING_V2"] = "false"


def get_observability_status(settings_obj: Settings | None = None) -> dict[str, Any]:
    settings_obj = settings_obj or settings
    requested = is_langsmith_tracing_requested(settings_obj)
    api_key_configured = bool(_langsmith_api_key(settings_obj))
    return {
        "provider": "langsmith",
        "project": settings_obj.langsmith_project or "trip-planner",
        "trace_requested": requested,
        "trace_enabled": requested and api_key_configured,
        "api_key_configured": api_key_configured,
        "endpoint_configured": bool(settings_obj.langsmith_endpoint or os.getenv("LANGSMITH_ENDPOINT")),
        "actor_spans": requested and api_key_configured,
        "metadata_policy": "actor_inputs_outputs_are_summarized",
    }


def build_langchain_run_config(
    component: str,
    *,
    model: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    slug = component.strip().lower().replace(" ", "_").replace("-", "_") or "component"
    metadata: dict[str, Any] = {
        "app": "trip-planner",
        "component": component,
        "langsmith_project": settings.langsmith_project or "trip-planner",
    }
    if model:
        metadata["ls_model_name"] = model
        metadata["ls_provider"] = "openai-compatible"
    if extra_metadata:
        metadata.update({key: value for key, value in extra_metadata.items() if value is not None})
    return {
        "run_name": component,
        "tags": ["trip-planner", slug],
        "metadata": metadata,
    }


configure_langsmith_environment(settings)


def get_settings() -> Settings:
    """Return singleton settings object."""
    return settings


def validate_config() -> bool:
    """Validate mandatory configuration and raise on critical errors."""
    errors: list[str] = []
    warnings: list[str] = []

    if not settings.amap_api_key:
        errors.append("AMAP_API_KEY is not configured")

    llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or settings.llm_api_key
    if not llm_api_key:
        warnings.append("LLM_API_KEY / OPENAI_API_KEY is not configured; model features may be unavailable")

    if errors:
        error_msg = "Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)

    if warnings:
        print("\nConfiguration warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    return True


def print_config() -> None:
    """Print key runtime configuration (without exposing secrets)."""
    print(f"Application: {settings.app_name}")
    print(f"Version: {settings.app_version}")
    print(f"Server: {settings.host}:{settings.port}")
    print(f"AMAP API Key: {'configured' if settings.amap_api_key else 'missing'}")

    llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or settings.llm_api_key
    llm_base_url = os.getenv("LLM_BASE_URL") or settings.llm_base_url
    llm_model = os.getenv("LLM_MODEL_ID") or settings.llm_model
    judge_model = os.getenv("JUDGE_MODEL") or settings.judge_model

    print(f"LLM API Key: {'configured' if llm_api_key else 'missing'}")
    print(f"LLM Base URL: {llm_base_url}")
    print(f"LLM Model: {llm_model}")
    print(f"Judge Model: {judge_model}")
    print(f"Info Gathering LLM: {'enabled' if settings.info_gathering_use_llm else 'disabled'}")
    observability = get_observability_status(settings)
    print(
        "LangSmith tracing: "
        f"{'enabled' if observability['trace_enabled'] else 'disabled'} "
        f"(project={observability['project']})"
    )
    print(f"Log Level: {settings.log_level}")
