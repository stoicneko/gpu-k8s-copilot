"""Configuration models and YAML/environment loaders."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class HostConfig(BaseModel):
    """SSH connection configuration for a GPU node."""

    name: str
    host: str
    port: int = 22
    username: str = "ubuntu"
    key_path: str | None = None
    password_env: str | None = None
    timeout_sec: int = 8


class IdlePolicy(BaseModel):
    """Thresholds for detecting idle and zombie-allocated GPUs."""

    max_util_pct: float = 5.0
    min_consecutive_samples: int = Field(default=3, ge=1)
    zombie_mem_mb: int = 512
    stale_after_sec: int = Field(default=900, ge=1)


class GuardPolicy(BaseModel):
    """Safety policy enforced by GuardEngine for Kubernetes tool execution."""

    read_only_mode: bool = False
    protected_namespaces: list[str] = Field(
        default_factory=lambda: ["kube-system", "kube-public", "kube-node-lease"]
    )
    max_replicas: int = 20
    audit_log_path: str = "data/audit.jsonl"


class LLMConfig(BaseModel):
    """OpenAI-compatible LLM endpoint and runtime settings."""

    api_key: str = ""
    base_url: str | None = None
    model: str = "gpt-4o-mini"
    max_tool_rounds: int = 6

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load LLM configuration from `.env` and environment variables."""
        load_dotenv()
        raw_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        raw_model = os.getenv("OPENAI_MODEL", "").strip()
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            base_url=raw_base_url or None,
            model=raw_model or "gpt-4o-mini",
        )


class AppConfig(BaseModel):
    """Top-level application configuration."""

    hosts: list[HostConfig] = Field(default_factory=list)
    idle_policy: IdlePolicy = Field(default_factory=IdlePolicy)
    guard_policy: GuardPolicy = Field(default_factory=GuardPolicy)
    db_path: str = "data/gpu_metrics.db"


def load_hosts_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    config_path = Path(path)
    raw_text = config_path.read_text(encoding="utf-8")
    parsed: Any = yaml.safe_load(raw_text)
    if parsed is None:
        parsed = {}
    return AppConfig.model_validate(parsed)
