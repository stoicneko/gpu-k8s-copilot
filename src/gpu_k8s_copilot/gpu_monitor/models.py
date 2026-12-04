"""Domain models for GPU telemetry, accounting, and idle alerts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class GPUProcess(BaseModel):
    """A compute process running on a GPU card."""

    pid: int
    username: str
    mem_used_mb: float
    elapsed_sec: int
    command: str


class GPUCardMetrics(BaseModel):
    """Point-in-time metrics for a single GPU card."""

    index: int
    uuid: str
    name: str
    util_pct: float
    mem_used_mb: float
    mem_total_mb: float
    temp_c: float | None = None
    processes: list[GPUProcess] = Field(default_factory=list)


class HostPollResult(BaseModel):
    """Result of polling all GPUs on one host."""

    host_name: str
    polled_at: datetime
    cards: list[GPUCardMetrics] = Field(default_factory=list)
    error: str | None = None


class UserUsageRow(BaseModel):
    """Aggregated GPU-hour usage summary for a single user."""

    username: str
    gpu_hours: float
    active_samples: int
    avg_util_pct: float
    peak_mem_mb: float


class IdleGPUAlert(BaseModel):
    """Detected idle or zombie-allocated GPU card."""

    host_name: str
    gpu_index: int
    gpu_name: str
    consecutive_idle_samples: int
    avg_util_pct: float
    mem_used_mb: float
    category: Literal["zombie_allocation", "unallocated_idle"]
    owners: list[str] = Field(default_factory=list)
