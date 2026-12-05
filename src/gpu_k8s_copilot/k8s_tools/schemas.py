"""Pydantic v2 argument schemas for Kubernetes and GPU copilot tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ListAbnormalPodsArgs(BaseModel):
    """Arguments for listing unhealthy or pending pods."""

    namespace: str | None = Field(
        default=None,
        description="Optional Kubernetes namespace filter; omit for all namespaces.",
    )


class GetPodEventsArgs(BaseModel):
    """Arguments for fetching Kubernetes events for a pod."""

    pod_name: str = Field(description="Exact pod name.")
    namespace: str = Field(default="default", description="Pod namespace.")


class GetPodLogsArgs(BaseModel):
    """Arguments for reading recent logs from a pod container."""

    pod_name: str = Field(description="Exact pod name.")
    namespace: str = Field(default="default", description="Pod namespace.")
    container: str | None = Field(
        default=None,
        description="Optional container name if pod has multiple containers.",
    )
    tail_lines: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Number of trailing log lines to read (1-500).",
    )
    previous: bool = Field(
        default=False,
        description="Read logs from the previous terminated container instance.",
    )


class GetNodeStatusArgs(BaseModel):
    """Arguments for inspecting cluster node health and GPU capacity."""


class GetGpuLedgerArgs(BaseModel):
    """Arguments for querying GPU-hour accounting."""

    hours: float = Field(
        default=24.0,
        gt=0,
        le=720,
        description="Trailing lookback window in hours (0-720).",
    )
    group_by: Literal["user", "namespace", "pod"] = Field(
        default="user",
        description="Bill Linux users, K8s namespaces, or namespace/pod.",
    )


class ListIdleGpusArgs(BaseModel):
    """Arguments for listing idle or zombie-allocated GPUs."""


class ScaleDeploymentArgs(BaseModel):
    """Arguments for scaling a Kubernetes Deployment."""

    name: str = Field(description="Deployment name.")
    namespace: str = Field(default="default", description="Deployment namespace.")
    replicas: int = Field(
        ge=0,
        le=50,
        description="Target replica count (0-50).",
    )


class RestartDeploymentArgs(BaseModel):
    """Arguments for triggering a rolling restart on a Deployment."""

    name: str = Field(description="Deployment name.")
    namespace: str = Field(default="default", description="Deployment namespace.")


class DeletePodArgs(BaseModel):
    """Arguments for deleting a single Kubernetes Pod."""

    name: str = Field(description="Pod name.")
    namespace: str = Field(default="default", description="Pod namespace.")
