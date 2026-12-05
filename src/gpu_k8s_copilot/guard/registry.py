"""Tool registry builder and OpenAI Function Calling schema exporter."""

from __future__ import annotations

from typing import Any

from gpu_k8s_copilot.config import IdlePolicy
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.guard.policy import ToolAccessLevel, ToolSpec
from gpu_k8s_copilot.k8s_tools.backend import K8sBackend
from gpu_k8s_copilot.k8s_tools.schemas import (
    DeletePodArgs,
    GetGpuLedgerArgs,
    GetNodeStatusArgs,
    GetPodEventsArgs,
    GetPodLogsArgs,
    ListAbnormalPodsArgs,
    ListIdleGpusArgs,
    RestartDeploymentArgs,
    ScaleDeploymentArgs,
)


def build_tool_registry(
    k8s_backend: K8sBackend,
    metrics_store: MetricsStore,
    idle_policy: IdlePolicy,
) -> dict[str, ToolSpec]:
    """Build the full 9-tool registry (6 read-only, 3 guarded mutating)."""

    def _get_gpu_ledger(hours: float = 24.0, group_by: str = "user") -> list[dict[str, Any]]:
        rows = metrics_store.summarize_user_gpu_hours(hours=hours, group_by=group_by)
        return [row.model_dump(mode="json") for row in rows]

    def _list_idle_gpus() -> list[dict[str, Any]]:
        alerts = metrics_store.detect_idle_gpus(idle_policy)
        return [alert.model_dump(mode="json") for alert in alerts]

    specs = [
        ToolSpec(
            name="list_abnormal_pods",
            description="List Kubernetes pods that are Pending, Failed, CrashLoopBackOff, OOMKilled, or not ready.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=ListAbnormalPodsArgs,
            handler=k8s_backend.list_abnormal_pods,
        ),
        ToolSpec(
            name="get_pod_events",
            description="Fetch Kubernetes warning and scheduling events for a specific pod.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=GetPodEventsArgs,
            handler=k8s_backend.get_pod_events,
        ),
        ToolSpec(
            name="get_pod_logs",
            description="Read recent container logs (optionally previous terminated container) for a pod.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=GetPodLogsArgs,
            handler=k8s_backend.get_pod_logs,
        ),
        ToolSpec(
            name="get_node_status",
            description="Inspect Kubernetes node Ready/Pressure conditions and allocatable nvidia.com/gpu capacity.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=GetNodeStatusArgs,
            handler=k8s_backend.get_node_status,
        ),
        ToolSpec(
            name="get_gpu_ledger",
            description="Query GPU-hour usage accounting per Linux user, K8s namespace, or pod from SQLite telemetry.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=GetGpuLedgerArgs,
            handler=_get_gpu_ledger,
        ),
        ToolSpec(
            name="list_idle_gpus",
            description="Detect idle or zombie-allocated GPUs across SSH-monitored nodes.",
            access_level=ToolAccessLevel.READ_ONLY,
            args_schema=ListIdleGpusArgs,
            handler=_list_idle_gpus,
        ),
        ToolSpec(
            name="scale_deployment",
            description="Scale a Kubernetes Deployment replica count (guarded by policy, dry-run, and human confirmation).",
            access_level=ToolAccessLevel.MUTATING,
            args_schema=ScaleDeploymentArgs,
            handler=lambda **kw: k8s_backend.scale_deployment(**kw, dry_run=False),
            dry_run_handler=lambda **kw: k8s_backend.scale_deployment(**kw, dry_run=True),
        ),
        ToolSpec(
            name="restart_deployment",
            description="Trigger a rolling restart of a Kubernetes Deployment (guarded by policy, dry-run, and human confirmation).",
            access_level=ToolAccessLevel.MUTATING,
            args_schema=RestartDeploymentArgs,
            handler=lambda **kw: k8s_backend.restart_deployment(**kw, dry_run=False),
            dry_run_handler=lambda **kw: k8s_backend.restart_deployment(**kw, dry_run=True),
        ),
        ToolSpec(
            name="delete_pod",
            description="Delete a single Kubernetes Pod (guarded by policy, dry-run, and human confirmation).",
            access_level=ToolAccessLevel.MUTATING,
            args_schema=DeletePodArgs,
            handler=lambda **kw: k8s_backend.delete_pod(**kw, dry_run=False),
            dry_run_handler=lambda **kw: k8s_backend.delete_pod(**kw, dry_run=True),
        ),
    ]
    return {spec.name: spec for spec in specs}


def to_openai_tools(registry: dict[str, ToolSpec]) -> list[dict[str, Any]]:
    """Convert registered ToolSpec schemas into OpenAI Function Calling tool specs."""
    tools: list[dict[str, Any]] = []
    for spec in registry.values():
        schema = spec.args_schema.model_json_schema()
        schema.pop("title", None)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": schema,
                },
            }
        )
    return tools
