"""Regression tests for edge cases found in the boundary-condition review."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gpu_k8s_copilot.config import GuardPolicy, IdlePolicy
from gpu_k8s_copilot.gpu_monitor.collector import PS_CMD_TEMPLATE
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.guard.policy import GuardEngine
from gpu_k8s_copilot.guard.registry import build_tool_registry
from gpu_k8s_copilot.k8s_tools.backend import MockK8sBackend


def _guard(
    tmp_path: Path, confirm_fn=None, k8s: MockK8sBackend | None = None
) -> tuple[GuardEngine, MockK8sBackend, Path]:
    audit_path = tmp_path / "audit.jsonl"
    k8s = k8s or MockK8sBackend()
    registry = build_tool_registry(k8s, MetricsStore(":memory:"), IdlePolicy())
    engine = GuardEngine(
        policy=GuardPolicy(audit_log_path=str(audit_path)),
        registry=registry,
        confirm_fn=confirm_fn,
    )
    return engine, k8s, audit_path


def test_ps_command_requests_untruncated_username() -> None:
    # procps truncates the default `user` column to 8 chars ("zhaole_lv" -> "zhaole_+"),
    # which would merge or misattribute GPU-hours for long usernames.
    assert "user:" in PS_CMD_TEMPLATE


def test_readonly_tool_exception_is_returned_not_raised(tmp_path: Path) -> None:
    def boom(**_kwargs):
        raise RuntimeError("pods \"ghost\" not found")

    k8s = MockK8sBackend()
    k8s.get_pod_logs = boom  # type: ignore[method-assign]
    guard, _, audit_path = _guard(tmp_path, k8s=k8s)
    decision = guard.execute("get_pod_logs", {"pod_name": "ghost"})

    assert decision.status == "execution_failed"
    assert "not found" in decision.reason
    entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["status"] == "execution_failed"


def test_mutating_failure_after_confirmation_is_not_reported_executed(
    tmp_path: Path,
) -> None:
    guard, k8s, audit_path = _guard(tmp_path, confirm_fn=lambda *_: True)
    real_scale = k8s.scale_deployment

    def flaky_scale(name, namespace="default", replicas=1, dry_run=False):
        if dry_run:
            return real_scale(name, namespace, replicas, dry_run=True)
        return {"dry_run_passed": False, "message": "Kubernetes API error (409): Conflict"}

    k8s.scale_deployment = flaky_scale  # type: ignore[method-assign]
    decision = guard.execute(
        "scale_deployment", {"name": "trainer-api", "namespace": "default", "replicas": 3}
    )

    assert decision.status == "execution_failed"
    entry = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["status"] == "execution_failed"


@pytest.mark.parametrize("bad", [0, -1])
def test_idle_policy_rejects_non_positive_window(bad: int) -> None:
    with pytest.raises(ValidationError):
        IdlePolicy(min_consecutive_samples=bad)
