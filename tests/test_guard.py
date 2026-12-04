"""Behavior tests for GuardEngine 3-gate protection and JSONL audit logs."""

from __future__ import annotations

import json
from pathlib import Path

from gpu_k8s_copilot.config import GuardPolicy, IdlePolicy
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.guard.policy import GuardEngine
from gpu_k8s_copilot.guard.registry import build_tool_registry
from gpu_k8s_copilot.k8s_tools.backend import MockK8sBackend


def _setup_guard(
    tmp_path: Path,
    *,
    read_only: bool = False,
    max_replicas: int = 20,
    confirm_fn=None,
) -> tuple[GuardEngine, MockK8sBackend, Path]:
    audit_path = tmp_path / "audit.jsonl"
    store = MetricsStore(":memory:")
    k8s = MockK8sBackend()
    registry = build_tool_registry(k8s, store, IdlePolicy())
    policy = GuardPolicy(
        read_only_mode=read_only,
        max_replicas=max_replicas,
        audit_log_path=str(audit_path),
    )
    engine = GuardEngine(policy=policy, registry=registry, confirm_fn=confirm_fn)
    return engine, k8s, audit_path


def test_readonly_tool_passthrough(tmp_path: Path) -> None:
    guard, _, _ = _setup_guard(tmp_path)
    decision = guard.execute("list_abnormal_pods", {})
    assert decision.status == "executed"
    assert len(decision.result) == 3


def test_read_only_mode_blocks_mutating(tmp_path: Path) -> None:
    guard, k8s, _ = _setup_guard(tmp_path, read_only=True, confirm_fn=lambda *_: True)
    decision = guard.execute(
        "scale_deployment",
        {"name": "trainer-api", "namespace": "default", "replicas": 4},
    )
    assert decision.status == "blocked_readonly"
    assert k8s.deployments[("default", "trainer-api")]["replicas"] == 2


def test_protected_namespace_and_replica_limits(tmp_path: Path) -> None:
    guard, k8s, _ = _setup_guard(tmp_path, max_replicas=20, confirm_fn=lambda *_: True)

    ns_decision = guard.execute(
        "restart_deployment",
        {"name": "coredns", "namespace": "kube-system"},
    )
    assert ns_decision.status == "blocked_policy"
    assert k8s.deployments[("kube-system", "coredns")]["restarted_at"] is None

    rep_decision = guard.execute(
        "scale_deployment",
        {"name": "trainer-api", "namespace": "default", "replicas": 25},
    )
    assert rep_decision.status == "blocked_policy"
    assert k8s.deployments[("default", "trainer-api")]["replicas"] == 2


def test_dry_run_failure_blocks_before_confirm(tmp_path: Path) -> None:
    confirm_called = False

    def _confirm(*_args) -> bool:
        nonlocal confirm_called
        confirm_called = True
        return True

    guard, _, _ = _setup_guard(tmp_path, confirm_fn=_confirm)
    decision = guard.execute(
        "scale_deployment",
        {"name": "missing-deploy", "namespace": "default", "replicas": 3},
    )
    assert decision.status == "dry_run_failed"
    assert confirm_called is False


def test_human_confirm_reject_vs_approve_and_audit_log(tmp_path: Path) -> None:
    reject_guard, k8s, audit_path = _setup_guard(
        tmp_path, confirm_fn=lambda *_: False
    )
    rejected = reject_guard.execute(
        "scale_deployment",
        {"name": "trainer-api", "namespace": "default", "replicas": 4},
    )
    assert rejected.status == "rejected_by_user"
    assert "replicas 2 -> 4" in (rejected.preview or "")
    assert k8s.deployments[("default", "trainer-api")]["replicas"] == 2

    approve_guard = GuardEngine(
        policy=reject_guard.policy,
        registry=reject_guard.registry,
        confirm_fn=lambda *_: True,
    )
    approved = approve_guard.execute(
        "scale_deployment",
        {"name": "trainer-api", "namespace": "default", "replicas": 4},
    )
    assert approved.status == "executed"
    assert k8s.deployments[("default", "trainer-api")]["replicas"] == 4

    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    entries = [json.loads(line) for line in lines]
    assert [e["status"] for e in entries] == ["rejected_by_user", "executed"]
    assert entries[1]["args"] == {
        "name": "trainer-api",
        "namespace": "default",
        "replicas": 4,
    }
    assert entries[1]["access_level"] == "MUTATING"
