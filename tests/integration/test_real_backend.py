"""RealK8sBackend against a live kind cluster, as the least-privilege ServiceAccount.

Run by the CI `kind-integration` job (cluster + deploy/rbac.yaml + fixtures.yaml);
skipped everywhere else unless GPU_OPS_K8S_INTEGRATION=1.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("GPU_OPS_K8S_INTEGRATION") != "1",
    reason="needs a kind cluster prepared by the CI kind-integration job",
)


@pytest.fixture(scope="module")
def backend():
    from gpu_k8s_copilot.k8s_tools.backend import RealK8sBackend

    return RealK8sBackend()


def _eventually(fn: Callable[[], Any], timeout: float = 120.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        result = fn()
        if result or time.monotonic() > deadline:
            return result
        time.sleep(3)


def _replicas(backend, namespace: str = "default") -> int:
    return backend.apps_v1.read_namespaced_deployment("it-web", namespace).spec.replicas


def test_read_tools_see_nodes_crashing_pod_events_and_logs(backend) -> None:
    from gpu_k8s_copilot.agent.copilot import redact_secrets

    nodes = backend.get_node_status()
    assert nodes and all(n["ready"] for n in nodes)

    crash = _eventually(
        lambda: [p for p in backend.list_abnormal_pods("default") if p["name"] == "it-crash"]
    )
    assert crash, "it-crash never showed up as abnormal"
    assert any(r in crash[0]["reason"] for r in ("CrashLoopBackOff", "Error"))

    assert _eventually(lambda: backend.get_pod_events("it-crash", "default"))

    def previous_log_ready() -> bool:
        try:  # 400 until the container has restarted at least once
            return "hunter2" in (backend.get_pod_logs("it-crash", "default", previous=True)["logs"] or "")
        except Exception:
            return False

    assert _eventually(previous_log_ready), "previous container log never became readable"
    raw = backend.get_pod_logs("it-crash", "default", previous=True)
    assert "hunter2" not in str(redact_secrets(raw))


def test_dry_run_changes_nothing_then_real_scale_applies(backend) -> None:
    assert _replicas(backend) == 1
    res = backend.scale_deployment("it-web", "default", replicas=2, dry_run=True)
    assert res["dry_run_passed"], res
    assert _replicas(backend) == 1

    assert backend.restart_deployment("it-web", "default", dry_run=True)["dry_run_passed"]
    assert backend.delete_pod("it-crash", "default", dry_run=True)["dry_run_passed"]
    assert backend.core_v1.read_namespaced_pod("it-crash", "default").metadata.name == "it-crash"

    assert backend.scale_deployment("it-web", "default", replicas=2)["dry_run_passed"]
    assert _replicas(backend) == 2
    backend.scale_deployment("it-web", "default", replicas=1)


def test_cgroup_parser_finds_real_pod_uids_on_the_kind_node(backend) -> None:
    """The pod-billing path end to end: real kubelet cgroup names -> UID -> pod name."""
    from gpu_k8s_copilot.gpu_monitor.collector import parse_pod_uids

    node = os.getenv("KIND_NODE_CONTAINER")
    if not node:
        pytest.skip("KIND_NODE_CONTAINER not set")
    out = subprocess.run(
        ["docker", "exec", node, "sh", "-c", "grep -H . /proc/[0-9]*/cgroup 2>/dev/null"],
        capture_output=True, text=True, check=False,
    ).stdout
    found = set(parse_pod_uids(out).values())
    index = backend.pod_uid_index()  # as the ServiceAccount: needs only `list pods`
    it_web = {uid for uid, (ns, name) in index.items() if ns == "default" and name.startswith("it-web-")}
    assert it_web, index
    assert it_web <= found, f"pod UIDs {it_web} not found in node cgroups"


def test_rbac_forbids_writes_outside_the_granted_namespace(backend) -> None:
    res = backend.scale_deployment("it-web", "it-other", replicas=3, dry_run=True)
    assert not res["dry_run_passed"] and "403" in res["message"], res
    # Pods are readable cluster-wide, but deleting one in kube-system is not granted.
    system_pod = backend.core_v1.list_namespaced_pod("kube-system").items[0].metadata.name
    res = backend.delete_pod(system_pod, "kube-system", dry_run=True)
    assert not res["dry_run_passed"] and "403" in res["message"], res
