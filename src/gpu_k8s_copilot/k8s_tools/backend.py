"""Kubernetes backend protocol, real client wrapper, and offline mock cluster."""

from __future__ import annotations

import os
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Protocol

from kubernetes import client, config
from kubernetes.client import ApiException


class K8sBackend(Protocol):
    """Protocol for read-only diagnostics and dry-run-capable K8s mutations."""

    def list_abnormal_pods(self, namespace: str | None = None) -> list[dict[str, Any]]:
        """List pods in unhealthy or non-ready states."""
        ...

    def get_pod_events(
        self, pod_name: str, namespace: str = "default"
    ) -> list[dict[str, Any]]:
        """Fetch Kubernetes events associated with a pod."""
        ...

    def get_pod_logs(
        self,
        pod_name: str,
        namespace: str = "default",
        container: str | None = None,
        tail_lines: int = 100,
        previous: bool = False,
    ) -> dict[str, Any]:
        """Read recent log lines from a pod."""
        ...

    def get_node_status(self) -> list[dict[str, Any]]:
        """Return node condition summaries and GPU allocatable capacity."""
        ...

    def pod_uid_index(self) -> dict[str, tuple[str, str]]:
        """Map every pod UID in the cluster to (namespace, name) for GPU billing."""
        ...

    def scale_deployment(
        self,
        name: str,
        namespace: str = "default",
        replicas: int = 1,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Scale a deployment, supporting server-side dry-run preview."""
        ...

    def restart_deployment(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Restart a deployment via pod template annotation patch."""
        ...

    def delete_pod(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Delete a pod, supporting dry-run preview."""
        ...


class RealK8sBackend:
    """Kubernetes backend backed by the official Python client."""

    def __init__(self, kubeconfig: str | None = None) -> None:
        cfg_file = kubeconfig or os.getenv("KUBECONFIG") or None
        try:
            config.load_kube_config(config_file=cfg_file)
        except Exception:
            config.load_incluster_config()
        self.core_v1 = client.CoreV1Api()
        self.apps_v1 = client.AppsV1Api()

    def list_abnormal_pods(self, namespace: str | None = None) -> list[dict[str, Any]]:
        """List pods that are Pending, Failed, Unknown, or have unhealthy containers."""
        pod_list = (
            self.core_v1.list_namespaced_pod(namespace=namespace)
            if namespace
            else self.core_v1.list_pod_for_all_namespaces()
        )
        abnormal: list[dict[str, Any]] = []
        for pod in pod_list.items:
            phase = pod.status.phase or "Unknown"
            reasons: list[str] = []
            restarts = 0
            container_statuses = pod.status.container_statuses or []
            for cs in container_statuses:
                restarts += cs.restart_count or 0
                if cs.state and cs.state.waiting and cs.state.waiting.reason:
                    reasons.append(cs.state.waiting.reason)
                elif (
                    cs.state
                    and cs.state.terminated
                    and cs.state.terminated.exit_code != 0
                ):
                    reasons.append(cs.state.terminated.reason or "TerminatedError")
                elif (
                    cs.last_state
                    and cs.last_state.terminated
                    and cs.last_state.terminated.reason == "OOMKilled"
                ):
                    reasons.append("OOMKilled")
                elif not cs.ready and phase == "Running":
                    reasons.append("ContainerNotReady")

            if phase in {"Pending", "Failed", "Unknown"} or reasons:
                abnormal.append(
                    {
                        "namespace": pod.metadata.namespace,
                        "name": pod.metadata.name,
                        "node": pod.spec.node_name,
                        "phase": phase,
                        "reason": ", ".join(dict.fromkeys(reasons)) or phase,
                        "restarts": restarts,
                    }
                )
        return abnormal

    def get_pod_events(
        self, pod_name: str, namespace: str = "default"
    ) -> list[dict[str, Any]]:
        """Fetch Kubernetes events filtered by involved pod name."""
        events = self.core_v1.list_namespaced_event(
            namespace=namespace,
            field_selector=f"involvedObject.name={pod_name}",
        )
        return [
            {
                "type": ev.type,
                "reason": ev.reason,
                "count": ev.count or 1,
                "message": ev.message,
                "last_seen": (
                    ev.last_timestamp.isoformat() if ev.last_timestamp else None
                ),
            }
            for ev in events.items
        ]

    def get_pod_logs(
        self,
        pod_name: str,
        namespace: str = "default",
        container: str | None = None,
        tail_lines: int = 100,
        previous: bool = False,
    ) -> dict[str, Any]:
        """Read recent logs for a pod container."""
        kwargs: dict[str, Any] = {
            "name": pod_name,
            "namespace": namespace,
            "tail_lines": tail_lines,
            "previous": previous,
        }
        if container:
            kwargs["container"] = container
        logs = self.core_v1.read_namespaced_pod_log(**kwargs)
        return {
            "namespace": namespace,
            "pod_name": pod_name,
            "container": container,
            "tail_lines": tail_lines,
            "previous": previous,
            "logs": logs,
        }

    def get_node_status(self) -> list[dict[str, Any]]:
        """List cluster nodes with conditions and GPU capacity."""
        nodes = self.core_v1.list_node()
        result: list[dict[str, Any]] = []
        for node in nodes.items:
            conds = {
                c.type: c.status
                for c in (node.status.conditions or [])
                if c.type in {"Ready", "MemoryPressure", "DiskPressure", "PIDPressure"}
            }
            alloc = node.status.allocatable or {}
            cap = node.status.capacity or {}
            result.append(
                {
                    "name": node.metadata.name,
                    "ready": conds.get("Ready") == "True",
                    "conditions": conds,
                    "allocatable_gpus": int(alloc.get("nvidia.com/gpu", 0)),
                    "capacity_gpus": int(cap.get("nvidia.com/gpu", 0)),
                    "memory_allocatable": alloc.get("memory", ""),
                }
            )
        return result

    def pod_uid_index(self) -> dict[str, tuple[str, str]]:
        """Map every pod UID to (namespace, name); needs only `list pods`."""
        pods = self.core_v1.list_pod_for_all_namespaces()
        return {p.metadata.uid: (p.metadata.namespace, p.metadata.name) for p in pods.items}

    def scale_deployment(
        self,
        name: str,
        namespace: str = "default",
        replicas: int = 1,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Scale a deployment with optional server-side dry-run."""
        try:
            dep = self.apps_v1.read_namespaced_deployment(name=name, namespace=namespace)
            before_replicas = dep.spec.replicas or 0
            body = {"spec": {"replicas": replicas}}
            kwargs: dict[str, Any] = {"name": name, "namespace": namespace, "body": body}
            if dry_run:
                kwargs["dry_run"] = "All"
            self.apps_v1.patch_namespaced_deployment_scale(**kwargs)
            return {
                "preview": f"Scale deployment {namespace}/{name}: replicas {before_replicas} -> {replicas}",
                "before": {"replicas": before_replicas},
                "after": {"replicas": replicas},
                "dry_run_passed": True,
                "message": "dry-run succeeded" if dry_run else "deployment scaled",
            }
        except ApiException as exc:
            return {
                "preview": f"Scale deployment {namespace}/{name} -> {replicas}",
                "before": {},
                "after": {"replicas": replicas},
                "dry_run_passed": False,
                "message": f"Kubernetes API error ({exc.status}): {exc.reason}",
            }

    def restart_deployment(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Trigger a rolling restart of a deployment with optional dry-run."""
        ts = datetime.now(timezone.utc).isoformat()
        try:
            dep = self.apps_v1.read_namespaced_deployment(name=name, namespace=namespace)
            annotations = (dep.spec.template.metadata.annotations or {}) if dep.spec.template.metadata else {}
            prev_ts = annotations.get("kubectl.kubernetes.io/restartedAt")
            body = {
                "spec": {
                    "template": {
                        "metadata": {
                            "annotations": {
                                "kubectl.kubernetes.io/restartedAt": ts,
                            }
                        }
                    }
                }
            }
            kwargs: dict[str, Any] = {"name": name, "namespace": namespace, "body": body}
            if dry_run:
                kwargs["dry_run"] = "All"
            self.apps_v1.patch_namespaced_deployment(**kwargs)
            return {
                "preview": f"Rolling restart deployment {namespace}/{name} (restartedAt={ts})",
                "before": {"restartedAt": prev_ts},
                "after": {"restartedAt": ts},
                "dry_run_passed": True,
                "message": "dry-run succeeded" if dry_run else "deployment rollout triggered",
            }
        except ApiException as exc:
            return {
                "preview": f"Rolling restart deployment {namespace}/{name}",
                "before": {},
                "after": {"restartedAt": ts},
                "dry_run_passed": False,
                "message": f"Kubernetes API error ({exc.status}): {exc.reason}",
            }

    def delete_pod(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Delete a pod with optional server-side dry-run."""
        try:
            pod = self.core_v1.read_namespaced_pod(name=name, namespace=namespace)
            before = {"phase": pod.status.phase, "node": pod.spec.node_name}
            kwargs: dict[str, Any] = {"name": name, "namespace": namespace}
            if dry_run:
                kwargs["dry_run"] = "All"
            self.core_v1.delete_namespaced_pod(**kwargs)
            return {
                "preview": f"Delete pod {namespace}/{name} (node={before['node']})",
                "before": before,
                "after": {"deleted": True},
                "dry_run_passed": True,
                "message": "dry-run succeeded" if dry_run else "pod deleted",
            }
        except ApiException as exc:
            return {
                "preview": f"Delete pod {namespace}/{name}",
                "before": {},
                "after": {"deleted": True},
                "dry_run_passed": False,
                "message": f"Kubernetes API error ({exc.status}): {exc.reason}",
            }


class MockK8sBackend:
    """In-memory mock Kubernetes cluster for offline verification and demos."""

    def __init__(self) -> None:
        self.nodes: list[dict[str, Any]] = [
            {
                "name": "k8s-worker-01",
                "ready": True,
                "conditions": {
                    "Ready": "True",
                    "MemoryPressure": "False",
                    "DiskPressure": "False",
                    "PIDPressure": "False",
                },
                "allocatable_gpus": 2,
                "capacity_gpus": 2,
                "memory_allocatable": "128Gi",
            },
            {
                "name": "k8s-worker-02",
                "ready": True,
                "conditions": {
                    "Ready": "True",
                    "MemoryPressure": "True",
                    "DiskPressure": "False",
                    "PIDPressure": "False",
                },
                "allocatable_gpus": 2,
                "capacity_gpus": 2,
                "memory_allocatable": "64Gi",
            },
        ]
        self.pods: dict[tuple[str, str], dict[str, Any]] = {
            ("default", "trainer-api-7d9f"): {
                "namespace": "default",
                "name": "trainer-api-7d9f",
                "node": "k8s-worker-01",
                "phase": "Running",
                "reason": "CrashLoopBackOff",
                "restarts": 7,
            },
            ("default", "infer-worker-0"): {
                "namespace": "default",
                "name": "infer-worker-0",
                "node": "k8s-worker-02",
                "phase": "Failed",
                "reason": "OOMKilled",
                "restarts": 3,
            },
            ("default", "llm-eval-job"): {
                "namespace": "default",
                "name": "llm-eval-job",
                "node": None,
                "phase": "Pending",
                "reason": "FailedScheduling",
                "restarts": 0,
            },
        }
        self.events: dict[tuple[str, str], list[dict[str, Any]]] = {
            ("default", "trainer-api-7d9f"): [
                {
                    "type": "Warning",
                    "reason": "BackOff",
                    "count": 7,
                    "message": "Back-off restarting failed container trainer-api",
                    "last_seen": "2026-12-03T18:00:00+00:00",
                }
            ],
            ("default", "infer-worker-0"): [
                {
                    "type": "Warning",
                    "reason": "OOMKilling",
                    "count": 1,
                    "message": "Memory cgroup out of memory: Killed process 1284 (python)",
                    "last_seen": "2026-12-03T18:02:00+00:00",
                }
            ],
            ("default", "llm-eval-job"): [
                {
                    "type": "Warning",
                    "reason": "FailedScheduling",
                    "count": 4,
                    "message": "0/2 nodes are available: 2 Insufficient nvidia.com/gpu.",
                    "last_seen": "2026-12-03T18:05:00+00:00",
                }
            ],
        }
        self.logs: dict[tuple[str, str], str] = {
            ("default", "trainer-api-7d9f"): (
                "INFO starting trainer-api server\n"
                "ERROR KeyError: 'MODEL_CHECKPOINT_URI' missing in environment\n"
                "Traceback: exiting with code 1"
            ),
            ("default", "infer-worker-0"): (
                "INFO loading 32B weights onto CPU RAM buffer\n"
                "WARN resident memory reached 61.8GiB\n"
                "Killed (exit code 137)"
            ),
            ("default", "llm-eval-job"): "",
        }
        # alice's GPU job on gpu-node-01 runs in this pod (see MockSSHRunner cgroups).
        self.pod_uids: dict[str, tuple[str, str]] = {
            "6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b": ("ml-team", "llama-finetune-0"),
        }
        self.deployments: dict[tuple[str, str], dict[str, Any]] = {
            ("default", "trainer-api"): {
                "namespace": "default",
                "name": "trainer-api",
                "replicas": 2,
                "restarted_at": None,
            },
            ("kube-system", "coredns"): {
                "namespace": "kube-system",
                "name": "coredns",
                "replicas": 2,
                "restarted_at": None,
            },
        }

    def list_abnormal_pods(self, namespace: str | None = None) -> list[dict[str, Any]]:
        """Return unhealthy pods, optionally filtered by namespace."""
        return [
            deepcopy(pod)
            for (ns, _), pod in sorted(self.pods.items())
            if namespace is None or ns == namespace
        ]

    def get_pod_events(
        self, pod_name: str, namespace: str = "default"
    ) -> list[dict[str, Any]]:
        """Return events recorded for a mock pod."""
        return deepcopy(self.events.get((namespace, pod_name), []))

    def get_pod_logs(
        self,
        pod_name: str,
        namespace: str = "default",
        container: str | None = None,
        tail_lines: int = 100,
        previous: bool = False,
    ) -> dict[str, Any]:
        """Return tail logs for a mock pod."""
        raw = self.logs.get((namespace, pod_name), "")
        lines = raw.splitlines()[-tail_lines:] if raw else []
        return {
            "namespace": namespace,
            "pod_name": pod_name,
            "container": container,
            "tail_lines": tail_lines,
            "previous": previous,
            "logs": "\n".join(lines),
        }

    def get_node_status(self) -> list[dict[str, Any]]:
        """Return mock cluster node health and GPU allocations."""
        return deepcopy(self.nodes)

    def pod_uid_index(self) -> dict[str, tuple[str, str]]:
        """Return the UIDs of mock pods (matches MockSSHRunner's cgroup output)."""
        return dict(self.pod_uids)

    def scale_deployment(
        self,
        name: str,
        namespace: str = "default",
        replicas: int = 1,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Preview or apply deployment scaling in mock state."""
        dep = self.deployments.get((namespace, name))
        if dep is None:
            return {
                "preview": f"Scale deployment {namespace}/{name} -> {replicas}",
                "before": {},
                "after": {"replicas": replicas},
                "dry_run_passed": False,
                "message": f"deployments.apps \"{name}\" not found in namespace \"{namespace}\"",
            }
        before = {"replicas": dep["replicas"]}
        after = {"replicas": replicas}
        if not dry_run:
            dep["replicas"] = replicas
        return {
            "preview": f"Scale deployment {namespace}/{name}: replicas {before['replicas']} -> {replicas}",
            "before": before,
            "after": after,
            "dry_run_passed": True,
            "message": "dry-run succeeded" if dry_run else "deployment scaled",
        }

    def restart_deployment(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Preview or apply a rolling restart in mock state."""
        dep = self.deployments.get((namespace, name))
        ts = datetime.now(timezone.utc).isoformat()
        if dep is None:
            return {
                "preview": f"Rolling restart deployment {namespace}/{name}",
                "before": {},
                "after": {"restarted_at": ts},
                "dry_run_passed": False,
                "message": f"deployments.apps \"{name}\" not found in namespace \"{namespace}\"",
            }
        before = {"restarted_at": dep["restarted_at"]}
        after = {"restarted_at": ts}
        if not dry_run:
            dep["restarted_at"] = ts
        return {
            "preview": f"Rolling restart deployment {namespace}/{name} (restartedAt={ts})",
            "before": before,
            "after": after,
            "dry_run_passed": True,
            "message": "dry-run succeeded" if dry_run else "deployment rollout triggered",
        }

    def delete_pod(
        self,
        name: str,
        namespace: str = "default",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Preview or apply pod deletion in mock state."""
        pod = self.pods.get((namespace, name))
        if pod is None:
            return {
                "preview": f"Delete pod {namespace}/{name}",
                "before": {},
                "after": {"deleted": True},
                "dry_run_passed": False,
                "message": f"pods \"{name}\" not found in namespace \"{namespace}\"",
            }
        before = {"phase": pod["phase"], "node": pod["node"]}
        if not dry_run:
            del self.pods[(namespace, name)]
        return {
            "preview": f"Delete pod {namespace}/{name} (node={pod['node']})",
            "before": before,
            "after": {"deleted": True},
            "dry_run_passed": True,
            "message": "dry-run succeeded" if dry_run else "pod deleted",
        }
