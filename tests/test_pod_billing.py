"""GPU process -> Kubernetes pod attribution (cgroup over SSH) and per-pod billing."""

from __future__ import annotations

import sqlite3

from click.testing import CliRunner

from gpu_k8s_copilot.cli import main
from gpu_k8s_copilot.gpu_monitor.collector import parse_pod_uids, poll_hosts, resolve_pod_names
from gpu_k8s_copilot.gpu_monitor.ssh_runner import MockSSHRunner, default_mock_hosts
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.k8s_tools.backend import MockK8sBackend

UID = "1b2c3d4e-5f60-4a7b-8c9d-0e1f2a3b4c5d"


def test_parse_pod_uids_handles_cgroup_drivers_and_non_k8s_processes() -> None:
    raw = "\n".join(
        [
            # cgroup v1 + cgroupfs driver: several lines per pid, dashes kept
            "/proc/100/cgroup:12:memory:/kubepods/burstable/pod" + UID + "/0a1b2c",
            "/proc/100/cgroup:11:cpu,cpuacct:/kubepods/burstable/pod" + UID + "/0a1b2c",
            # cgroup v2 + systemd driver, Guaranteed QoS: dashes become underscores
            "/proc/200/cgroup:0::/kubepods.slice/kubepods-pod" + UID.replace("-", "_")
            + ".slice/cri-containerd-9f.scope",
            # plain Docker and a login session: not Kubernetes
            "/proc/300/cgroup:0::/system.slice/docker-4be1c0ffee.scope",
            "/proc/400/cgroup:0::/user.slice/user-1000.slice/session-2.scope",
            "garbage line",
        ]
    )
    assert parse_pod_uids(raw) == {100: UID, 200: UID}


def test_mock_poll_attributes_k8s_process_and_leaves_bare_metal_alone() -> None:
    results = poll_hosts(default_mock_hosts(), MockSSHRunner())
    resolve_pod_names(results, MockK8sBackend().pod_uid_index())
    alice = results[0].cards[0].processes[0]
    bob = results[1].cards[0].processes[0]
    assert (alice.pod_namespace, alice.pod_name) == ("ml-team", "llama-finetune-0")
    assert alice.pod_uid == "6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b"
    assert bob.pod_uid is None and bob.pod_name is None


def test_ledger_groups_by_namespace_and_pod_with_fallbacks(tmp_path) -> None:
    store = MetricsStore(tmp_path / "pods.db")
    results = poll_hosts(default_mock_hosts(), MockSSHRunner())
    resolve_pod_names(results, MockK8sBackend().pod_uid_index())
    store.record_poll_results(results)

    # A pod that ended before its name could be resolved keeps its UID.
    unresolved = poll_hosts(default_mock_hosts(), MockSSHRunner())
    store.record_poll_results(unresolved)

    def owners(group_by: str) -> list[str]:
        return sorted(r.username for r in store.summarize_user_gpu_hours(group_by=group_by))

    assert owners("user") == ["alice", "bob"]
    assert owners("namespace") == [
        "host:bob", "ml-team", "pod-uid:6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b",
    ]
    assert "ml-team/llama-finetune-0" in owners("pod")


def test_existing_database_gains_pod_columns(tmp_path) -> None:
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE gpu_samples (id INTEGER PRIMARY KEY AUTOINCREMENT, host_name TEXT NOT NULL,
            polled_at TEXT NOT NULL, gpu_index INTEGER NOT NULL, gpu_uuid TEXT NOT NULL,
            gpu_name TEXT NOT NULL, util_pct REAL NOT NULL, mem_used_mb REAL NOT NULL,
            mem_total_mb REAL NOT NULL, temp_c REAL);
        CREATE TABLE gpu_process_samples (id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_id INTEGER NOT NULL REFERENCES gpu_samples(id) ON DELETE CASCADE,
            pid INTEGER NOT NULL, username TEXT NOT NULL, mem_used_mb REAL NOT NULL,
            elapsed_sec INTEGER NOT NULL, command TEXT NOT NULL);
        """
    )
    conn.close()

    store = MetricsStore(db)
    results = poll_hosts(default_mock_hosts(), MockSSHRunner())
    resolve_pod_names(results, MockK8sBackend().pod_uid_index())
    assert store.record_poll_results(results) == 4
    assert "ml-team" in [r.username for r in store.summarize_user_gpu_hours(group_by="namespace")]


def test_cli_poll_resolve_pods_then_ledger_by_pod(tmp_path) -> None:
    db = str(tmp_path / "cli.db")
    runner = CliRunner()
    res = runner.invoke(main, ["gpu", "poll", "--mock", "--resolve-pods", "--db", db])
    assert res.exit_code == 0, res.output
    assert "ml-team/llama-finetune-0" in res.output
    res = runner.invoke(main, ["gpu", "ledger", "--db", db, "--by", "pod", "--format", "json"])
    assert res.exit_code == 0, res.output
    assert "ml-team/llama-finetune-0" in res.output and "host:bob" in res.output


def test_cli_poll_resolve_pods_keeps_collecting_without_kubeconfig(tmp_path, monkeypatch) -> None:
    import gpu_k8s_copilot.cli as cli

    class FakeParamiko:  # real-host code path, mock data, no network
        def __init__(self, **_kwargs) -> None:
            self._mock = MockSSHRunner()

        def run(self, host, command):
            return self._mock.run(host, command)

        def close(self) -> None: ...

    def no_cluster():
        raise RuntimeError("Service host/port is not set.")

    monkeypatch.setattr(cli, "ParamikoSSHRunner", FakeParamiko)
    monkeypatch.setattr(cli, "RealK8sBackend", no_cluster)
    cfg = tmp_path / "hosts.yaml"
    cfg.write_text(
        "hosts:\n  - {name: gpu-node-01, host: 10.0.10.11}\n  - {name: gpu-node-02, host: 10.0.10.12}\n",
        encoding="utf-8",
    )
    db = tmp_path / "nokube.db"
    res = CliRunner().invoke(main, ["gpu", "poll", "--config", str(cfg), "--db", str(db), "--resolve-pods"])
    assert res.exit_code == 0, res.output
    assert "could not resolve pod names" in res.stderr
    assert "Recorded 4 GPU sample(s)" in res.stdout
    # UIDs are still stored, so the pod shows up once names can be resolved later.
    owners = [r.username for r in MetricsStore(db).summarize_user_gpu_hours(group_by="pod")]
    assert "pod-uid:6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b" in owners
