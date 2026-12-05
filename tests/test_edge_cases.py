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


def _record(store: MetricsStore, host: str, ts, util: float, mem: float, user: str | None) -> None:
    from gpu_k8s_copilot.gpu_monitor.models import GPUCardMetrics, GPUProcess, HostPollResult

    procs = (
        [GPUProcess(pid=1, username=user, mem_used_mb=mem, elapsed_sec=1, command="python")]
        if user
        else []
    )
    store.record_poll_results(
        [
            HostPollResult(
                host_name=host,
                polled_at=ts,
                cards=[
                    GPUCardMetrics(
                        index=0, uuid=f"{host}-0", name="RTX", util_pct=util,
                        mem_used_mb=mem, mem_total_mb=12288.0, temp_c=40.0, processes=procs,
                    )
                ],
            )
        ]
    )


def test_idle_detection_ignores_hosts_that_stopped_reporting() -> None:
    from datetime import datetime, timedelta, timezone

    store = MetricsStore(":memory:")
    t0 = datetime.now(timezone.utc) - timedelta(hours=2)
    for i in range(3):  # removed-host: idle samples, then it disappears
        _record(store, "removed-host", t0 + timedelta(minutes=5 * i), 0.0, 4000.0, "bob")
    for i in range(13):  # live-host keeps reporting for another hour
        _record(store, "live-host", t0 + timedelta(minutes=5 * i), 0.0, 0.0, None)

    alerts = store.detect_idle_gpus(IdlePolicy())
    assert [a.host_name for a in alerts] == ["live-host"]


def test_first_sample_uses_observed_cadence_not_default_interval() -> None:
    from datetime import datetime, timedelta, timezone

    store = MetricsStore(":memory:")
    t0 = datetime.now(timezone.utc) - timedelta(minutes=5)
    for i in range(3):  # polled every 4s, e.g. `gpu poll --rounds 3 --interval 4`
        _record(store, "n1", t0 + timedelta(seconds=4 * i), 100.0, 500.0, "alice")

    rows = store.summarize_user_gpu_hours(hours=1.0, default_interval_sec=300)
    assert rows[0].gpu_hours == round(12 / 3600.0, 4)


def test_paramiko_runner_drains_output_before_waiting_for_exit(monkeypatch) -> None:
    # Waiting for the exit status before reading stdout deadlocks once the remote
    # output exceeds the SSH channel window: the remote side blocks on write.
    from gpu_k8s_copilot.config import HostConfig
    from gpu_k8s_copilot.gpu_monitor import ssh_runner

    state = {"stdout_read": False}

    class FakeChannel:
        def recv_exit_status(self) -> int:
            assert state["stdout_read"], "exit status awaited before stdout was drained"
            return 0

    class FakeStream:
        def __init__(self, data: bytes, is_stdout: bool) -> None:
            self.data, self.is_stdout, self.channel = data, is_stdout, FakeChannel()

        def read(self) -> bytes:
            if self.is_stdout:
                state["stdout_read"] = True
            return self.data

    class FakeClient:
        def set_missing_host_key_policy(self, _policy) -> None: ...
        def load_system_host_keys(self, _path) -> None: ...
        def connect(self, **_kwargs) -> None: ...
        def close(self) -> None: ...

        def exec_command(self, _command, timeout=None):
            return None, FakeStream(b"out", True), FakeStream(b"", False)

    monkeypatch.setattr(ssh_runner.paramiko, "SSHClient", FakeClient)
    rc, out, _ = ssh_runner.ParamikoSSHRunner().run(HostConfig(name="h", host="h"), "true")
    assert (rc, out) == (0, "out")


def _fake_paramiko(monkeypatch, fail_exec: set[int] | None = None) -> dict:
    from gpu_k8s_copilot.gpu_monitor import ssh_runner

    stats = {"connects": 0, "execs": 0, "closed": 0}
    fail_exec = fail_exec or set()

    class Transport:
        def __init__(self) -> None:
            self.active = True

        def is_active(self) -> bool:
            return self.active

    class Stream:
        def __init__(self, data: bytes) -> None:
            self.data = data
            self.channel = type("C", (), {"recv_exit_status": lambda _self: 0})()

        def read(self) -> bytes:
            return self.data

    class FakeClient:
        def __init__(self) -> None:
            self.transport = Transport()

        def set_missing_host_key_policy(self, _policy) -> None: ...
        def load_system_host_keys(self, _path) -> None: ...

        def connect(self, **_kwargs) -> None:
            stats["connects"] += 1

        def get_transport(self):
            return self.transport

        def close(self) -> None:
            stats["closed"] += 1
            self.transport.active = False

        def exec_command(self, command, timeout=None):
            stats["execs"] += 1
            if stats["execs"] in fail_exec:
                raise EOFError("connection reset")
            return None, Stream(command.encode()), Stream(b"")

    monkeypatch.setattr(ssh_runner.paramiko, "SSHClient", FakeClient)
    return stats


def test_paramiko_runner_reuses_one_connection_per_host(monkeypatch) -> None:
    from gpu_k8s_copilot.config import HostConfig
    from gpu_k8s_copilot.gpu_monitor.ssh_runner import ParamikoSSHRunner

    stats = _fake_paramiko(monkeypatch)
    runner = ParamikoSSHRunner()
    a, b = HostConfig(name="a", host="10.0.0.1"), HostConfig(name="b", host="10.0.0.2")
    for _ in range(2):  # two poll rounds, 3 commands each
        for cmd in ("gpu", "apps", "ps"):
            assert runner.run(a, cmd) == (0, cmd, "")
    runner.run(b, "gpu")
    assert stats["connects"] == 2
    runner.close()
    assert stats["closed"] == 2


def test_paramiko_runner_reconnects_after_broken_connection(monkeypatch) -> None:
    from gpu_k8s_copilot.config import HostConfig
    from gpu_k8s_copilot.gpu_monitor.ssh_runner import ParamikoSSHRunner

    stats = _fake_paramiko(monkeypatch, fail_exec={2})
    runner = ParamikoSSHRunner()
    host = HostConfig(name="a", host="10.0.0.1")
    runner.run(host, "gpu")
    with pytest.raises(EOFError):
        runner.run(host, "apps")
    assert runner.run(host, "apps") == (0, "apps", "")
    assert stats["connects"] == 2


def test_paramiko_runner_rejects_unknown_hosts_by_default(monkeypatch, tmp_path) -> None:
    import paramiko

    from gpu_k8s_copilot.config import HostConfig
    from gpu_k8s_copilot.gpu_monitor import ssh_runner

    policies = []
    _fake_paramiko(monkeypatch)
    fake = ssh_runner.paramiko.SSHClient
    monkeypatch.setattr(fake, "set_missing_host_key_policy", lambda _self, p: policies.append(p))
    host = HostConfig(name="a", host="10.0.0.1")
    ssh_runner.ParamikoSSHRunner(known_hosts=tmp_path / "kh").run(host, "gpu")
    ssh_runner.ParamikoSSHRunner(trust_new_hosts=True, known_hosts=tmp_path / "kh").run(host, "gpu")
    assert isinstance(policies[0], paramiko.RejectPolicy)
    assert isinstance(policies[1], ssh_runner.AcceptNewPolicy)


def test_accept_new_policy_appends_known_hosts_entry(tmp_path) -> None:
    import paramiko

    from gpu_k8s_copilot.gpu_monitor.ssh_runner import AcceptNewPolicy

    known_hosts = tmp_path / "ssh" / "known_hosts"
    known_hosts.parent.mkdir()
    known_hosts.write_text("# keep me\n", encoding="utf-8")
    key = paramiko.RSAKey.generate(1024)
    AcceptNewPolicy(known_hosts).missing_host_key(None, "[10.0.0.1]:2222", key)
    assert known_hosts.read_text(encoding="utf-8").startswith("# keep me\n")
    assert paramiko.HostKeys(str(known_hosts)).lookup("[10.0.0.1]:2222")["ssh-rsa"] == key
