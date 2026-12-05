"""SSH execution abstractions for real and simulated GPU hosts."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Protocol

import paramiko

from gpu_k8s_copilot.config import HostConfig


class SSHRunner(Protocol):
    """Protocol for running shell commands on a remote GPU host."""

    def run(self, host: HostConfig, command: str) -> tuple[int, str, str]:
        """Execute a command and return (exit_code, stdout, stderr)."""
        ...


DEFAULT_KNOWN_HOSTS = Path("~/.ssh/known_hosts").expanduser()


class AcceptNewPolicy(paramiko.MissingHostKeyPolicy):
    """Trust-on-first-use, like `ssh -o StrictHostKeyChecking=accept-new`.

    An unknown host's key is appended to known_hosts; a host whose key *changed*
    never reaches this policy (Paramiko raises BadHostKeyException first).
    """

    def __init__(self, known_hosts: Path) -> None:
        self.known_hosts = known_hosts
        self._lock = threading.Lock()

    def missing_host_key(self, client, hostname, key) -> None:
        line = paramiko.hostkeys.HostKeyEntry([hostname], key).to_line()
        with self._lock:
            self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
            with self.known_hosts.open("a", encoding="utf-8") as fh:
                fh.write(line)


class ParamikoSSHRunner:
    """SSH command runner backed by Paramiko with strict timeouts.

    One connection per host is kept open and reused for every command, so a poll
    (3 commands) pays the SSH handshake once instead of three times. Call close()
    when done.

    Host keys are verified against known_hosts; unknown hosts are rejected unless
    trust_new_hosts is set, in which case their keys are recorded on first contact.
    """

    def __init__(
        self, trust_new_hosts: bool = False, known_hosts: Path = DEFAULT_KNOWN_HOSTS
    ) -> None:
        self._clients: dict[tuple[str, int, str], paramiko.SSHClient] = {}
        self._lock = threading.Lock()
        self.known_hosts = known_hosts
        self._policy: paramiko.MissingHostKeyPolicy = (
            AcceptNewPolicy(known_hosts) if trust_new_hosts else paramiko.RejectPolicy()
        )

    def run(self, host: HostConfig, command: str) -> tuple[int, str, str]:
        """Run a command over the host's cached connection, connecting if needed."""
        key = (host.host, host.port, host.username)
        client = self._get_client(key, host)
        try:
            _, stdout, stderr = client.exec_command(
                command, timeout=host.timeout_sec
            )
            # Drain output before waiting for the exit status: otherwise output larger
            # than the channel window blocks the remote side and both ends deadlock.
            out_text = stdout.read().decode("utf-8", errors="replace")
            err_text = stderr.read().decode("utf-8", errors="replace")
            exit_code = stdout.channel.recv_exit_status()
            return exit_code, out_text, err_text
        except Exception:
            # Drop a possibly broken connection so the next call reconnects.
            self._evict(key)
            raise

    def close(self) -> None:
        """Close every cached connection."""
        with self._lock:
            clients, self._clients = list(self._clients.values()), {}
        for client in clients:
            client.close()

    def _get_client(
        self, key: tuple[str, int, str], host: HostConfig
    ) -> paramiko.SSHClient:
        with self._lock:
            client = self._clients.get(key)
        transport = client.get_transport() if client is not None else None
        if transport is not None and transport.is_active():
            return client
        if client is not None:
            self._evict(key)
        client = self._connect(host)
        with self._lock:
            self._clients[key] = client
        return client

    def _evict(self, key: tuple[str, int, str]) -> None:
        with self._lock:
            client = self._clients.pop(key, None)
        if client is not None:
            client.close()

    def _connect(self, host: HostConfig) -> paramiko.SSHClient:
        client = paramiko.SSHClient()
        if self.known_hosts.exists():
            client.load_system_host_keys(str(self.known_hosts))
        client.set_missing_host_key_policy(self._policy)
        password = os.getenv(host.password_env) if host.password_env else None
        key_filename = (
            str(Path(host.key_path).expanduser()) if host.key_path else None
        )
        try:
            client.connect(
                hostname=host.host,
                port=host.port,
                username=host.username,
                password=password,
                key_filename=key_filename,
                timeout=host.timeout_sec,
                banner_timeout=host.timeout_sec,
                auth_timeout=host.timeout_sec,
                look_for_keys=key_filename is None and password is None,
                allow_agent=key_filename is None and password is None,
            )
        except Exception:
            client.close()
            raise
        return client


_MOCK_HOST_DATA: dict[str, dict[str, object]] = {
    "gpu-node-01": {
        "gpus": [
            "0, GPU-4090-0001, NVIDIA GeForce RTX 4090, 92, 20480, 24564, 74",
            "1, GPU-4090-0002, NVIDIA GeForce RTX 4090, 0, 12, 24564, 36",
        ],
        "apps": [
            "GPU-4090-0001, 41201, 20480",
        ],
        "ps": {
            41201: "41201 alice 5420 python",
        },
        # alice's job runs in a K8s pod (systemd cgroup driver: UID dashes -> underscores).
        "cgroup": {
            41201: "0::/kubepods.slice/kubepods-burstable.slice/"
            "kubepods-burstable-pod6f1c2a9e_3b4d_4e5f_8a7b_9c0d1e2f3a4b.slice/"
            "cri-containerd-4c1f9a.scope",
        },
    },
    "gpu-node-02": {
        "gpus": [
            "0, GPU-A100-0001, NVIDIA A100-SXM4-80GB, 1, 18240, 81920, 41",
            "1, GPU-A100-0002, NVIDIA A100-SXM4-80GB, 0, 0, 81920, 34",
        ],
        "apps": [
            "GPU-A100-0001, 51890, 18240",
        ],
        "ps": {
            51890: "51890 bob 19400 python",
        },
        # bob runs directly on the host, outside Kubernetes.
        "cgroup": {
            51890: "0::/user.slice/user-1001.slice/session-3.scope",
        },
    },
}


def default_mock_hosts() -> list[HostConfig]:
    """Return the default 2-host inventory matching MockSSHRunner."""
    return [
        HostConfig(name="gpu-node-01", host="10.0.10.11", username="ubuntu"),
        HostConfig(name="gpu-node-02", host="10.0.10.12", username="ubuntu"),
    ]


class MockSSHRunner:
    """Deterministic SSH runner simulating two multi-GPU cluster nodes."""

    def __init__(self, failing_hosts: set[str] | None = None) -> None:
        self.failing_hosts = failing_hosts or set()

    def run(self, host: HostConfig, command: str) -> tuple[int, str, str]:
        """Return deterministic nvidia-smi and ps outputs for mock hosts."""
        if host.name in self.failing_hosts:
            return 255, "", f"ssh: connect to host {host.host} port {host.port}: Connection timed out"

        node = _MOCK_HOST_DATA.get(host.name)
        if node is None:
            return 1, "", f"Unknown mock host: {host.name}"

        if "--query-gpu=" in command:
            lines = node["gpus"]
            assert isinstance(lines, list)
            return 0, "\n".join(lines) + "\n", ""

        if "--query-compute-apps=" in command:
            lines = node["apps"]
            assert isinstance(lines, list)
            return 0, ("\n".join(lines) + "\n") if lines else "", ""

        if command.strip().startswith("ps "):
            ps_map = node["ps"]
            assert isinstance(ps_map, dict)
            pid_token = command.split("-p", 1)[-1].strip()
            lines = []
            for raw_pid in pid_token.split(","):
                raw_pid = raw_pid.strip()
                if raw_pid.isdigit() and int(raw_pid) in ps_map:
                    lines.append(str(ps_map[int(raw_pid)]))
            return 0, ("\n".join(lines) + "\n") if lines else "", ""

        if command.startswith("grep -H . "):
            cg_map = node["cgroup"]
            assert isinstance(cg_map, dict)
            lines = []
            for path in command.split()[3:]:
                raw_pid = path.split("/")[2]
                if raw_pid.isdigit() and int(raw_pid) in cg_map:
                    lines.append(f"{path}:{cg_map[int(raw_pid)]}")
            return 0, ("\n".join(lines) + "\n") if lines else "", ""

        return 1, "", f"Unsupported mock command: {command}"
