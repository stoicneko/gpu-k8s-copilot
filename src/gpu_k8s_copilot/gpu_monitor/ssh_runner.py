"""SSH execution abstractions for real and simulated GPU hosts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import paramiko

from gpu_k8s_copilot.config import HostConfig


class SSHRunner(Protocol):
    """Protocol for running shell commands on a remote GPU host."""

    def run(self, host: HostConfig, command: str) -> tuple[int, str, str]:
        """Execute a command and return (exit_code, stdout, stderr)."""
        ...


class ParamikoSSHRunner:
    """SSH command runner backed by Paramiko with strict timeouts."""

    def run(self, host: HostConfig, command: str) -> tuple[int, str, str]:
        """Connect to a host via SSH, run a command, and close cleanly."""
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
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
            _, stdout, stderr = client.exec_command(
                command, timeout=host.timeout_sec
            )
            # Drain output before waiting for the exit status: otherwise output larger
            # than the channel window blocks the remote side and both ends deadlock.
            out_text = stdout.read().decode("utf-8", errors="replace")
            err_text = stderr.read().decode("utf-8", errors="replace")
            exit_code = stdout.channel.recv_exit_status()
            return exit_code, out_text, err_text
        finally:
            client.close()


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

        return 1, "", f"Unsupported mock command: {command}"
