"""Pure parsers and concurrent host GPU telemetry collector."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from gpu_k8s_copilot.config import HostConfig
from gpu_k8s_copilot.gpu_monitor.models import (
    GPUCardMetrics,
    GPUProcess,
    HostPollResult,
)
from gpu_k8s_copilot.gpu_monitor.ssh_runner import SSHRunner

GPU_QUERY_CMD = (
    "nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,"
    "memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits"
)
APPS_QUERY_CMD = (
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory "
    "--format=csv,noheader,nounits"
)
PS_CMD_TEMPLATE = "ps -o pid=,user:64=,etimes=,comm= -p {pids}"

_NA_TOKENS = {"", "[N/A]", "N/A", "[Not Supported]", "Not Supported", "-"}


def _parse_float(raw: str) -> float | None:
    token = raw.strip()
    if token in _NA_TOKENS:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _parse_int(raw: str) -> int | None:
    token = raw.strip()
    if token in _NA_TOKENS:
        return None
    try:
        return int(token)
    except ValueError:
        return None


def parse_gpu_csv(raw: str) -> list[GPUCardMetrics]:
    """Parse `nvidia-smi --query-gpu=...` CSV output into GPUCardMetrics list."""
    cards: list[GPUCardMetrics] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        fields = [col.strip() for col in next(csv.reader([stripped]))]
        if len(fields) < 7:
            continue
        index = _parse_int(fields[0])
        uuid = fields[1]
        name = fields[2]
        if index is None or not uuid or not name:
            continue
        util_pct = _parse_float(fields[3])
        mem_used_mb = _parse_float(fields[4])
        mem_total_mb = _parse_float(fields[5])
        temp_c = _parse_float(fields[6])
        cards.append(
            GPUCardMetrics(
                index=index,
                uuid=uuid,
                name=name,
                util_pct=util_pct if util_pct is not None else 0.0,
                mem_used_mb=mem_used_mb if mem_used_mb is not None else 0.0,
                mem_total_mb=mem_total_mb if mem_total_mb is not None else 0.0,
                temp_c=temp_c,
            )
        )
    return cards


def parse_compute_apps_csv(raw: str) -> list[tuple[str, int, float]]:
    """Parse `nvidia-smi --query-compute-apps=...` CSV output into (uuid, pid, mem_mb)."""
    apps: list[tuple[str, int, float]] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or "No running processes found" in stripped:
            continue
        fields = [col.strip() for col in next(csv.reader([stripped]))]
        if len(fields) < 3:
            continue
        gpu_uuid = fields[0]
        pid = _parse_int(fields[1])
        if not gpu_uuid or pid is None:
            continue
        mem_mb = _parse_float(fields[2])
        apps.append((gpu_uuid, pid, mem_mb if mem_mb is not None else 0.0))
    return apps


def parse_ps_output(raw: str) -> dict[int, tuple[str, int, str]]:
    """Parse `ps -o pid=,user=,etimes=,comm= -p ...` output by PID."""
    processes: dict[int, tuple[str, int, str]] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 3)
        if len(parts) < 4:
            continue
        pid = _parse_int(parts[0])
        if pid is None:
            continue
        username = parts[1].strip() or "unknown"
        elapsed_sec = _parse_int(parts[2])
        command = parts[3].strip() or "unknown"
        processes[pid] = (
            username,
            elapsed_sec if elapsed_sec is not None else 0,
            command,
        )
    return processes


def poll_host(host: HostConfig, runner: SSHRunner) -> HostPollResult:
    """Poll GPU metrics and active compute process owners from a single host."""
    polled_at = datetime.now(timezone.utc)
    try:
        rc, out, err = runner.run(host, GPU_QUERY_CMD)
        if rc != 0:
            msg = err.strip() or out.strip() or f"nvidia-smi exited with code {rc}"
            return HostPollResult(
                host_name=host.name,
                polled_at=polled_at,
                error=msg,
            )
        cards = parse_gpu_csv(out)
        if not cards and err.strip():
            return HostPollResult(
                host_name=host.name,
                polled_at=polled_at,
                error=err.strip(),
            )

        apps_rc, apps_out, _ = runner.run(host, APPS_QUERY_CMD)
        if apps_rc == 0 and apps_out.strip():
            apps = parse_compute_apps_csv(apps_out)
            pids = sorted({pid for _, pid, _ in apps})
            ps_info: dict[int, tuple[str, int, str]] = {}
            if pids:
                pid_arg = ",".join(str(pid) for pid in pids)
                ps_rc, ps_out, _ = runner.run(
                    host, PS_CMD_TEMPLATE.format(pids=pid_arg)
                )
                if ps_rc == 0 and ps_out.strip():
                    ps_info = parse_ps_output(ps_out)

            by_uuid = {card.uuid: card for card in cards}
            for gpu_uuid, pid, mem_mb in apps:
                card = by_uuid.get(gpu_uuid)
                if card is None:
                    continue
                username, elapsed_sec, command = ps_info.get(
                    pid, ("unknown", 0, "unknown")
                )
                card.processes.append(
                    GPUProcess(
                        pid=pid,
                        username=username,
                        mem_used_mb=mem_mb,
                        elapsed_sec=elapsed_sec,
                        command=command,
                    )
                )

        return HostPollResult(
            host_name=host.name,
            polled_at=polled_at,
            cards=cards,
        )
    except Exception as exc:
        return HostPollResult(
            host_name=host.name,
            polled_at=polled_at,
            error=str(exc),
        )


def poll_hosts(hosts: list[HostConfig], runner: SSHRunner) -> list[HostPollResult]:
    """Concurrently poll all configured GPU hosts, preserving host order."""
    if not hosts:
        return []
    max_workers = min(8, max(1, len(hosts)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda h: poll_host(h, runner), hosts))
