"""Pure parsers and concurrent host GPU telemetry collector."""

from __future__ import annotations

import csv
import re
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
# /proc/<pid>/cgroup is world-readable, so a non-root SSH user can map a GPU process
# to its Kubernetes pod without any node-side agent. grep -H prefixes the file name.
CGROUP_CMD_TEMPLATE = "grep -H . {paths}"

_NA_TOKENS = {"", "[N/A]", "N/A", "[Not Supported]", "Not Supported", "-"}

_CGROUP_LINE = re.compile(r"^/proc/(\d+)/cgroup:(.*)$")
# kubelet names pod cgroups "pod<uid>" (cgroupfs driver, dashes) or
# "kubepods-<qos>-pod<uid>.slice" (systemd driver, dashes become underscores).
_POD_UID = re.compile(
    r"pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})"
)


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


def parse_pod_uids(raw: str) -> dict[int, str]:
    """Parse `grep -H . /proc/<pid>/cgroup ...` output into {pid: pod_uid}.

    PIDs outside Kubernetes (bare metal, plain Docker) have no pod segment and are
    left out, so they keep being billed to their Linux user.
    """
    uids: dict[int, str] = {}
    for line in raw.splitlines():
        m = _CGROUP_LINE.match(line.strip())
        if not m:
            continue
        pod = _POD_UID.search(m.group(2))
        if pod:
            uids.setdefault(int(m.group(1)), pod.group(1).replace("_", "-"))
    return uids


def resolve_pod_names(
    results: list[HostPollResult], uid_index: dict[str, tuple[str, str]]
) -> None:
    """Fill pod_namespace/pod_name in place from a {pod_uid: (namespace, name)} index.

    Resolve at poll time: training pods are often gone by the time the bill is read.
    """
    for result in results:
        for card in result.cards:
            for proc in card.processes:
                if proc.pod_uid and proc.pod_uid in uid_index:
                    proc.pod_namespace, proc.pod_name = uid_index[proc.pod_uid]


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
            pod_uids: dict[int, str] = {}
            if pids:
                pid_arg = ",".join(str(pid) for pid in pids)
                ps_rc, ps_out, _ = runner.run(
                    host, PS_CMD_TEMPLATE.format(pids=pid_arg)
                )
                if ps_rc == 0 and ps_out.strip():
                    ps_info = parse_ps_output(ps_out)
                # grep exits non-zero if a process already exited; the rest still count.
                _, cg_out, _ = runner.run(
                    host,
                    CGROUP_CMD_TEMPLATE.format(
                        paths=" ".join(f"/proc/{pid}/cgroup" for pid in pids)
                    ),
                )
                pod_uids = parse_pod_uids(cg_out)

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
                        pod_uid=pod_uids.get(pid),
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
