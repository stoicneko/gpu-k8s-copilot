"""Click + Rich CLI entrypoint (`gpu-ops`) for GPU monitoring and K8s Copilot."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gpu_k8s_copilot.agent.copilot import (
    LLMResponse,
    OpenAICompatibleClient,
    OpsCopilot,
    ToolCallRequest,
)
from gpu_k8s_copilot.config import (
    AppConfig,
    GuardPolicy,
    IdlePolicy,
    LLMConfig,
    load_hosts_config,
)
from gpu_k8s_copilot.gpu_monitor.collector import poll_hosts, resolve_pod_names
from gpu_k8s_copilot.gpu_monitor.ledger import (
    render_idle_alerts,
    render_poll_results,
    render_user_ledger,
)
from gpu_k8s_copilot.gpu_monitor.ssh_runner import (
    MockSSHRunner,
    ParamikoSSHRunner,
    default_mock_hosts,
)
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.guard.policy import GuardEngine
from gpu_k8s_copilot.guard.registry import build_tool_registry
from gpu_k8s_copilot.k8s_tools.backend import MockK8sBackend, RealK8sBackend


def _ensure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _console() -> Console:
    return Console(soft_wrap=True)


def _seed_mock_telemetry(store: MetricsStore, samples: int = 3) -> None:
    """Populate deterministic mock poll snapshots spaced 5 minutes apart."""
    runner = MockSSHRunner()
    hosts = default_mock_hosts()
    base_time = datetime.now(timezone.utc) - timedelta(minutes=5 * samples)
    uid_index = MockK8sBackend().pod_uid_index()
    for idx in range(samples):
        results = poll_hosts(hosts, runner)
        resolve_pod_names(results, uid_index)
        stamped = [
            res.model_copy(update={"polled_at": base_time + timedelta(minutes=5 * idx)})
            for res in results
        ]
        store.record_poll_results(stamped)


class _ScriptedDemoLLMClient:
    """Offline scripted LLMClient demonstrating multi-tool + guarded-write flow."""

    def __init__(self) -> None:
        self._turn = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self._turn += 1
        if self._turn == 1:
            return LLMResponse(
                content="Inspecting idle/zombie GPUs and abnormal Kubernetes pods.",
                tool_calls=[
                    ToolCallRequest(id="call_idle", name="list_idle_gpus", arguments={}),
                    ToolCallRequest(
                        id="call_pods", name="list_abnormal_pods", arguments={}
                    ),
                ],
            )
        if self._turn == 2:
            return LLMResponse(
                content="Checking llm-eval-job events and testing guarded scaling on trainer-api.",
                tool_calls=[
                    ToolCallRequest(
                        id="call_events",
                        name="get_pod_events",
                        arguments={"pod_name": "llm-eval-job", "namespace": "default"},
                    ),
                    ToolCallRequest(
                        id="call_scale",
                        name="scale_deployment",
                        arguments={
                            "name": "trainer-api",
                            "namespace": "default",
                            "replicas": 3,
                        },
                    ),
                ],
            )
        return LLMResponse(
            content=(
                "Diagnostic summary:\n"
                "1. Zombie GPU alert: gpu-node-02 GPU 0 (NVIDIA A100-SXM4-80GB) held by user `bob` "
                "(~18240 MiB VRAM allocated, <= 1% utilization across consecutive samples).\n"
                "2. Cluster pods: `llm-eval-job` is Pending due to `Insufficient nvidia.com/gpu`; "
                "`trainer-api-7d9f` is CrashLoopBackOff; `infer-worker-0` is OOMKilled.\n"
                "3. Guarded write check: `scale_deployment(default/trainer-api -> 3)` ran through "
                "policy + dry-run preview and was safely intercepted by the confirmation gate."
            ),
            tool_calls=[],
        )


@click.group()
def main() -> None:
    """gpu-ops: GPU cluster accounting & guarded Kubernetes AI Copilot."""
    _ensure_utf8_streams()


@main.group()
def gpu() -> None:
    """SSH-based GPU telemetry polling, GPU-hour ledger, and idle detection."""


@gpu.command("poll")
@click.option("--config", "config_path", type=click.Path(exists=True), default=None)
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option("--mock", is_flag=True, help="Use built-in MockSSHRunner.")
@click.option("--rounds", default=1, show_default=True, type=int)
@click.option("--interval", default=0.0, show_default=True, type=float)
@click.option(
    "--trust-new-hosts",
    is_flag=True,
    help="Record unknown host keys in ~/.ssh/known_hosts on first contact "
    "(default: reject hosts not already in known_hosts).",
)
@click.option(
    "--resolve-pods",
    is_flag=True,
    help="Resolve pod UIDs found in process cgroups to namespace/pod via the K8s API "
    "(KUBECONFIG; MockK8sBackend with --mock), so `gpu ledger --by` can bill pods.",
)
def gpu_poll(
    config_path: str | None,
    db_path: str,
    mock: bool,
    rounds: int,
    interval: float,
    trust_new_hosts: bool,
    resolve_pods: bool,
) -> None:
    """Poll GPU metrics from hosts via SSH (or mock runner) and save to SQLite."""
    app_cfg = load_hosts_config(config_path) if config_path else AppConfig()
    effective_db = db_path if db_path != "data/gpu_metrics.db" else app_cfg.db_path
    if mock or not app_cfg.hosts:
        hosts = app_cfg.hosts if (config_path and app_cfg.hosts) else default_mock_hosts()
        runner = MockSSHRunner()
    else:
        hosts = app_cfg.hosts
        runner = ParamikoSSHRunner(trust_new_hosts=trust_new_hosts)

    store = MetricsStore(effective_db)
    k8s_backend = None
    if resolve_pods:
        try:  # no kubeconfig / unreachable cluster: still collect, UIDs stay stored
            k8s_backend = MockK8sBackend() if isinstance(runner, MockSSHRunner) else RealK8sBackend()
        except Exception as exc:
            click.echo(f"WARN: could not resolve pod names: {exc}", err=True)
    total_saved = 0
    latest_results = []
    try:
        for round_idx in range(max(1, rounds)):
            latest_results = poll_hosts(hosts, runner)
            if k8s_backend is not None and any(
                p.pod_uid for r in latest_results for c in r.cards for p in c.processes
            ):
                try:
                    resolve_pod_names(latest_results, k8s_backend.pod_uid_index())
                except Exception as exc:  # keep collecting; UIDs are still stored
                    click.echo(f"WARN: could not resolve pod names: {exc}", err=True)
            total_saved += store.record_poll_results(latest_results)
            if round_idx < rounds - 1 and interval > 0:
                time.sleep(interval)
    finally:
        if isinstance(runner, ParamikoSSHRunner):
            runner.close()

    click.echo(render_poll_results(latest_results, fmt="table"))
    click.echo(f"Recorded {total_saved} GPU sample(s) to {effective_db}.")


@gpu.command("ledger")
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option("--hours", default=24.0, show_default=True, type=float)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "markdown", "json"]),
    default="table",
    show_default=True,
)
@click.option(
    "--by",
    "group_by",
    type=click.Choice(["user", "namespace", "pod"]),
    default="user",
    show_default=True,
    help="Bill Linux users, or K8s namespaces/pods (non-K8s processes show as host:<user>).",
)
def gpu_ledger(db_path: str, hours: float, fmt: str, group_by: str) -> None:
    """Show GPU-hour accounting per user, namespace or pod from SQLite telemetry."""
    store = MetricsStore(db_path)
    rows = store.summarize_user_gpu_hours(hours=hours, group_by=group_by)
    click.echo(render_user_ledger(rows, fmt=fmt, owner_label=group_by.capitalize()))


@gpu.command("idle")
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option("--max-util", default=5.0, show_default=True, type=float)
@click.option("--min-samples", default=3, show_default=True, type=int)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json"]),
    default="table",
    show_default=True,
)
def gpu_idle(db_path: str, max_util: float, min_samples: int, fmt: str) -> None:
    """Detect consecutively idle or zombie-allocated GPUs."""
    store = MetricsStore(db_path)
    policy = IdlePolicy(max_util_pct=max_util, min_consecutive_samples=min_samples)
    alerts = store.detect_idle_gpus(policy)
    click.echo(render_idle_alerts(alerts, fmt=fmt))


@gpu.command("prune")
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option("--keep-days", default=30.0, show_default=True, type=click.FloatRange(min=0))
def gpu_prune(db_path: str, keep_days: float) -> None:
    """Delete samples older than --keep-days (export the ledger first if you need it)."""
    deleted = MetricsStore(db_path).prune(keep_days)
    click.echo(f"Deleted {deleted} GPU sample(s) older than {keep_days:g} day(s) from {db_path}.")


@gpu.command("health")
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option(
    "--config", "config_path", type=click.Path(exists=True), default=None,
    help="Host inventory; hosts listed here but never sampled count as stale.",
)
@click.option(
    "--max-age-sec", default=None, type=click.IntRange(min=1),
    help="Stale threshold (default: idle_policy.stale_after_sec, 900).",
)
def gpu_health(db_path: str, config_path: str | None, max_age_sec: int | None) -> None:
    """Collector heartbeat: exit 2 if any host has no sample newer than --max-age-sec."""
    app_cfg = load_hosts_config(config_path) if config_path else AppConfig()
    max_age = max_age_sec or app_cfg.idle_policy.stale_after_sec
    latest = MetricsStore(db_path).latest_poll_by_host()
    expected = [h.name for h in app_cfg.hosts] or sorted(latest)
    now = datetime.now(timezone.utc)
    stale = 0
    for name in expected:
        last = latest.get(name)
        age = (now - last).total_seconds() if last else None
        ok = age is not None and age <= max_age
        stale += not ok
        seen = f"last sample {age:.0f}s ago" if age is not None else "never sampled"
        click.echo(f"{'OK   ' if ok else 'STALE'} {name}: {seen}")
    if not expected:
        click.echo(f"No samples in {db_path}.")
        sys.exit(2)
    if stale:
        click.echo(f"{stale} host(s) stale (threshold {max_age}s).")
        sys.exit(2)


@main.group()
def k8s() -> None:
    """Kubernetes cluster diagnostics."""


@k8s.command("check")
@click.option("--namespace", default=None, help="Filter abnormal pods by namespace.")
@click.option("--mock", is_flag=True, help="Use offline MockK8sBackend.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["table", "json"]),
    default="table",
    show_default=True,
)
def k8s_check(namespace: str | None, mock: bool, fmt: str) -> None:
    """Inspect node health/GPU capacity and abnormal pods."""
    backend = MockK8sBackend() if mock else RealK8sBackend()
    nodes = backend.get_node_status()
    pods = backend.list_abnormal_pods(namespace=namespace)

    if fmt == "json":
        click.echo(
            json.dumps(
                {"nodes": nodes, "abnormal_pods": pods},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    console = _console()
    node_table = Table(title="Kubernetes Nodes")
    for col in ("Node", "Ready", "Conditions", "Allocatable GPUs", "Memory"):
        node_table.add_column(col)
    for node in nodes:
        cond_text = ", ".join(
            f"{k}={v}" for k, v in node.get("conditions", {}).items() if v == "True" and k != "Ready"
        ) or "Healthy"
        node_table.add_row(
            str(node.get("name")),
            str(node.get("ready")),
            cond_text,
            str(node.get("allocatable_gpus", 0)),
            str(node.get("memory_allocatable", "")),
        )
    console.print(node_table)

    pod_table = Table(title="Abnormal Pods")
    for col in ("Namespace", "Pod", "Node", "Phase", "Reason", "Restarts"):
        pod_table.add_column(col)
    for pod in pods:
        pod_table.add_row(
            str(pod.get("namespace")),
            str(pod.get("name")),
            str(pod.get("node") or "-"),
            str(pod.get("phase")),
            str(pod.get("reason")),
            str(pod.get("restarts", 0)),
        )
    console.print(pod_table)


@main.group()
def guard() -> None:
    """Safety guard demonstrations and policy inspection."""


@guard.command("demo")
@click.option("--mock", is_flag=True, help="Use offline MockK8sBackend (default behavior).")
@click.option("--read-only", is_flag=True, help="Enable read_only_mode policy.")
def guard_demo(mock: bool, read_only: bool) -> None:
    """Demonstrate the 3-gate guard pipeline offline without an LLM API key."""
    _ = mock  # Demo is strictly offline using MockK8sBackend
    store = MetricsStore(":memory:")
    _seed_mock_telemetry(store, samples=3)
    k8s_backend = MockK8sBackend()
    registry = build_tool_registry(k8s_backend, store, IdlePolicy())

    audit_path = Path("data") / "guard_demo_audit.jsonl"
    policy = GuardPolicy(read_only_mode=read_only, audit_log_path=str(audit_path))

    reject_guard = GuardEngine(policy=policy, registry=registry, confirm_fn=lambda *_: False)
    approve_guard = GuardEngine(policy=policy, registry=registry, confirm_fn=lambda *_: True)

    decisions = [
        reject_guard.execute("list_abnormal_pods", {}),
        reject_guard.execute(
            "restart_deployment", {"name": "coredns", "namespace": "kube-system"}
        ),
        reject_guard.execute(
            "scale_deployment",
            {"name": "trainer-api", "namespace": "default", "replicas": 25},
        ),
        reject_guard.execute(
            "scale_deployment",
            {"name": "trainer-api", "namespace": "default", "replicas": 3},
        ),
        approve_guard.execute(
            "scale_deployment",
            {"name": "trainer-api", "namespace": "default", "replicas": 3},
        ),
    ]

    console = _console()
    table = Table(title="GuardEngine 3-Gate Offline Demo")
    for col in ("Tool", "Level", "Status", "Preview / Reason"):
        table.add_column(col)
    for d in decisions:
        detail = d.preview or d.reason
        table.add_row(d.tool_name, d.access_level.value, d.status, detail)
    console.print(table)
    console.print(f"Audit log written to: {audit_path}")


@main.command("chat")
@click.option("--mock", is_flag=True, help="Use MockK8sBackend and mock GPU telemetry.")
@click.option("--read-only", is_flag=True, help="Block all mutating tool calls.")
@click.option("--db", "db_path", default="data/gpu_metrics.db", show_default=True)
@click.option(
    "--scripted-demo",
    is_flag=True,
    help="Run an offline multi-round tool + guarded-write walkthrough without an API key.",
)
def chat_cmd(
    mock: bool,
    read_only: bool,
    db_path: str,
    scripted_demo: bool,
) -> None:
    """Start the interactive GPU & Kubernetes AI Copilot (or scripted offline demo)."""
    console = _console()
    use_mock = mock or scripted_demo
    store = MetricsStore(":memory:" if scripted_demo and db_path == "data/gpu_metrics.db" else db_path)
    if use_mock and not store.summarize_user_gpu_hours(hours=24.0):
        _seed_mock_telemetry(store, samples=3)

    k8s_backend = MockK8sBackend() if use_mock else RealK8sBackend()
    registry = build_tool_registry(k8s_backend, store, IdlePolicy())
    audit_path = "data/scripted_demo_audit.jsonl" if scripted_demo else "data/audit.jsonl"
    guard_policy = GuardPolicy(read_only_mode=read_only, audit_log_path=audit_path)

    if scripted_demo:
        guard_engine = GuardEngine(
            policy=guard_policy,
            registry=registry,
            confirm_fn=lambda preview, *_: False,
        )
        copilot = OpsCopilot(
            llm_client=_ScriptedDemoLLMClient(),
            guard=guard_engine,
            max_tool_rounds=6,
        )
        res = copilot.ask("Check idle GPUs, abnormal pods, and scale trainer-api if needed.")
        _print_copilot_result(console, res)
        return

    llm_cfg = LLMConfig.from_env()
    if not llm_cfg.api_key:
        console.print(
            Panel(
                "OPENAI_API_KEY is not set.\n"
                "Set OPENAI_API_KEY in your environment or `.env` file (see `.env.example`),\n"
                "or run offline verification with:\n"
                "  gpu-ops chat --mock --scripted-demo\n"
                "  gpu-ops guard demo --mock",
                title="LLM Configuration Required",
            )
        )
        raise SystemExit(1)

    def _confirm(preview: str, tool_name: str, _args: dict[str, Any]) -> bool:
        console.print(Panel(preview, title=f"Confirm Mutating Tool: {tool_name}"))
        return click.confirm("Approve execution?", default=False)

    guard_engine = GuardEngine(
        policy=guard_policy,
        registry=registry,
        confirm_fn=_confirm,
    )
    copilot = OpsCopilot(
        llm_client=OpenAICompatibleClient(llm_cfg),
        guard=guard_engine,
        max_tool_rounds=llm_cfg.max_tool_rounds,
    )

    console.print("gpu-ops Copilot ready. Type 'exit' or 'quit' to leave.")
    while True:
        try:
            prompt = click.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        if not prompt.strip():
            continue
        res = copilot.ask(prompt)
        _print_copilot_result(console, res)


def _print_copilot_result(console: Console, res: Any) -> None:
    if res.traces:
        trace_table = Table(title="Tool Execution Trace")
        for col in ("Tool", "Access", "Status", "Preview"):
            trace_table.add_column(col)
        for step in res.traces:
            trace_table.add_row(
                step.tool_name,
                step.access_level,
                step.status,
                step.preview or "-",
            )
        console.print(trace_table)
    console.print(Panel(res.reply, title="Copilot Reply"))


if __name__ == "__main__":
    main()
