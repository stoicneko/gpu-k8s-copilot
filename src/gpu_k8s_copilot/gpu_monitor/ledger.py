"""Formatters for GPU poll snapshots, user ledgers, and idle GPU alerts."""

from __future__ import annotations

import io
import json

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from gpu_k8s_copilot.gpu_monitor.models import (
    HostPollResult,
    IdleGPUAlert,
    UserUsageRow,
)


def _render_rich_table(table: Table) -> str:
    buffer = io.StringIO()
    console = Console(file=buffer, record=True, width=120, force_terminal=False)
    console.print(table)
    return buffer.getvalue().rstrip()


def _render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, sep_line, *body])


def _render(
    fmt: str,
    title: str,
    models: list[BaseModel],
    headers: list[str],
    rows: list[list[str]],
) -> str:
    """Render the same data as JSON (from the models), Markdown, or a Rich table."""
    if fmt == "json":
        payload = [m.model_dump(mode="json") for m in models]
        return json.dumps(payload, ensure_ascii=False, indent=2)
    if fmt == "markdown":
        return _render_markdown_table(headers, rows)
    if fmt == "table":
        table = Table(title=title)
        for col in headers:
            table.add_column(col)
        for row in rows:
            table.add_row(*row)
        return _render_rich_table(table)
    raise ValueError(f"Unsupported format: {fmt}")


def render_poll_results(results: list[HostPollResult], fmt: str = "table") -> str:
    """Render host GPU poll results as Rich table, Markdown, or JSON."""
    headers = ["Host", "GPU", "Model", "Util%", "Memory (MiB)", "Temp(C)", "Owners / Error"]
    rows: list[list[str]] = []
    for res in results:
        if res.error:
            rows.append([res.host_name, "-", "-", "-", "-", "-", f"ERROR: {res.error}"])
            continue
        for card in res.cards:
            owners = ", ".join(
                f"{p.username}({p.pid})"
                + (f" {p.pod_namespace}/{p.pod_name}" if p.pod_name else "")
                for p in card.processes
            ) or "-"
            temp_str = f"{card.temp_c:.0f}" if card.temp_c is not None else "N/A"
            rows.append(
                [
                    res.host_name,
                    str(card.index),
                    card.name,
                    f"{card.util_pct:.1f}%",
                    f"{card.mem_used_mb:.0f}/{card.mem_total_mb:.0f}",
                    temp_str,
                    owners,
                ]
            )

    return _render(fmt, "GPU Cluster Snapshot", results, headers, rows)


def render_user_ledger(
    rows: list[UserUsageRow], fmt: str = "table", owner_label: str = "User"
) -> str:
    """Render the GPU-hour ledger; owner_label names the group column."""
    headers = [owner_label, "GPU-Hours", "Active Samples", "Avg Util%", "Peak Mem (MiB)"]
    table_rows = [
        [
            row.username,
            f"{row.gpu_hours:.4f}",
            str(row.active_samples),
            f"{row.avg_util_pct:.1f}%",
            f"{row.peak_mem_mb:.0f}",
        ]
        for row in rows
    ]

    return _render(fmt, f"{owner_label} GPU-Hour Ledger", rows, headers, table_rows)


def render_idle_alerts(alerts: list[IdleGPUAlert], fmt: str = "table") -> str:
    """Render detected idle and zombie-allocated GPUs."""
    headers = [
        "Host",
        "GPU",
        "Model",
        "Category",
        "Idle Samples",
        "Avg Util%",
        "Mem (MiB)",
        "Owners",
    ]
    table_rows = [
        [
            a.host_name,
            str(a.gpu_index),
            a.gpu_name,
            a.category,
            str(a.consecutive_idle_samples),
            f"{a.avg_util_pct:.1f}%",
            f"{a.mem_used_mb:.0f}",
            ", ".join(a.owners) if a.owners else "-",
        ]
        for a in alerts
    ]

    return _render(fmt, "Idle / Zombie GPU Alerts", alerts, headers, table_rows)
