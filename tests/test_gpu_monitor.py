"""Behavior tests for GPU parsing, concurrent polling, SQLite accounting, and idle detection."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from gpu_k8s_copilot.config import HostConfig, IdlePolicy
from gpu_k8s_copilot.gpu_monitor.collector import (
    parse_compute_apps_csv,
    parse_gpu_csv,
    parse_ps_output,
    poll_hosts,
)
from gpu_k8s_copilot.gpu_monitor.models import (
    GPUCardMetrics,
    GPUProcess,
    HostPollResult,
)
from gpu_k8s_copilot.gpu_monitor.ssh_runner import MockSSHRunner, default_mock_hosts
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore


def test_parse_gpu_csv_handles_na_and_malformed() -> None:
    raw = (
        "\n"
        "0, GPU-001, NVIDIA RTX 4090, 88, 12000, 24564, 71\n"
        "1, GPU-002, NVIDIA A100, [N/A], 0, 81920, [Not Supported]\n"
        "bad, line, only_three\n"
        "x, GPU-003, Bad Index, 10, 10, 10, 30\n"
    )
    cards = parse_gpu_csv(raw)
    assert len(cards) == 2
    assert cards[0].index == 0
    assert cards[0].util_pct == 88.0
    assert cards[0].temp_c == 71.0
    assert cards[1].index == 1
    assert cards[1].util_pct == 0.0
    assert cards[1].temp_c is None


def test_parse_compute_apps_and_ps_output() -> None:
    apps_raw = (
        "No running processes found\n"
        "GPU-001, 41201, 20480\n"
        "GPU-002, 51890, [N/A]\n"
        "malformed\n"
    )
    apps = parse_compute_apps_csv(apps_raw)
    assert apps == [("GPU-001", 41201, 20480.0), ("GPU-002", 51890, 0.0)]

    ps_raw = (
        "  41201 alice   5420 python\n"
        "  51890 bob    19400 python train.py\n"
        "badline\n"
    )
    parsed = parse_ps_output(ps_raw)
    assert parsed[41201] == ("alice", 5420, "python")
    assert parsed[51890] == ("bob", 19400, "python train.py")


def test_poll_hosts_isolates_failing_host() -> None:
    hosts = default_mock_hosts()
    runner = MockSSHRunner(failing_hosts={"gpu-node-02"})
    results = poll_hosts(hosts, runner)

    assert len(results) == 2
    node1, node2 = results
    assert node1.host_name == "gpu-node-01"
    assert node1.error is None
    assert len(node1.cards) == 2
    assert node1.cards[0].processes[0].username == "alice"

    assert node2.host_name == "gpu-node-02"
    assert node2.error is not None
    assert "timed out" in node2.error
    assert node2.cards == []


def test_metrics_store_gpu_hours_accounting(tmp_path) -> None:
    store = MetricsStore(tmp_path / "metrics.db")
    t0 = datetime.now(timezone.utc) - timedelta(minutes=30)
    # Deltas: sample1 -> 300s (default), sample2 (+5m) -> 300s, sample3 (+20m) -> capped at 600s
    timestamps = [t0, t0 + timedelta(minutes=5), t0 + timedelta(minutes=25)]

    for ts in timestamps:
        store.record_poll_results(
            [
                HostPollResult(
                    host_name="gpu-node-01",
                    polled_at=ts,
                    cards=[
                        GPUCardMetrics(
                            index=0,
                            uuid="GPU-1",
                            name="RTX 4090",
                            util_pct=80.0,
                            mem_used_mb=20000.0,
                            mem_total_mb=24564.0,
                            temp_c=70.0,
                            processes=[
                                GPUProcess(
                                    pid=1001,
                                    username="alice",
                                    mem_used_mb=20000.0,
                                    elapsed_sec=100,
                                    command="python",
                                )
                            ],
                        )
                    ],
                )
            ]
        )

    rows = store.summarize_user_gpu_hours(hours=24.0, default_interval_sec=300)
    assert len(rows) == 1
    alice = rows[0]
    assert alice.username == "alice"
    assert alice.active_samples == 3
    assert alice.gpu_hours == round((300 + 300 + 600) / 3600.0, 4)
    assert alice.avg_util_pct == 80.0
    assert alice.peak_mem_mb == 20000.0


def test_detect_idle_gpus_zombie_vs_unallocated(tmp_path) -> None:
    store = MetricsStore(tmp_path / "idle.db")
    runner = MockSSHRunner()
    hosts: list[HostConfig] = default_mock_hosts()
    base = datetime.now(timezone.utc) - timedelta(minutes=15)

    # Only 2 samples -> below min_consecutive_samples=3
    for i in range(2):
        res = poll_hosts(hosts, runner)
        stamped = [r.model_copy(update={"polled_at": base + timedelta(minutes=5 * i)}) for r in res]
        store.record_poll_results(stamped)
    assert store.detect_idle_gpus(IdlePolicy(max_util_pct=5.0, min_consecutive_samples=3)) == []

    # 3rd sample triggers detection
    res3 = poll_hosts(hosts, runner)
    stamped3 = [r.model_copy(update={"polled_at": base + timedelta(minutes=10)}) for r in res3]
    store.record_poll_results(stamped3)

    alerts = store.detect_idle_gpus(
        IdlePolicy(max_util_pct=5.0, min_consecutive_samples=3, zombie_mem_mb=512)
    )
    by_key = {(a.host_name, a.gpu_index): a for a in alerts}

    assert ("gpu-node-01", 0) not in by_key  # alice active at 92%
    assert by_key[("gpu-node-02", 0)].category == "zombie_allocation"
    assert by_key[("gpu-node-02", 0)].owners == ["bob"]
    assert by_key[("gpu-node-01", 1)].category == "unallocated_idle"
    assert by_key[("gpu-node-02", 1)].category == "unallocated_idle"


def _shared_card_result(ts: datetime, procs: list[tuple[str, float]], host: str = "gpu-node-01") -> HostPollResult:
    return HostPollResult(
        host_name=host,
        polled_at=ts,
        cards=[
            GPUCardMetrics(
                index=0,
                uuid="GPU-1",
                name="RTX 4090",
                util_pct=50.0,
                mem_used_mb=sum(mem for _, mem in procs),
                mem_total_mb=24564.0,
                processes=[
                    GPUProcess(pid=1000 + i, username=user, mem_used_mb=mem, elapsed_sec=60, command="python")
                    for i, (user, mem) in enumerate(procs)
                ],
            )
        ],
    )


def test_shared_card_hours_split_by_memory_share(tmp_path) -> None:
    store = MetricsStore(tmp_path / "shared.db")
    now = datetime.now(timezone.utc)
    store.record_poll_results([_shared_card_result(now, [("alice", 20000.0), ("bob", 5000.0)])])
    hours = {r.username: r.gpu_hours for r in store.summarize_user_gpu_hours(default_interval_sec=3600)}
    assert hours == {"alice": 0.8, "bob": 0.2}


def test_shared_card_falls_back_to_even_split_when_memory_unknown(tmp_path) -> None:
    store = MetricsStore(tmp_path / "shared-na.db")
    now = datetime.now(timezone.utc)
    store.record_poll_results([_shared_card_result(now, [("alice", 0.0), ("bob", 0.0)])])
    hours = {r.username: r.gpu_hours for r in store.summarize_user_gpu_hours(default_interval_sec=3600)}
    assert hours == {"alice": 0.5, "bob": 0.5}


def test_prune_deletes_old_samples_and_their_processes(tmp_path) -> None:
    store = MetricsStore(tmp_path / "prune.db")
    now = datetime.now(timezone.utc)
    store.record_poll_results(
        [_shared_card_result(now - timedelta(days=40), [("alice", 100.0)]),
         _shared_card_result(now, [("bob", 100.0)])]
    )
    assert store.prune(keep_days=30) == 1
    assert store.prune(keep_days=30) == 0
    with store._get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM gpu_process_samples").fetchone()[0] == 1
    assert [r.username for r in store.summarize_user_gpu_hours(hours=24 * 365)] == ["bob"]


def test_gpu_health_reports_stale_and_missing_hosts(tmp_path) -> None:
    from click.testing import CliRunner

    from gpu_k8s_copilot.cli import main

    db = tmp_path / "health.db"
    now = datetime.now(timezone.utc)
    MetricsStore(db).record_poll_results(
        [_shared_card_result(now, [("a", 1.0)], host="fresh"),
         _shared_card_result(now - timedelta(hours=1), [("a", 1.0)], host="old")]
    )
    cfg = tmp_path / "hosts.yaml"
    cfg.write_text(
        "hosts:\n  - {name: fresh, host: 10.0.0.1}\n  - {name: old, host: 10.0.0.2}\n"
        "  - {name: never, host: 10.0.0.3}\n",
        encoding="utf-8",
    )
    res = CliRunner().invoke(main, ["gpu", "health", "--db", str(db), "--config", str(cfg)])
    assert res.exit_code == 2
    assert "OK    fresh" in res.output and "STALE old" in res.output
    assert "STALE never: never sampled" in res.output

    res = CliRunner().invoke(main, ["gpu", "health", "--db", str(db), "--max-age-sec", "7200"])
    assert res.exit_code == 0, res.output
