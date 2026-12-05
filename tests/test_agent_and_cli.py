"""Behavior tests for OpsCopilot multi-round loop and Click CLI commands."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from gpu_k8s_copilot.agent.copilot import LLMResponse, OpsCopilot, ToolCallRequest
from gpu_k8s_copilot.cli import main
from gpu_k8s_copilot.config import GuardPolicy, IdlePolicy
from gpu_k8s_copilot.gpu_monitor.collector import poll_hosts
from gpu_k8s_copilot.gpu_monitor.ssh_runner import MockSSHRunner, default_mock_hosts
from gpu_k8s_copilot.gpu_monitor.storage import MetricsStore
from gpu_k8s_copilot.guard.policy import GuardEngine
from gpu_k8s_copilot.guard.registry import build_tool_registry
from gpu_k8s_copilot.k8s_tools.backend import MockK8sBackend


class _FakeLLMClient:
    def __init__(self) -> None:
        self.turn = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.seen_messages.append(list(messages))
        assert len(tools) == 9
        self.turn += 1
        if self.turn == 1:
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="t1", name="list_idle_gpus", arguments={}),
                    ToolCallRequest(id="t2", name="list_abnormal_pods", arguments={}),
                ],
            )
        if self.turn == 2:
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="t3",
                        name="scale_deployment",
                        arguments={
                            "name": "trainer-api",
                            "namespace": "default",
                            "replicas": 3,
                        },
                    )
                ],
            )
        return LLMResponse(
            content="Found bob holding gpu-node-02 GPU 0; scaling was awaiting confirmation.",
            tool_calls=[],
        )


def test_ops_copilot_multi_round_function_calling(tmp_path: Path) -> None:
    store = MetricsStore(":memory:")
    runner = MockSSHRunner()
    hosts = default_mock_hosts()
    base = datetime.now(timezone.utc) - timedelta(minutes=15)
    for idx in range(3):
        res = poll_hosts(hosts, runner)
        stamped = [r.model_copy(update={"polled_at": base + timedelta(minutes=5 * idx)}) for r in res]
        store.record_poll_results(stamped)

    k8s = MockK8sBackend()
    registry = build_tool_registry(k8s, store, IdlePolicy())
    guard = GuardEngine(
        policy=GuardPolicy(audit_log_path=str(tmp_path / "copilot_audit.jsonl")),
        registry=registry,
        confirm_fn=lambda *_: False,
    )
    llm = _FakeLLMClient()
    copilot = OpsCopilot(llm_client=llm, guard=guard, max_tool_rounds=6)

    result = copilot.ask("Check idle GPUs and abnormal pods, then scale trainer-api to 3.")
    assert result.rounds_used == 3
    assert "bob" in result.reply
    assert [t.tool_name for t in result.traces] == [
        "list_idle_gpus",
        "list_abnormal_pods",
        "scale_deployment",
    ]
    assert [t.status for t in result.traces] == [
        "executed",
        "executed",
        "rejected_by_user",
    ]
    assert k8s.deployments[("default", "trainer-api")]["replicas"] == 2

    final_messages = llm.seen_messages[-1]
    assert "untrusted" in final_messages[0]["content"]
    tool_msgs = [m for m in final_messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert all(json.loads(m["content"])["notice"].startswith("Untrusted") for m in tool_msgs)


def test_redact_secrets_masks_credentials_in_tool_output() -> None:
    from gpu_k8s_copilot.agent.copilot import redact_secrets

    log = (
        "connecting DB_PASSWORD=hunter2 user=alice\n"
        'config {"api_key": "abc123", "replicas": 3}\n'
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
        "postgres://app:s3cr3t@db.internal:5432/prod\n"
        "aws AKIAABCDEFGHIJKLMNOP and sk-proj-abcdefghijklmnopqrstuvwx\n"
        "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----\n"
    )
    out = redact_secrets({"result": {"logs": [log]}, "status": "executed"})
    text = out["result"]["logs"][0]
    for secret in ("hunter2", "abc123", "eyJhbGci", "s3cr3t", "AKIAABCDEFGHIJKLMNOP", "sk-proj", "AAAA"):
        assert secret not in text, secret
    assert "user=alice" in text and '"replicas": 3' in text and "db.internal:5432" in text
    assert out["status"] == "executed"


def test_cli_smoke_commands() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        res_poll = runner.invoke(
            main, ["gpu", "poll", "--mock", "--rounds", "3", "--db", "test.db"]
        )
        assert res_poll.exit_code == 0, res_poll.output
        assert "Recorded 12 GPU sample(s)" in res_poll.output

        res_ledger = runner.invoke(
            main, ["gpu", "ledger", "--db", "test.db", "--format", "json"]
        )
        assert res_ledger.exit_code == 0, res_ledger.output
        ledger_data = json.loads(res_ledger.output)
        users = {row["username"] for row in ledger_data}
        assert users == {"alice", "bob"}

        res_idle = runner.invoke(
            main, ["gpu", "idle", "--db", "test.db", "--format", "json"]
        )
        assert res_idle.exit_code == 0, res_idle.output
        idle_data = json.loads(res_idle.output)
        categories = {row["category"] for row in idle_data}
        assert categories == {"zombie_allocation", "unallocated_idle"}

        res_k8s = runner.invoke(
            main, ["k8s", "check", "--mock", "--format", "json"]
        )
        assert res_k8s.exit_code == 0, res_k8s.output
        k8s_data = json.loads(res_k8s.output)
        assert len(k8s_data["nodes"]) == 2
        assert len(k8s_data["abnormal_pods"]) == 3

        res_guard = runner.invoke(main, ["guard", "demo", "--mock"])
        assert res_guard.exit_code == 0, res_guard.output
        assert "blocked_policy" in res_guard.output
        assert "rejected_by_user" in res_guard.output
        assert "executed" in res_guard.output

        res_chat = runner.invoke(main, ["chat", "--mock", "--scripted-demo"])
        assert res_chat.exit_code == 0, res_chat.output
        assert "list_idle_gpus" in res_chat.output
        assert "scale_deployment" in res_chat.output
