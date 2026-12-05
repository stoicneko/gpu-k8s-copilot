"""Three-gate execution guard and JSONL audit logger for Copilot tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

from gpu_k8s_copilot.config import GuardPolicy


class ToolAccessLevel(str, Enum):
    """Classification of tool side effects."""

    READ_ONLY = "READ_ONLY"
    MUTATING = "MUTATING"


@dataclass(slots=True)
class ToolSpec:
    """Registered tool definition with schema, handler, and optional dry-run."""

    name: str
    description: str
    access_level: ToolAccessLevel
    args_schema: type[BaseModel]
    handler: Callable[..., Any]
    dry_run_handler: Callable[..., dict[str, Any]] | None = None


class GuardDecision(BaseModel):
    """Structured outcome produced by GuardEngine for every tool call."""

    status: Literal[
        "executed",
        "blocked_readonly",
        "blocked_policy",
        "validation_failed",
        "dry_run_failed",
        "rejected_by_user",
        "execution_failed",
    ]
    tool_name: str
    access_level: ToolAccessLevel
    preview: str | None = None
    result: Any = None
    reason: str = ""


class GuardEngine:
    """Enforces schema validation, policy gates, dry-run checks, and confirmation."""

    def __init__(
        self,
        policy: GuardPolicy,
        registry: dict[str, ToolSpec],
        confirm_fn: Callable[[str, str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.policy = policy
        self.registry = registry
        self.confirm_fn = confirm_fn

    def execute(
        self, tool_name: str, raw_args: dict[str, Any] | None = None
    ) -> GuardDecision:
        """Validate and execute a registered tool through the safety gates."""
        args = raw_args if raw_args is not None else {}
        spec = self.registry.get(tool_name)
        if spec is None:
            return self._decide(
                "validation_failed", tool_name, ToolAccessLevel.READ_ONLY, args,
                f"Unknown tool: {tool_name}",
            )
        level = spec.access_level

        try:
            args = spec.args_schema.model_validate(args).model_dump()
        except ValidationError as exc:
            return self._decide("validation_failed", tool_name, level, args, str(exc))

        if level == ToolAccessLevel.READ_ONLY:
            try:
                result = spec.handler(**args)
            except Exception as exc:
                return self._decide(
                    "execution_failed", tool_name, level, args, f"Tool error: {exc}"
                )
            return self._decide(
                "executed", tool_name, level, args, "read-only tool executed",
                result=result,
            )

        # Gate 1: Policy checks (read-only mode, protected namespaces, replica ceiling)
        policy_block = self._check_mutating_policy(args)
        if policy_block is not None:
            status, reason = policy_block
            return self._decide(status, tool_name, level, args, reason)

        # Gate 2: Mandatory dry-run preview before touching cluster state
        if spec.dry_run_handler is None:
            return self._decide(
                "dry_run_failed", tool_name, level, args,
                "Mutating tool has no dry_run_handler configured.",
            )
        try:
            dry_res = spec.dry_run_handler(**args)
        except Exception as exc:
            return self._decide(
                "dry_run_failed", tool_name, level, args, f"Dry-run error: {exc}"
            )
        preview = str(
            dry_res.get("preview") or dry_res.get("message") or f"{tool_name}({args})"
        )
        if not dry_res.get("dry_run_passed", True):
            return self._decide(
                "dry_run_failed", tool_name, level, args,
                str(dry_res.get("message") or "Dry-run rejected mutation."),
                preview=preview, result=dry_res,
            )

        # Gate 3: Fail-closed human confirmation
        approved = self.confirm_fn is not None and bool(
            self.confirm_fn(preview, tool_name, args)
        )
        if not approved:
            return self._decide(
                "rejected_by_user", tool_name, level, args,
                "Human confirmation declined or unavailable (fail-closed).",
                preview=preview, result=dry_res,
            )

        try:
            result = spec.handler(**args)
        except Exception as exc:
            return self._decide(
                "execution_failed", tool_name, level, args, f"Tool error: {exc}",
                preview=preview,
            )
        if isinstance(result, dict) and result.get("dry_run_passed") is False:
            return self._decide(
                "execution_failed", tool_name, level, args,
                str(result.get("message") or "Mutation rejected by cluster."),
                preview=preview, result=result,
            )
        return self._decide(
            "executed", tool_name, level, args, "mutating tool confirmed and executed",
            preview=preview, result=result,
        )

    def _decide(
        self,
        status: str,
        tool_name: str,
        access_level: ToolAccessLevel,
        args: dict[str, Any],
        reason: str,
        preview: str | None = None,
        result: Any = None,
    ) -> GuardDecision:
        """Build a decision and append it to the audit log."""
        decision = GuardDecision(
            status=status,
            tool_name=tool_name,
            access_level=access_level,
            preview=preview,
            result=result,
            reason=reason,
        )
        self._write_audit(decision, args)
        return decision

    def _check_mutating_policy(
        self, args: dict[str, Any]
    ) -> tuple[Literal["blocked_readonly", "blocked_policy"], str] | None:
        if self.policy.read_only_mode:
            return (
                "blocked_readonly",
                "Blocked by read_only_mode=true; mutating tools are disabled.",
            )
        namespace = args.get("namespace")
        if namespace and namespace in self.policy.protected_namespaces:
            return (
                "blocked_policy",
                f"Namespace '{namespace}' is protected by GuardPolicy.",
            )
        replicas = args.get("replicas")
        if replicas is not None and replicas > self.policy.max_replicas:
            return (
                "blocked_policy",
                f"Requested replicas ({replicas}) exceeds max_replicas ({self.policy.max_replicas}).",
            )
        return None

    def _write_audit(self, decision: GuardDecision, args: dict[str, Any]) -> None:
        audit_path = Path(self.policy.audit_log_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool_name": decision.tool_name,
            "access_level": decision.access_level.value,
            "args": args,
            "status": decision.status,
            "reason": decision.reason,
            "preview": decision.preview,
        }
        with audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
