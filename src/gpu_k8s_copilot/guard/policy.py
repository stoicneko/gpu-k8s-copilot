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
        args_input = raw_args if raw_args is not None else {}
        spec = self.registry.get(tool_name)
        if spec is None:
            decision = GuardDecision(
                status="validation_failed",
                tool_name=tool_name,
                access_level=ToolAccessLevel.READ_ONLY,
                reason=f"Unknown tool: {tool_name}",
            )
            self._write_audit(decision, args_input)
            return decision

        try:
            validated = spec.args_schema.model_validate(args_input)
        except ValidationError as exc:
            decision = GuardDecision(
                status="validation_failed",
                tool_name=tool_name,
                access_level=spec.access_level,
                reason=str(exc),
            )
            self._write_audit(decision, args_input)
            return decision

        validated_dict = validated.model_dump()

        if spec.access_level == ToolAccessLevel.READ_ONLY:
            try:
                result = spec.handler(**validated_dict)
            except Exception as exc:
                decision = GuardDecision(
                    status="execution_failed",
                    tool_name=tool_name,
                    access_level=spec.access_level,
                    reason=f"Tool error: {exc}",
                )
                self._write_audit(decision, validated_dict)
                return decision
            decision = GuardDecision(
                status="executed",
                tool_name=tool_name,
                access_level=spec.access_level,
                result=result,
                reason="read-only tool executed",
            )
            self._write_audit(decision, validated_dict)
            return decision

        # Gate 1: Policy checks (read-only mode, protected namespaces, replica ceiling)
        policy_block = self._check_mutating_policy(validated_dict)
        if policy_block is not None:
            status, reason = policy_block
            decision = GuardDecision(
                status=status,
                tool_name=tool_name,
                access_level=spec.access_level,
                reason=reason,
            )
            self._write_audit(decision, validated_dict)
            return decision

        # Gate 2: Mandatory dry-run preview before touching cluster state
        if spec.dry_run_handler is None:
            decision = GuardDecision(
                status="dry_run_failed",
                tool_name=tool_name,
                access_level=spec.access_level,
                reason="Mutating tool has no dry_run_handler configured.",
            )
            self._write_audit(decision, validated_dict)
            return decision

        try:
            dry_res = spec.dry_run_handler(**validated_dict)
        except Exception as exc:
            decision = GuardDecision(
                status="dry_run_failed",
                tool_name=tool_name,
                access_level=spec.access_level,
                reason=f"Dry-run error: {exc}",
            )
            self._write_audit(decision, validated_dict)
            return decision

        preview = str(
            dry_res.get("preview")
            or dry_res.get("message")
            or f"{tool_name}({validated_dict})"
        )
        if not dry_res.get("dry_run_passed", True):
            decision = GuardDecision(
                status="dry_run_failed",
                tool_name=tool_name,
                access_level=spec.access_level,
                preview=preview,
                result=dry_res,
                reason=str(dry_res.get("message") or "Dry-run rejected mutation."),
            )
            self._write_audit(decision, validated_dict)
            return decision

        # Gate 3: Fail-closed human confirmation
        approved = (
            bool(self.confirm_fn(preview, tool_name, validated_dict))
            if self.confirm_fn is not None
            else False
        )
        if not approved:
            decision = GuardDecision(
                status="rejected_by_user",
                tool_name=tool_name,
                access_level=spec.access_level,
                preview=preview,
                result=dry_res,
                reason="Human confirmation declined or unavailable (fail-closed).",
            )
            self._write_audit(decision, validated_dict)
            return decision

        try:
            result = spec.handler(**validated_dict)
            error = (
                str(result.get("message") or "Mutation rejected by cluster.")
                if isinstance(result, dict) and result.get("dry_run_passed") is False
                else None
            )
        except Exception as exc:
            result, error = None, f"Tool error: {exc}"
        if error is not None:
            decision = GuardDecision(
                status="execution_failed",
                tool_name=tool_name,
                access_level=spec.access_level,
                preview=preview,
                result=result,
                reason=error,
            )
            self._write_audit(decision, validated_dict)
            return decision
        decision = GuardDecision(
            status="executed",
            tool_name=tool_name,
            access_level=spec.access_level,
            preview=preview,
            result=result,
            reason="mutating tool confirmed and executed",
        )
        self._write_audit(decision, validated_dict)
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
