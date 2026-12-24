"""Explicitly gated orchestration for registered, bounded capabilities."""
from __future__ import annotations
import json
import threading
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4
from .models import ActionAuditEvent, ActionDefinition, ExecutionRecord, ExecutionStatus, validate_json_value

MAX_REGISTERED_ACTIONS = 100
MAX_EXECUTIONS = 1_000
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_RESULT_BYTES = 256 * 1024

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _serialized_size(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be JSON-compatible.") from exc

class ActionOrchestrator:
    """Coordinates registered handlers; no dynamic imports, shell calls, or retries."""
    def __init__(self, *, max_executions: int = MAX_EXECUTIONS) -> None:
        if isinstance(max_executions, bool) or not isinstance(max_executions, int) or not 1 <= max_executions <= MAX_EXECUTIONS:
            raise ValueError(f"max_executions must be between 1 and {MAX_EXECUTIONS}.")
        self.max_executions = max_executions
        self._registry: dict[str, ActionDefinition] = {}
        self._records: dict[str, ExecutionRecord] = {}
        self._audit: list[ActionAuditEvent] = []
        self._lock = threading.RLock()

    @property
    def registered_actions(self) -> tuple[str, ...]:
        with self._lock: return tuple(self._registry)

    @property
    def audit_log(self) -> tuple[ActionAuditEvent, ...]:
        with self._lock: return tuple(self._audit)

    def register(self, definition: ActionDefinition) -> None:
        if not isinstance(definition, ActionDefinition):
            raise TypeError("definition must be an ActionDefinition.")
        with self._lock:
            if definition.name in self._registry:
                raise ValueError(f"action already registered: {definition.name}")
            if len(self._registry) >= MAX_REGISTERED_ACTIONS:
                raise ValueError("maximum registered action capacity reached.")
            self._registry[definition.name] = definition

    def request(self, action_name: str, arguments: dict[str, Any], *, actor: str,
                permissions: Iterable[str] = ()) -> ExecutionRecord:
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("actor must be a non-empty string.")
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a dictionary.")
        validate_json_value(arguments)
        if _serialized_size(arguments) > MAX_ARGUMENT_BYTES:
            raise ValueError("action arguments exceed the supported size.")
        granted = frozenset(permissions)
        if not all(isinstance(x, str) and x.strip() for x in granted):
            raise ValueError("permissions must contain non-empty strings.")
        with self._lock:
            definition = self._registry.get(action_name)
            if definition is None: raise KeyError(f"unregistered action: {action_name!r}")
            missing = definition.required_permissions - granted
            if missing: raise PermissionError(f"missing required permissions: {sorted(missing)}")
            supplied, required = set(arguments), set(definition.required_arguments)
            allowed = required | set(definition.optional_arguments)
            if required - supplied or supplied - allowed:
                raise ValueError(f"invalid arguments; missing={sorted(required - supplied)}, unexpected={sorted(supplied - allowed)}")
            if len(self._records) >= self.max_executions:
                raise ValueError("maximum execution capacity reached.")
            timestamp, execution_id = _now(), str(uuid4())
            status = ExecutionStatus.WAITING_APPROVAL if definition.requires_approval else ExecutionStatus.PENDING
            record = ExecutionRecord(execution_id, action_name, actor, status, timestamp, timestamp, deepcopy(arguments))
            self._records[execution_id] = record
            self._record_event(record, "requested", actor)
            if status == ExecutionStatus.WAITING_APPROVAL:
                self._record_event(record, "approval_required", actor)
            return record

    def approve(self, execution_id: str, *, approver: str) -> ExecutionRecord:
        if not isinstance(approver, str) or not approver.strip():
            raise ValueError("approver must be a non-empty string.")
        with self._lock:
            record = self._get(execution_id)
            if record.status != ExecutionStatus.WAITING_APPROVAL:
                raise ValueError("only executions waiting for approval can be approved.")
            updated = self._replace(record, status=ExecutionStatus.APPROVED, approved_by=approver)
            self._record_event(updated, "approved", approver)
            return updated

    def cancel(self, execution_id: str, *, actor: str) -> ExecutionRecord:
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("actor must be a non-empty string.")
        with self._lock:
            record = self._get(execution_id)
            if record.status not in (ExecutionStatus.PENDING, ExecutionStatus.WAITING_APPROVAL, ExecutionStatus.APPROVED):
                raise ValueError("only unstarted executions can be cancelled.")
            updated = self._replace(record, status=ExecutionStatus.CANCELLED)
            self._record_event(updated, "cancelled", actor)
            return updated

    def execute(self, execution_id: str) -> ExecutionRecord:
        with self._lock:
            record = self._get(execution_id)
            definition = self._registry[record.action_name]
            if definition.requires_approval and record.status == ExecutionStatus.WAITING_APPROVAL:
                raise PermissionError("explicit approval is required before execution.")
            if record.status not in (ExecutionStatus.PENDING, ExecutionStatus.APPROVED):
                raise ValueError("execution is not approved or ready to run.")
            if definition.requires_approval and record.status != ExecutionStatus.APPROVED:
                raise PermissionError("explicit approval is required before execution.")
            running = self._replace(record, status=ExecutionStatus.RUNNING)
            self._record_event(running, "started", record.requester)
            arguments = deepcopy(record.arguments)
        try:
            result = definition.handler(arguments)
            validate_json_value(result)
            if _serialized_size(result) > MAX_RESULT_BYTES:
                raise ValueError("action result exceeds the supported size.")
        except Exception as exc:
            with self._lock:
                current = self._get(execution_id)
                failed = self._replace(current, status=ExecutionStatus.FAILED, error_code=type(exc).__name__)
                self._record_event(failed, "failed", record.requester, type(exc).__name__)
                return failed
        with self._lock:
            current = self._get(execution_id)
            succeeded = self._replace(current, status=ExecutionStatus.SUCCEEDED, result=deepcopy(result))
            self._record_event(succeeded, "succeeded", record.requester)
            return succeeded

    def get(self, execution_id: str) -> ExecutionRecord:
        with self._lock: return self._get(execution_id)

    def _get(self, execution_id: str) -> ExecutionRecord:
        try: return self._records[execution_id]
        except KeyError: raise KeyError(f"unknown execution: {execution_id!r}") from None

    def _replace(self, record: ExecutionRecord, **changes: Any) -> ExecutionRecord:
        updated = replace(record, updated_at=_now(), **changes)
        self._records[record.id] = updated
        return updated

    def _record_event(self, record: ExecutionRecord, event: str, actor: str, detail: str = "") -> None:
        self._audit.append(ActionAuditEvent(record.id, record.action_name, event, actor, _now(), detail))
