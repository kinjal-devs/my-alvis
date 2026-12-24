"""Typed, bounded action contracts and execution records."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable
from uuid import uuid4

def validate_json_value(value: Any, depth: int = 0) -> None:
    if depth > 10:
        raise ValueError("value nesting exceeds the supported depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("numbers must be finite.")
        return
    if isinstance(value, list):
        for item in value: validate_json_value(item, depth + 1)
        return
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("object keys must be strings.")
        for item in value.values(): validate_json_value(item, depth + 1)
        return
    raise TypeError("values must be JSON-compatible.")

class ExecutionStatus(str, Enum):
    PENDING = "pending"
    WAITING_APPROVAL = "waiting_approval"
    APPROVED = "approved"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass(frozen=True)
class ActionDefinition:
    """An explicitly registered capability; handler is never loaded by name."""
    name: str
    handler: Callable[[dict[str, Any]], Any] = field(repr=False, compare=False)
    required_arguments: tuple[str, ...] = ()
    optional_arguments: tuple[str, ...] = ()
    required_permissions: frozenset[str] = frozenset()
    requires_approval: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("action name must be non-empty.")
        if not callable(self.handler):
            raise TypeError("action handler must be callable.")
        if not isinstance(self.requires_approval, bool):
            raise TypeError("requires_approval must be a boolean.")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string.")
        for label, values in (("required_arguments", self.required_arguments),
                              ("optional_arguments", self.optional_arguments)):
            if not isinstance(values, tuple) or not all(isinstance(x, str) and x.strip() for x in values):
                raise TypeError(f"{label} must be a tuple of non-empty strings.")
        all_names = self.required_arguments + self.optional_arguments
        if len(set(all_names)) != len(all_names):
            raise ValueError("argument names must be unique.")
        if not isinstance(self.required_permissions, frozenset) or not all(
            isinstance(x, str) and x.strip() for x in self.required_permissions
        ):
            raise TypeError("required_permissions must be a frozenset of non-empty strings.")

@dataclass(frozen=True)
class ActionAuditEvent:
    execution_id: str
    action_name: str
    event: str
    actor: str
    timestamp: str
    detail: str = ""

@dataclass(frozen=True)
class ExecutionRecord:
    id: str
    action_name: str
    requester: str
    status: ExecutionStatus
    created_at: str
    updated_at: str
    arguments: dict[str, Any] = field(repr=False)
    approved_by: str | None = None
    result: Any = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        validate_json_value(self.arguments)
        if self.result is not None:
            validate_json_value(self.result)
