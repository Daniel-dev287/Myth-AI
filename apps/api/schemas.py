import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    retryable: bool = False

    @classmethod
    def success(cls, data: Any = None, metadata: Optional[Dict[str, Any]] = None) -> "ToolResult":
        return cls(ok=True, data=data, metadata=metadata or {})

    @classmethod
    def failure(
        cls,
        error_type: str,
        error: str,
        metadata: Optional[Dict[str, Any]] = None,
        retryable: bool = False,
    ) -> "ToolResult":
        return cls(
            ok=False,
            error=error,
            error_type=error_type,
            metadata=metadata or {},
            retryable=retryable,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "error_type": self.error_type,
            "metadata": self.metadata,
            "retryable": self.retryable,
        }

    def to_tool_content(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=_json_default)


@dataclass
class PersistenceResult:
    ok: bool
    error: Optional[str] = None
    record_id: Optional[int] = None


@dataclass
class TaskState:
    conversation_id: int
    goal: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "pending"
    steps: List[Dict[str, Any]] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    search_attempts: int = 0
    search_terminal_failure: bool = False
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None

    def touch(self) -> None:
        self.updated_at = utc_now_iso()

    def set_status(self, status: str) -> None:
        self.status = status
        self.touch()
        if status in {"succeeded", "failed", "cancelled", "max_steps_reached", "task_timeout"}:
            self.completed_at = self.completed_at or utc_now_iso()

    def add_error(self, call_id: Optional[str], tool: str, error_type: str, error: str, retryable: bool = False) -> None:
        self.errors.append({
            "call_id": call_id,
            "tool": tool,
            "error_type": error_type,
            "error": error,
            "retryable": retryable,
            "ts": utc_now_iso(),
        })
        self.touch()


@dataclass
class TurnResult:
    task: TaskState
    final_content: str
    events: List[Dict[str, Any]] = field(default_factory=list)
    persistence_errors: List[str] = field(default_factory=list)