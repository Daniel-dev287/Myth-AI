"""Model request Pydantic yang dipakai router."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    provider: str = "9router"
    model: str = ""
    conversation_id: Optional[int] = None
    dataset_id: Optional[str] = None


class SettingRequest(BaseModel):
    key: str
    value: Any


class ChartRequest(BaseModel):
    theme: Optional[str] = None


class AutoMLRequest(BaseModel):
    target: str
    task: str = "auto"
    test_size: float = 0.2
    random_state: int = 42
    algorithms: Optional[List[str]] = None
    use_ai: bool = False
    model: Optional[str] = None
    clean: bool = True
    validation_strategy: str = "cv"
    cv_folds: int = 5
    cv_repeats: int = 1
    val_size: float = 0.2
    time_column: Optional[str] = None
    forecast_horizon: int = 1
    class_order: Optional[List[str]] = None
    confidence_level: float = 0.95
    bootstrap_iterations: int = 300
    purge_gap: int = 0


class HealthFixItem(BaseModel):
    issue_id: str
    fix_id: str


class HealthFixRequest(BaseModel):
    fixes: List[HealthFixItem] = []


class RefineryRequest(BaseModel):
    target: Optional[str] = None
    use_ai: bool = False
    model: Optional[str] = None
    fixes: List[HealthFixItem] = []


class SandboxRequest(BaseModel):
    code: str


class ReportRequest(BaseModel):
    title: str = "Laporan Analisis Data"
    markdown: str
    figures: Optional[List[Dict[str, Any]]] = None


class ConversationRequest(BaseModel):
    title: Optional[str] = None


class ConversationUpdateRequest(BaseModel):
    title: str = ""
