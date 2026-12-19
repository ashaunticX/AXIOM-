"""Pydantic models for type-safe state management."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PipelineStage(str, Enum):
    PLANNING = "planning"
    WORKERS = "workers"
    JUDGING = "judging"
    COMPLETE = "complete"
    FAILED = "failed"


class WorkerId(str, Enum):
    W1 = "1"
    W2 = "2"
    W3 = "3"


class Task(BaseModel):
    id: str
    description: str
    assignee: WorkerId
    status: str = "pending"  # "pending", "completed", "failed"
    result: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 1


class JudgeResult(BaseModel):
    score: int = Field(ge=1, le=10)
    notes: str
    recommendations: List[str] = []


class PipelineState(BaseModel):
    topic: str
    stage: PipelineStage = PipelineStage.PLANNING
    planned_tasks: List[Task] = []
    worker_results: Dict[WorkerId, Optional[str]] = {}
    judge_score: Optional[int] = None
    judge_notes: str = ""
    final_report: str = ""
    error: Optional[str] = None
    completed: bool = False


class WorkerConfigModel(BaseModel):
    id: str
    name: str
    description: str
    retry_policy: str = "standard"
    max_retries: int = 1


class PipelineConfigModel(BaseModel):
    max_retries: int = 1
    worker_timeout: int = 30
    judge_threshold: int = 7
    workers: List[WorkerConfigModel] = []