from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class RelationType(str, Enum):
    FS = "FS"  # Finish-to-Start
    SS = "SS"  # Start-to-Start
    FF = "FF"  # Finish-to-Finish
    SF = "SF"  # Start-to-Finish


class TaskStatus(str, Enum):
    NOT_STARTED = "NOT_STARTED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class Task:
    id: str
    duration: float
    name: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("Task id must be a non-empty string.")
        if self.duration < 0:
            raise ValueError(f"Task '{self.id}' has negative duration: {self.duration}")


@dataclass(frozen=True)
class Constraint:
    src: str
    dst: str
    rel_type: RelationType = RelationType.FS
    lag: float = 0.0
    is_max: bool = False  # False = độ trễ tối thiểu (>=), True = độ trễ tối đa (<=)


@dataclass(frozen=True)
class TaskProgress:
    task_id: str
    status: TaskStatus
    actual_start: Optional[float] = None
    actual_finish: Optional[float] = None
    remaining_duration: Optional[float] = None


@dataclass(frozen=True)
class TaskSchedule:
    task_id: str
    duration: float
    es: float
    ef: float
    ls: float
    lf: float
    slack: float
    is_critical: bool


@dataclass
class CPMResult:
    feasible: bool
    makespan: float = 0.0
    schedules: Dict[str, TaskSchedule] = field(default_factory=dict)
    critical_tasks: List[str] = field(default_factory=list)
    critical_edges: List[tuple[str, str]] = field(default_factory=list)
    topo_order: List[str] = field(default_factory=list)
    conflict_cycle: Optional[List[str]] = None
