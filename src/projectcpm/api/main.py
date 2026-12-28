from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from projectcpm.core.cpm import recalculate_with_progress, solve_cpm
from projectcpm.core.crashing import CrashTask, solve_crashing_fulkerson
from projectcpm.core.models import Constraint, RelationType, Task, TaskProgress, TaskStatus
from projectcpm.core.pert import PERTTask, analyze_pert, evaluate_stochastic_rcpsp
from projectcpm.core.rcpsp import RCPSPTask, solve_rcpsp_multi_pass

app = FastAPI(title="ProjectCPM API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TaskIn(BaseModel):
    id: str = Field(..., min_length=1)
    duration: float = Field(..., ge=0)
    name: str = ""


class ConstraintIn(BaseModel):
    src: str
    dst: str
    rel_type: Literal["FS", "SS", "FF", "SF"] = "FS"
    lag: float = 0.0
    is_max: bool = False


class CPMRequest(BaseModel):
    tasks: List[TaskIn]
    constraints: List[ConstraintIn] = []


class ProgressIn(BaseModel):
    task_id: str
    status: Literal["NOT_STARTED", "IN_PROGRESS", "COMPLETED"]
    actual_start: Optional[float] = None
    actual_finish: Optional[float] = None
    remaining_duration: Optional[float] = None


class ProgressRequest(CPMRequest):
    status_date: float = Field(..., ge=0)
    progress: List[ProgressIn] = []


class PERTTaskIn(BaseModel):
    id: str
    optimistic: float = Field(..., ge=0)
    most_likely: float = Field(..., ge=0)
    pessimistic: float = Field(..., ge=0)


class PERTRequest(BaseModel):
    tasks: List[PERTTaskIn]
    edges: List[Tuple[str, str]] = []
    deadline: float = Field(..., ge=0)
    n_samples: int = Field(10_000, ge=100, le=100_000)
    seed: int = 2026


class CrashTaskIn(BaseModel):
    id: str
    d_min: float = Field(..., ge=0)
    d_max: float = Field(..., ge=0)
    crash_cost: float = Field(..., ge=0)


class CrashRequest(BaseModel):
    tasks: List[CrashTaskIn]
    edges: List[Tuple[str, str]] = []
    target_deadline: float = Field(..., ge=0)


class RCPSPTaskIn(BaseModel):
    id: str
    duration: int = Field(..., ge=0)
    demands: List[int]


class RCPSPRequest(BaseModel):
    tasks: List[RCPSPTaskIn]
    edges: List[Tuple[str, str]] = []
    capacities: List[int]
    max_schedules: int = Field(500, ge=10, le=5000)
    seed: int = 2026


class StochasticRCPSPRequest(BaseModel):
    tasks: List[PERTTaskIn]
    demands: Dict[str, List[int]]
    edges: List[Tuple[str, str]] = []
    capacities: List[int]
    deadline: int = Field(..., ge=1)
    n_scenarios: int = Field(200, ge=20, le=2000)
    seed: int = 2026


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/cpm")
def api_cpm(req: CPMRequest) -> dict:
    try:
        tasks = [Task(t.id, t.duration, t.name) for t in req.tasks]
        cons = [Constraint(c.src, c.dst, RelationType(c.rel_type), c.lag, c.is_max) for c in req.constraints]
        return asdict(solve_cpm(tasks, cons))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/cpm/progress")
def api_progress(req: ProgressRequest) -> dict:
    try:
        tasks = [Task(t.id, t.duration, t.name) for t in req.tasks]
        cons = [Constraint(c.src, c.dst, RelationType(c.rel_type), c.lag, c.is_max) for c in req.constraints]
        progs = [
            TaskProgress(p.task_id, TaskStatus(p.status), p.actual_start, p.actual_finish, p.remaining_duration)
            for p in req.progress
        ]
        return asdict(recalculate_with_progress(tasks, cons, progs, req.status_date))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/pert")
def api_pert(req: PERTRequest) -> dict:
    try:
        tasks = [PERTTask(t.id, t.optimistic, t.most_likely, t.pessimistic) for t in req.tasks]
        return asdict(analyze_pert(tasks, req.edges, req.deadline, req.n_samples, req.seed))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/crashing")
def api_crashing(req: CrashRequest) -> dict:
    try:
        tasks = [CrashTask(t.id, t.d_min, t.d_max, t.crash_cost) for t in req.tasks]
        return asdict(solve_crashing_fulkerson(tasks, req.edges, req.target_deadline))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rcpsp")
def api_rcpsp(req: RCPSPRequest) -> dict:
    try:
        tasks = [RCPSPTask(t.id, t.duration, tuple(t.demands)) for t in req.tasks]
        return asdict(solve_rcpsp_multi_pass(tasks, req.edges, tuple(req.capacities), req.max_schedules, req.seed))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rcpsp/stochastic")
def api_stochastic_rcpsp(req: StochasticRCPSPRequest) -> dict:
    try:
        tasks = [PERTTask(t.id, t.optimistic, t.most_likely, t.pessimistic) for t in req.tasks]
        dems = {k: tuple(v) for k, v in req.demands.items()}
        res = evaluate_stochastic_rcpsp(tasks, dems, req.edges, tuple(req.capacities), req.deadline, req.n_scenarios, req.seed)
        return {"policies": [asdict(m) for m in res]}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
