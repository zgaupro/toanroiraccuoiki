from __future__ import annotations

import cProfile
import pstats
import random
import statistics
import time
from pathlib import Path
from typing import List, Tuple

from ortools.sat.python import cp_model
from projectcpm.core.cpm import solve_cpm_dag
from projectcpm.core.models import Constraint, Task
from projectcpm.core.rcpsp import RCPSPTask, solve_rcpsp_multi_pass


def parse_psplib_sm(path: Path) -> Tuple[List[RCPSPTask], List[Tuple[str, str]], Tuple[int, ...]]:
    """Đọc tệp chuẩn PSPLIB (.sm) của bộ J30 / J120."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    edges: List[Tuple[str, str]] = []
    tasks: List[RCPSPTask] = []
    caps: Tuple[int, ...] = ()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("PRECEDENCE RELATIONS:"):
            i += 2
            while i < len(lines) and not lines[i].startswith("***"):
                parts = lines[i].split()
                if len(parts) >= 3:
                    src = parts[0]
                    for dst in parts[3:]:
                        edges.append((src, dst))
                i += 1
        elif line.startswith("REQUESTS/DURATIONS:"):
            i += 3
            while i < len(lines) and not lines[i].startswith("***"):
                parts = lines[i].split()
                if len(parts) >= 4:
                    tasks.append(RCPSPTask(parts[0], int(parts[2]), tuple(int(x) for x in parts[3:])))
                i += 1
        elif line.startswith("RESOURCEAVAILABILITIES:"):
            i += 2
            if i < len(lines):
                caps = tuple(int(x) for x in lines[i].split())
        i += 1
    return tasks, edges, caps


def solve_rcpsp_cpsat(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    caps: Tuple[int, ...],
    time_limit_s: float = 5.0,
) -> Tuple[float, float, str]:
    """Đối chứng N1 bằng OR-Tools CP-SAT, trả về (LB, UB, status) theo yêu cầu M4."""
    model = cp_model.CpModel()
    horizon = sum(t.duration for t in tasks)
    starts, ends, intervals = {}, {}, {}

    for t in tasks:
        s = model.new_int_var(0, horizon, f"s_{t.id}")
        e = model.new_int_var(0, horizon, f"e_{t.id}")
        iv = model.new_interval_var(s, t.duration, e, f"iv_{t.id}")
        starts[t.id], ends[t.id], intervals[t.id] = s, e, iv

    for u, v in edges:
        model.add(starts[v] >= ends[u])

    for r, cap in enumerate(caps):
        r_ivs = [intervals[t.id] for t in tasks if t.demands[r] > 0]
        r_dems = [t.demands[r] for t in tasks if t.demands[r] > 0]
        if r_ivs:
            model.add_cumulative(r_ivs, r_dems, cap)

    makespan = model.new_int_var(0, horizon, "makespan")
    for t in tasks:
        model.add(makespan >= ends[t.id])
    model.minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.random_seed = 2026
    status = solver.solve(model)
    ub = solver.objective_value if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else float("inf")
    lb = solver.best_objective_bound
    return lb, ub, solver.status_name(status)


def benchmark_20k_tasks_r8(repeats: int = 11) -> None:
    """R8 & N3: Đo trung vị và IQR thời gian chạy dự án 20.000 công việc + profiling."""
    rng = random.Random(42)
    n = 20_000
    tasks = [Task(f"T{i}", float(rng.randint(1, 20))) for i in range(n)]
    constraints = [
        Constraint(f"T{i}", f"T{rng.randint(i + 1, min(n - 1, i + 200))}")
        for i in range(n - 1)
        for _ in range(3)
    ]

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        solve_cpm_dag(tasks, constraints)
        times.append(time.perf_counter() - t0)

    q1, med, q3 = statistics.quantiles(times, n=4)
    print(f"[N3/R8] 20,000 tasks ({len(constraints)} edges): median={med:.4f}s, IQR={q3 - q1:.4f}s")

    prof = cProfile.Profile()
    prof.enable()
    solve_cpm_dag(tasks, constraints)
    prof.disable()
    pstats.Stats(prof).sort_stats("tottime").print_stats(10)


if __name__ == "__main__":
    benchmark_20k_tasks_r8()
