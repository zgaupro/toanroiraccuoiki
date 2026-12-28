from __future__ import annotations

import random
import numpy as np
import pytest
from scipy.optimize import linprog

from projectcpm.core.crashing import CrashTask, solve_crashing_fulkerson
from projectcpm.core.rcpsp import (
    RCPSPTask,
    forward_backward_improvement,
    parallel_sgs,
    serial_sgs,
    solve_rcpsp_multi_pass,
)


def _solve_crashing_highs(tasks, edges, target):
    n = len(tasks)
    idx = {t.id: i for i, t in enumerate(tasks)}
    c = np.array([0.0] * n + [t.crash_cost for t in tasks])
    a_ub, b_ub = [], []
    for u, v in edges:
        iu, iv = idx[u], idx[v]
        row = np.zeros(2 * n)
        row[iu], row[iv], row[n + iu] = 1.0, -1.0, -1.0
        a_ub.append(row)
        b_ub.append(-tasks[iu].d_max)
    for i, t in enumerate(tasks):
        row = np.zeros(2 * n)
        row[i], row[n + i] = 1.0, -1.0
        a_ub.append(row)
        b_ub.append(target - t.d_max)
    bounds = [(0.0, None)] * n + [(0.0, t.d_max - t.d_min) for t in tasks]
    res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    return res.success, float(res.fun) if res.success else float("inf")


def test_n3_crashing_fulkerson_matches_highs() -> None:
    """N3: Đối chứng Fulkerson với HiGHS trên 100 DAG ngẫu nhiên (seed cố định)."""
    rng = random.Random(2026)
    for _ in range(100):
        n = rng.randint(5, 18)
        tasks = [
            CrashTask(f"T{i}", d_min := float(rng.randint(1, 5)), d_min + rng.randint(0, 6), float(rng.randint(1, 50)))
            for i in range(n)
        ]
        edges = [(f"T{i}", f"T{j}") for i in range(n) for j in range(i + 1, n) if rng.random() < 0.25]
        # Tính T_max, T_min
        es_max = {t.id: 0.0 for t in tasks}
        es_min = {t.id: 0.0 for t in tasks}
        dmax = {t.id: t.d_max for t in tasks}
        dmin = {t.id: t.d_min for t in tasks}
        for u, v in edges:
            es_max[v] = max(es_max[v], es_max[u] + dmax[u])
            es_min[v] = max(es_min[v], es_min[u] + dmin[u])
        t_max = max(es_max[t.id] + t.d_max for t in tasks)
        t_min = max(es_min[t.id] + t.d_min for t in tasks)

        for target in (t_max, (t_max + t_min) / 2.0, t_min, t_min - 1.0):
            res_f = solve_crashing_fulkerson(tasks, edges, target)
            ok_h, cost_h = _solve_crashing_highs(tasks, edges, target)
            assert res_f.feasible == ok_h
            if ok_h:
                assert res_f.min_cost == pytest.approx(cost_h, abs=1e-6)


def test_t7_kolisch_counterexample_and_fbi() -> None:
    """T7: Chứng thực PSGS bỏ lỡ tối ưu trên phản ví dụ Kolisch, còn SSGS và FBI đạt tối ưu 5."""
    tasks = [
        RCPSPTask("J1", 2, (2,)),
        RCPSPTask("J2", 1, (2,)),
        RCPSPTask("J3", 2, (3,)),
        RCPSPTask("J4", 2, (2,)),
    ]
    edges = [("J2", "J3"), ("J3", "J4")]
    cap = (4,)

    # PSGS ra 6
    st_p, ms_p = parallel_sgs(tasks, edges, cap, {"J1": 0, "J2": 1, "J3": 2, "J4": 3})
    assert ms_p == 6

    # SSGS ra tối ưu 5
    _, ms_s = serial_sgs(tasks, edges, cap, ["J2", "J3", "J4", "J1"])
    assert ms_s == 5

    # FBI cải thiện lịch PSGS 6 -> 5
    _, ms_fbi, _ = forward_backward_improvement(tasks, edges, cap, st_p)
    assert ms_fbi == 5

    # Multi-pass kiểm tra hợp lệ tài nguyên
    res = solve_rcpsp_multi_pass(tasks, edges, cap, max_schedules=50, seed=2026)
    assert res.makespan == 5
    assert all(u <= cap[0] for u in res.resource_profiles[0])
