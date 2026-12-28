from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple


@dataclass(frozen=True)
class RCPSPTask:
    id: str
    duration: int
    demands: Tuple[int, ...]


@dataclass(frozen=True)
class RCPSPResult:
    makespan: int
    start_times: Dict[str, int]
    finish_times: Dict[str, int]
    resource_profiles: List[List[int]]      # usage[r][t]
    unconstrained_overloads: List[Tuple[int, int, int, int]]  # (res_idx, t, usage, cap)
    schedules_evaluated: int


def compute_resource_profile(
    tasks: List[RCPSPTask],
    start_times: Dict[str, int],
    capacities: Tuple[int, ...],
) -> Tuple[List[List[int]], List[Tuple[int, int, int, int]]]:
    """F6: Tính biểu đồ sử dụng tài nguyên theo thời gian và liệt kê các điểm quá tải."""
    makespan = max((start_times[t.id] + t.duration for t in tasks), default=0)
    num_res = len(capacities)
    profiles = [[0] * makespan for _ in range(num_res)]
    for t in tasks:
        st = start_times[t.id]
        for r in range(num_res):
            req = t.demands[r]
            if req > 0:
                for tau in range(st, st + t.duration):
                    profiles[r][tau] += req
    overloads: List[Tuple[int, int, int, int]] = []
    for r in range(num_res):
        cap = capacities[r]
        for tau in range(makespan):
            if profiles[r][tau] > cap:
                overloads.append((r, tau, profiles[r][tau], cap))
    return profiles, overloads


def serial_sgs(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    activity_list: List[str],
) -> Tuple[Dict[str, int], int]:
    """T7: Lược đồ sinh lịch nối tiếp (SSGS) — luôn sinh lịch tích cực (active)."""
    tmap = {t.id: t for t in tasks}
    preds: Dict[str, List[str]] = {t.id: [] for t in tasks}
    for u, v in edges:
        preds[v].append(u)

    horizon = sum(t.duration for t in tasks) + 1
    num_res = len(capacities)
    usage = [[0] * horizon for _ in range(num_res)]
    starts: Dict[str, int] = {}

    for tid in activity_list:
        task = tmap[tid]
        est = max((starts[p] + tmap[p].duration for p in preds[tid]), default=0)
        if task.duration == 0:
            starts[tid] = est
            continue
        t = est
        while True:
            ok = True
            for r in range(num_res):
                req = task.demands[r]
                if req == 0:
                    continue
                cap = capacities[r]
                for tau in range(t, t + task.duration):
                    if usage[r][tau] + req > cap:
                        ok = False
                        t = tau + 1
                        break
                if not ok:
                    break
            if ok:
                starts[tid] = t
                for r in range(num_res):
                    req = task.demands[r]
                    if req > 0:
                        for tau in range(t, t + task.duration):
                            usage[r][tau] += req
                break

    makespan = max((starts[t.id] + t.duration for t in tasks), default=0)
    return starts, makespan


def parallel_sgs(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    priority_rank: Dict[str, float],
) -> Tuple[Dict[str, int], int]:
    """T7: Lược đồ sinh lịch song song (PSGS) — sinh lịch không trì hoãn (non-delay)."""
    tmap = {t.id: t for t in tasks}
    preds: Dict[str, List[str]] = {t.id: [] for t in tasks}
    for u, v in edges:
        preds[v].append(u)

    horizon = sum(t.duration for t in tasks) + 1
    num_res = len(capacities)
    usage = [[0] * horizon for _ in range(num_res)]
    scheduled: Dict[str, int] = {}
    unscheduled = set(tmap.keys())
    cur_t = 0

    while unscheduled:
        eligible: List[str] = []
        for tid in unscheduled:
            if all(p in scheduled and scheduled[p] + tmap[p].duration <= cur_t for p in preds[tid]):
                task = tmap[tid]
                ok = True
                for r in range(num_res):
                    req = task.demands[r]
                    if req > 0:
                        for tau in range(cur_t, cur_t + task.duration):
                            if usage[r][tau] + req > capacities[r]:
                                ok = False
                                break
                    if not ok:
                        break
                if ok:
                    eligible.append(tid)

        if eligible:
            eligible.sort(key=lambda x: priority_rank[x])
            chosen = eligible[0]
            task = tmap[chosen]
            scheduled[chosen] = cur_t
            unscheduled.remove(chosen)
            for r in range(num_res):
                req = task.demands[r]
                if req > 0:
                    for tau in range(cur_t, cur_t + task.duration):
                        usage[r][tau] += req
        else:
            cur_t = min(
                scheduled[tid] + tmap[tid].duration
                for tid in scheduled
                if scheduled[tid] + tmap[tid].duration > cur_t
            )

    makespan = max((scheduled[t.id] + t.duration for t in tasks), default=0)
    return scheduled, makespan


def forward_backward_improvement(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    initial_starts: Dict[str, int],
) -> Tuple[Dict[str, int], int, int]:
    """T7: Điều chỉnh hai chiều (FBI - Valls et al., 2005). Trả về (starts, makespan, số lịch đã sinh)."""
    tmap = {t.id: t for t in tasks}
    rev_edges = [(v, u) for (u, v) in edges]
    best_starts = dict(initial_starts)
    best_ms = max((best_starts[t.id] + t.duration for t in tasks), default=0)
    evals = 0

    while True:
        bw_list = sorted(tmap.keys(), key=lambda tid: -(best_starts[tid] + tmap[tid].duration))
        bw_starts, bw_ms = serial_sgs(tasks, rev_edges, capacities, bw_list)
        evals += 1
        rj_starts = {tid: bw_ms - (bw_starts[tid] + tmap[tid].duration) for tid in tmap}

        fw_list = sorted(tmap.keys(), key=lambda tid: rj_starts[tid])
        fw_starts, fw_ms = serial_sgs(tasks, edges, capacities, fw_list)
        evals += 1

        if fw_ms < best_ms:
            best_starts = fw_starts
            best_ms = fw_ms
        else:
            break

    return best_starts, best_ms, evals


def _compute_cpm_priorities(
    tasks: List[RCPSPTask], edges: List[Tuple[str, str]]
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, List[str]], Dict[str, List[str]]]:
    """Tính EST, LFT và tổng số hậu duệ (MTS) dùng làm quy tắc ưu tiên."""
    tmap = {t.id: t for t in tasks}
    preds: Dict[str, List[str]] = {t.id: [] for t in tasks}
    succs: Dict[str, List[str]] = {t.id: [] for t in tasks}
    indeg: Dict[str, int] = {t.id: 0 for t in tasks}
    for u, v in edges:
        preds[v].append(u)
        succs[u].append(v)
        indeg[v] += 1

    q: deque[str] = deque(tid for tid, d in indeg.items() if d == 0)
    topo: List[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    es = {tid: 0 for tid in topo}
    for u in topo:
        for v in succs[u]:
            es[v] = max(es[v], es[u] + tmap[u].duration)
    cp_len = max((es[tid] + tmap[tid].duration for tid in topo), default=0)

    lf = {tid: cp_len for tid in topo}
    for v in reversed(topo):
        ls_v = lf[v] - tmap[v].duration
        for u in preds[v]:
            lf[u] = min(lf[u], ls_v)

    desc: Dict[str, set[str]] = {tid: set() for tid in topo}
    for v in reversed(topo):
        for s in succs[v]:
            desc[v].add(s)
            desc[v].update(desc[s])
    mts = {tid: -len(desc[tid]) for tid in topo}  # âm để nhỏ hơn = ưu tiên cao hơn
    return es, lf, mts, preds, succs


def _sample_priority_list(
    tasks: List[RCPSPTask],
    preds: Dict[str, List[str]],
    succs: Dict[str, List[str]],
    priority_val: Dict[str, float],
    rng: random.Random,
    bias_alpha: float = 1.0,
) -> List[str]:
    """Sinh danh sách công việc hợp lệ tô pô theo Regret-Based Biased Random Sampling (Kolisch)."""
    rem_preds = {t.id: len(preds[t.id]) for t in tasks}
    ready = [t.id for t in tasks if rem_preds[t.id] == 0]
    order: List[str] = []

    while ready:
        if bias_alpha <= 0:
            chosen = min(ready, key=lambda x: priority_val[x])
        else:
            max_p = max(priority_val[x] for x in ready)
            weights = [(max_p - priority_val[x] + 1.0) ** bias_alpha for x in ready]
            chosen = rng.choices(ready, weights=weights, k=1)[0]
        ready.remove(chosen)
        order.append(chosen)
        for v in succs[chosen]:
            rem_preds[v] -= 1
            if rem_preds[v] == 0:
                ready.append(v)
    return order


def solve_sgs(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    rule: Literal["LFT", "EST", "MTS"] = "LFT",
    scheme: Literal["serial", "parallel"] = "serial",
    use_fbi: bool = True,
) -> Tuple[Dict[str, int], int]:
    """Chữ ký thống nhất dùng chung cho TV3 ở hướng mở rộng RCPSP ngẫu nhiên."""
    es, lf, mts, preds, succs = _compute_cpm_priorities(tasks, edges)
    prio_map = {"LFT": lf, "EST": es, "MTS": mts}[rule]
    prio = {k: float(v) for k, v in prio_map.items()}
    if scheme == "parallel":
        starts, ms = parallel_sgs(tasks, edges, capacities, prio)
    else:
        alist = _sample_priority_list(tasks, preds, succs, prio, random.Random(0), bias_alpha=0.0)
        starts, ms = serial_sgs(tasks, edges, capacities, alist)
    if use_fbi:
        starts, ms, _ = forward_backward_improvement(tasks, edges, capacities, starts)
    return starts, ms


def solve_rcpsp_multi_pass(
    tasks: List[RCPSPTask],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    max_schedules: int = 5000,
    seed: int = 2026,
) -> RCPSPResult:
    """F6 & N1: Sinh tối đa `max_schedules` (mặc định 5000) bằng SSGS/PSGS + lấy mẫu thiên vị + FBI."""
    rng = random.Random(seed)
    es, lf, mts, preds, succs = _compute_cpm_priorities(tasks, edges)
    rules: List[Dict[str, float]] = [
        {k: float(v) for k, v in lf.items()},
        {k: float(v) for k, v in es.items()},
        {k: float(v) for k, v in mts.items()},
    ]

    best_starts: Dict[str, int] = {}
    best_ms = 10**12
    evals = 0

    # Thử các quy tắc tất định trước (SSGS + PSGS + FBI)
    for prio in rules:
        if evals >= max_schedules:
            break
        alist = _sample_priority_list(tasks, preds, succs, prio, rng, bias_alpha=0.0)
        st, ms = serial_sgs(tasks, edges, capacities, alist)
        evals += 1
        st, ms, fbi_e = forward_backward_improvement(tasks, edges, capacities, st)
        evals += fbi_e
        if ms < best_ms:
            best_starts, best_ms = st, ms

        if evals < max_schedules:
            st_p, ms_p = parallel_sgs(tasks, edges, capacities, prio)
            evals += 1
            st_p, ms_p, fbi_e = forward_backward_improvement(tasks, edges, capacities, st_p)
            evals += fbi_e
            if ms_p < best_ms:
                best_starts, best_ms = st_p, ms_p

    # Lấy mẫu thiên vị (RBRS) kèm FBI tới đúng giới hạn max_schedules
    while evals + 3 <= max_schedules:
        prio = rules[evals % len(rules)]
        alist = _sample_priority_list(tasks, preds, succs, prio, rng, bias_alpha=2.0)
        st, ms = serial_sgs(tasks, edges, capacities, alist)
        evals += 1
        st, ms, fbi_e = forward_backward_improvement(tasks, edges, capacities, st)
        evals += fbi_e
        if ms < best_ms:
            best_starts, best_ms = st, ms

    tmap = {t.id: t for t in tasks}
    finishes = {tid: best_starts[tid] + tmap[tid].duration for tid in tmap}
    profiles, _ = compute_resource_profile(tasks, best_starts, capacities)
    _, raw_overloads = compute_resource_profile(tasks, es, capacities)
    return RCPSPResult(
        makespan=best_ms,
        start_times=best_starts,
        finish_times=finishes,
        resource_profiles=profiles,
        unconstrained_overloads=raw_overloads,
        schedules_evaluated=evals,
    )
