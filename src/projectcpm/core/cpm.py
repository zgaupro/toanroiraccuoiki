from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

from .models import (
    CPMResult,
    Constraint,
    RelationType,
    Task,
    TaskProgress,
    TaskSchedule,
    TaskStatus,
)

EPS = 1e-9
_SOURCE = "__SOURCE__"
_SINK = "__SINK__"


def constraint_to_edge(
    constraint: Constraint, durations: Dict[str, float]
) -> Tuple[str, str, float]:
    """Quy đổi ràng buộc FS/SS/FF/SF (min/max lag) về cung (u, v, w) biểu diễn S_v >= S_u + w."""
    if constraint.src not in durations:
        raise KeyError(f"Unknown source task: '{constraint.src}'")
    if constraint.dst not in durations:
        raise KeyError(f"Unknown destination task: '{constraint.dst}'")

    di = durations[constraint.src]
    dj = durations[constraint.dst]
    lag = constraint.lag

    if not constraint.is_max:
        if constraint.rel_type is RelationType.FS:
            return (constraint.src, constraint.dst, di + lag)
        if constraint.rel_type is RelationType.SS:
            return (constraint.src, constraint.dst, lag)
        if constraint.rel_type is RelationType.FF:
            return (constraint.src, constraint.dst, di - dj + lag)
        if constraint.rel_type is RelationType.SF:
            return (constraint.src, constraint.dst, lag - dj)
    else:
        if constraint.rel_type is RelationType.FS:
            return (constraint.dst, constraint.src, -(di + lag))
        if constraint.rel_type is RelationType.SS:
            return (constraint.dst, constraint.src, -lag)
        if constraint.rel_type is RelationType.FF:
            return (constraint.dst, constraint.src, dj - di - lag)
        if constraint.rel_type is RelationType.SF:
            return (constraint.dst, constraint.src, dj - lag)

    raise ValueError(f"Unsupported relation type: {constraint.rel_type}")


def _validate_unique_tasks(tasks: Iterable[Task]) -> Dict[str, Task]:
    task_map: Dict[str, Task] = {}
    for t in tasks:
        if t.id in task_map:
            raise ValueError(f"Duplicate task id: '{t.id}'")
        task_map[t.id] = t
    return task_map


def _find_any_directed_cycle(
    nodes: List[str], adj: Dict[str, List[Tuple[str, float]]]
) -> Optional[List[str]]:
    """Tìm và trích xuất một chu trình có hướng bằng DFS 3 màu (F1)."""
    color: Dict[str, int] = {u: 0 for u in nodes}  # 0: trắng, 1: xám, 2: đen
    parent: Dict[str, Optional[str]] = {u: None for u in nodes}

    for start in nodes:
        if color[start] != 0:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            u, idx = stack[-1]
            neighbors = adj[u]
            if idx < len(neighbors):
                stack[-1] = (u, idx + 1)
                v, _ = neighbors[idx]
                if color[v] == 0:
                    parent[v] = u
                    color[v] = 1
                    stack.append((v, 0))
                elif color[v] == 1:
                    cycle = [v]
                    cur: Optional[str] = u
                    while cur is not None and cur != v:
                        cycle.append(cur)
                        cur = parent[cur]
                    cycle.append(v)
                    cycle.reverse()
                    return cycle
            else:
                color[u] = 2
                stack.pop()
    return None


def solve_cpm_dag(tasks: List[Task], constraints: List[Constraint]) -> CPMResult:
    """
    T1 & F1, F2: Sắp xếp tô pô (Kahn) + QHD tính ES, EF, LS, LF, slack trong O(|J| + |A|).
    Áp dụng cho mạng không chứa ràng buộc độ trễ tối đa (và không có chu trình).
    """
    task_map = _validate_unique_tasks(tasks)
    if not task_map:
        return CPMResult(feasible=True, makespan=0.0)

    durations = {tid: t.duration for tid, t in task_map.items()}
    adj: Dict[str, List[Tuple[str, float]]] = {tid: [] for tid in task_map}
    rev: Dict[str, List[Tuple[str, float]]] = {tid: [] for tid in task_map}
    indeg: Dict[str, int] = {tid: 0 for tid in task_map}

    for c in constraints:
        if c.is_max:
            raise ValueError("Max-lag constraint detected; use solve_cpm_general().")
        u, v, w = constraint_to_edge(c, durations)
        adj[u].append((v, w))
        rev[v].append((u, w))
        indeg[v] += 1

    # Bước 1: Sắp xếp tô pô Kahn O(|J| + |A|)
    queue: deque[str] = deque(tid for tid, deg in indeg.items() if deg == 0)
    topo: List[str] = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        for v, _ in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo) != len(task_map):
        cycle = _find_any_directed_cycle(list(task_map.keys()), adj)
        return CPMResult(feasible=False, conflict_cycle=cycle)

    # Bước 2: Lượt xuôi tính ES, EF
    es: Dict[str, float] = {tid: 0.0 for tid in task_map}
    for u in topo:
        es_u = es[u]
        for v, w in adj[u]:
            cand = es_u + w
            if cand > es[v]:
                es[v] = cand

    ef: Dict[str, float] = {tid: es[tid] + durations[tid] for tid in task_map}
    makespan = max(ef.values(), default=0.0)

    # Bước 3: Lượt ngược tính LS, LF
    ls: Dict[str, float] = {tid: makespan - durations[tid] for tid in task_map}
    for v in reversed(topo):
        ls_v = ls[v]
        for u, w in rev[v]:
            cand = ls_v - w
            if cand < ls[u]:
                ls[u] = cand

    return _build_result(task_map, durations, es, ls, makespan, adj, topo)


def solve_cpm_general(
    tasks: List[Task],
    constraints: List[Constraint],
    extra_edges: Optional[List[Tuple[str, str, float]]] = None,
) -> CPMResult:
    """
    T5 & F7: Thuật toán Bellman-Ford đường đi dài nhất O(|J||A|) cho hệ ràng buộc
    có độ trễ tối thiểu & tối đa. Phát hiện và trích xuất chu trình độ dài dương nếu mâu thuẫn.
    """
    task_map = _validate_unique_tasks(tasks)
    if not task_map:
        return CPMResult(feasible=True, makespan=0.0)

    durations = {tid: t.duration for tid, t in task_map.items()}
    nodes = [_SOURCE] + list(task_map.keys()) + [_SINK]
    edges: List[Tuple[str, str, float]] = []
    adj: Dict[str, List[Tuple[str, float]]] = {tid: [] for tid in task_map}

    for tid, dur in durations.items():
        edges.append((_SOURCE, tid, 0.0))
        edges.append((tid, _SINK, dur))

    for c in constraints:
        u, v, w = constraint_to_edge(c, durations)
        edges.append((u, v, w))
        adj[u].append((v, w))

    if extra_edges:
        edges.extend(extra_edges)

    # Bellman-Ford xuôi: tìm khoảng cách lớn nhất từ _SOURCE
    dist: Dict[str, float] = {u: float("-inf") for u in nodes}
    pred: Dict[str, Optional[str]] = {u: None for u in nodes}
    dist[_SOURCE] = 0.0

    n_nodes = len(nodes)
    last_updated: Optional[str] = None
    for _ in range(n_nodes):
        last_updated = None
        for u, v, w in edges:
            du = dist[u]
            if du > float("-inf") and du + w > dist[v] + EPS:
                dist[v] = du + w
                pred[v] = u
                last_updated = v
        if last_updated is None:
            break

    # Nếu vòng thứ n_nodes vẫn nới lỏng -> tồn tại chu trình độ dài dương
    if last_updated is not None:
        cur = last_updated
        for _ in range(n_nodes):
            nxt = pred[cur]
            if nxt is None:
                break
            cur = nxt
        cycle = [cur]
        step = pred[cur]
        while step is not None and step != cur:
            cycle.append(step)
            step = pred[step]
        cycle.append(cur)
        cycle.reverse()
        # Lọc bỏ đỉnh giả nếu chỉ muốn hiển thị chuỗi công việc gây mâu thuẫn
        cleaned = [x for x in cycle if x not in (_SOURCE, _SINK)]
        return CPMResult(feasible=False, conflict_cycle=cleaned or cycle)

    makespan = dist[_SINK]

    # Bellman-Ford ngược: cực tiểu hóa LS_u <= LS_v - w với LS[_SINK] = makespan
    ls_all: Dict[str, float] = {u: float("inf") for u in nodes}
    ls_all[_SINK] = makespan
    for _ in range(n_nodes - 1):
        changed = False
        for u, v, w in edges:
            lv = ls_all[v]
            if lv < float("inf") and lv - w < ls_all[u] - EPS:
                ls_all[u] = lv - w
                changed = True
        if not changed:
            break

    es = {tid: dist[tid] for tid in task_map}
    ls = {tid: ls_all[tid] for tid in task_map}
    return _build_result(task_map, durations, es, ls, makespan, adj, topo=[])


def solve_cpm(tasks: List[Task], constraints: List[Constraint]) -> CPMResult:
    """Điểm vào thống nhất: ưu tiên Kahn+DP O(|J|+|A|) nếu không có max-lag."""
    if any(c.is_max for c in constraints):
        return solve_cpm_general(tasks, constraints)
    return solve_cpm_dag(tasks, constraints)


def recalculate_with_progress(
    tasks: List[Task],
    constraints: List[Constraint],
    progress_list: List[TaskProgress],
    status_date: float,
) -> CPMResult:
    """
    F5: Cập nhật tiến độ thực tế tại thời điểm `status_date` và tính lại đường găng.
    - COMPLETED: cố định S_j = actual_start, d_j = actual_finish - actual_start.
    - IN_PROGRESS: cố định S_j = actual_start, d_j = (status_date - actual_start) + remaining.
    - NOT_STARTED: ràng buộc S_j >= status_date.
    """
    if status_date < 0:
        raise ValueError("status_date must be non-negative.")

    prog_map = {p.task_id: p for p in progress_list}
    updated_tasks: List[Task] = []
    extra_edges: List[Tuple[str, str, float]] = []

    for t in tasks:
        p = prog_map.get(t.id)
        if p is None or p.status is TaskStatus.NOT_STARTED:
            updated_tasks.append(t)
            extra_edges.append((_SOURCE, t.id, status_date))
        elif p.status is TaskStatus.COMPLETED:
            if p.actual_start is None or p.actual_finish is None:
                raise ValueError(f"Completed task '{t.id}' requires actual_start and actual_finish.")
            if p.actual_finish < p.actual_start:
                raise ValueError(f"Task '{t.id}' has actual_finish < actual_start.")
            eff_dur = p.actual_finish - p.actual_start
            updated_tasks.append(Task(id=t.id, duration=eff_dur, name=t.name))
            # Cố định S_j = actual_start bằng cặp cung hai chiều với _SOURCE
            extra_edges.append((_SOURCE, t.id, p.actual_start))
            extra_edges.append((t.id, _SOURCE, -p.actual_start))
        elif p.status is TaskStatus.IN_PROGRESS:
            if p.actual_start is None or p.remaining_duration is None:
                raise ValueError(f"In-progress task '{t.id}' requires actual_start and remaining_duration.")
            if p.remaining_duration < 0 or p.actual_start > status_date:
                raise ValueError(f"Invalid progress values for in-progress task '{t.id}'.")
            eff_dur = (status_date - p.actual_start) + p.remaining_duration
            updated_tasks.append(Task(id=t.id, duration=eff_dur, name=t.name))
            extra_edges.append((_SOURCE, t.id, p.actual_start))
            extra_edges.append((t.id, _SOURCE, -p.actual_start))

    return solve_cpm_general(updated_tasks, constraints, extra_edges=extra_edges)


def _build_result(
    task_map: Dict[str, Task],
    durations: Dict[str, float],
    es: Dict[str, float],
    ls: Dict[str, float],
    makespan: float,
    adj: Dict[str, List[Tuple[str, float]]],
    topo: List[str],
) -> CPMResult:
    schedules: Dict[str, TaskSchedule] = {}
    critical_tasks: List[str] = []
    order = topo if topo else list(task_map.keys())

    for tid in order:
        d = durations[tid]
        slack = ls[tid] - es[tid]
        is_crit = abs(slack) <= EPS
        if is_crit:
            slack = 0.0
            critical_tasks.append(tid)
        schedules[tid] = TaskSchedule(
            task_id=tid,
            duration=d,
            es=es[tid],
            ef=es[tid] + d,
            ls=ls[tid],
            lf=ls[tid] + d,
            slack=slack,
            is_critical=is_crit,
        )

    crit_set = set(critical_tasks)
    critical_edges: List[Tuple[str, str]] = []
    for u in order:
        if u not in crit_set:
            continue
        for v, w in adj[u]:
            if v in crit_set and abs(es[v] - (es[u] + w)) <= EPS:
                critical_edges.append((u, v))

    return CPMResult(
        feasible=True,
        makespan=makespan,
        schedules=schedules,
        critical_tasks=critical_tasks,
        critical_edges=critical_edges,
        topo_order=topo,
    )
