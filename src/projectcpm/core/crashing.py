from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

EPS = 1e-9
INF = 1e15


@dataclass(frozen=True)
class CrashTask:
    id: str
    d_min: float
    d_max: float
    crash_cost: float  # Chi phí rút ngắn trên 1 đơn vị thời gian

    def __post_init__(self) -> None:
        if self.d_min < 0 or self.d_max < self.d_min:
            raise ValueError(f"Invalid duration bounds for '{self.id}': [{self.d_min}, {self.d_max}]")
        if self.crash_cost < 0:
            raise ValueError(f"Negative crash cost for '{self.id}': {self.crash_cost}")


@dataclass(frozen=True)
class CrashResult:
    feasible: bool
    target_deadline: float
    achieved_makespan: float
    min_cost: float
    new_durations: Dict[str, float]
    crashed_amounts: Dict[str, float]
    tradeoff_curve: List[Tuple[float, float]]  # Danh sách (makespan, min_cost)


def solve_crashing_fulkerson(
    tasks: List[CrashTask],
    edges: List[Tuple[str, str]],
    target_deadline: float,
) -> CrashResult:
    """
    T6 & F4: Thuật toán luồng chi phí nhỏ nhất của Fulkerson (1961) cho bài toán rút ngắn tiến độ.
    Trả về nghiệm tối ưu kèm đường cong đánh đổi thời gian - chi phí lồi, tuyến tính từng khúc.
    """
    n = len(tasks)
    if n == 0:
        return CrashResult(True, target_deadline, 0.0, 0.0, {}, {}, [(0.0, 0.0)])

    source, sink = 0, 1
    num_nodes = 2 + 2 * n
    task_idx = {t.id: i for i, t in enumerate(tasks)}

    # Mỗi cung lưu [u, v, cap, length, flow]
    arcs: List[List[float]] = []
    adj: List[List[int]] = [[] for _ in range(num_nodes)]

    def add_arc(u: int, v: int, cap: float, length: float) -> None:
        aid = len(arcs)
        arcs.append([float(u), float(v), cap, length, 0.0])
        adj[u].append(aid)
        adj[v].append(aid)

    for i, t in enumerate(tasks):
        u_in = 2 + 2 * i
        u_out = 3 + 2 * i
        add_arc(source, u_in, INF, 0.0)
        add_arc(u_out, sink, INF, 0.0)
        add_arc(u_in, u_out, t.crash_cost, t.d_max)  # Cung rút ngắn có sức chứa c_j
        add_arc(u_in, u_out, INF, t.d_min)           # Cung tới hạn d_min

    indeg = [0] * n
    t_adj: List[List[int]] = [[] for _ in range(n)]
    for u_id, v_id in edges:
        iu, iv = task_idx[u_id], task_idx[v_id]
        add_arc(3 + 2 * iu, 2 + 2 * iv, INF, 0.0)
        t_adj[iu].append(iv)
        indeg[iv] += 1

    # Khởi tạo thế vị pi bằng đường đi dài nhất trên DAG với d_max
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: List[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in t_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise ValueError("Crashing requires an acyclic precedence graph (DAG).")

    pi = [0.0] * num_nodes
    for i in topo:
        u_in = 2 + 2 * i
        u_out = 3 + 2 * i
        pi[u_out] = pi[u_in] + tasks[i].d_max
        for v in t_adj[i]:
            v_in = 2 + 2 * v
            if pi[u_out] > pi[v_in]:
                pi[v_in] = pi[u_out]
        if pi[u_out] > pi[sink]:
            pi[sink] = pi[u_out]

    total_flow = 0.0
    total_cost = 0.0
    curve: List[Tuple[float, float]] = [(pi[sink], 0.0)]

    while pi[sink] > target_deadline + EPS:
        # Bước 1: Tìm luồng cực đại trên mạng con cung chặt bằng Edmonds-Karp
        while True:
            parent_node = [-1] * num_nodes
            parent_arc = [-1] * num_nodes
            parent_dir = [0] * num_nodes
            parent_node[source] = source
            bfs: deque[int] = deque([source])

            while bfs and parent_node[sink] == -1:
                u = bfs.popleft()
                for aid in adj[u]:
                    au_f, av_f, cap, length, f = arcs[aid]
                    au, av = int(au_f), int(av_f)
                    if abs((pi[av] - pi[au]) - length) <= EPS:
                        if au == u and parent_node[av] == -1 and cap - f > EPS:
                            parent_node[av] = u
                            parent_arc[av] = aid
                            parent_dir[av] = 1
                            bfs.append(av)
                        elif av == u and parent_node[au] == -1 and f > EPS:
                            parent_node[au] = u
                            parent_arc[au] = aid
                            parent_dir[au] = -1
                            bfs.append(au)

            if parent_node[sink] == -1:
                break

            bottleneck = INF
            cur = sink
            while cur != source:
                aid = parent_arc[cur]
                _, _, cap, _, f = arcs[aid]
                bottleneck = min(bottleneck, cap - f if parent_dir[cur] == 1 else f)
                cur = parent_node[cur]

            if bottleneck >= INF / 2:
                return CrashResult(False, target_deadline, pi[sink], float("inf"), {}, {}, curve)

            cur = sink
            while cur != source:
                aid = parent_arc[cur]
                if parent_dir[cur] == 1:
                    arcs[aid][4] += bottleneck
                else:
                    arcs[aid][4] -= bottleneck
                cur = parent_node[cur]
            total_flow += bottleneck

        # Bước 2: Lát cắt cực tiểu S_cut -> cập nhật thế vị ngoài S_cut
        in_cut = [parent_node[v] != -1 for v in range(num_nodes)]
        delta = pi[sink] - target_deadline
        for au_f, av_f, _, length, _ in arcs:
            u, v = int(au_f), int(av_f)
            gap = (pi[v] - pi[u]) - length
            if in_cut[u] and not in_cut[v] and gap > EPS:
                delta = min(delta, gap)
            elif not in_cut[u] and in_cut[v] and gap < -EPS:
                delta = min(delta, -gap)

        if delta <= EPS:
            return CrashResult(False, target_deadline, pi[sink], float("inf"), {}, {}, curve)

        for v in range(num_nodes):
            if not in_cut[v]:
                pi[v] -= delta
        total_cost += total_flow * delta
        curve.append((pi[sink], total_cost))

    new_durs: Dict[str, float] = {}
    crashed: Dict[str, float] = {}
    for i, t in enumerate(tasks):
        d_eff = max(t.d_min, min(t.d_max, pi[3 + 2 * i] - pi[2 + 2 * i]))
        new_durs[t.id] = d_eff
        crashed[t.id] = max(0.0, t.d_max - d_eff)

    return CrashResult(
        feasible=True,
        target_deadline=target_deadline,
        achieved_makespan=pi[sink],
        min_cost=total_cost,
        new_durations=new_durs,
        crashed_amounts=crashed,
        tradeoff_curve=curve,
    )
