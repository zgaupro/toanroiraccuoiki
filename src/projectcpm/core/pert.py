from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

from .rcpsp import RCPSPTask, solve_sgs


@dataclass(frozen=True)
class PERTTask:
    id: str
    optimistic: float   # a
    most_likely: float  # m
    pessimistic: float  # b

    def __post_init__(self) -> None:
        if not (0 <= self.optimistic <= self.most_likely <= self.pessimistic):
            raise ValueError(f"PERT requires 0 <= a <= m <= b for task '{self.id}'")

    @property
    def mean(self) -> float:
        return (self.optimistic + 4.0 * self.most_likely + self.pessimistic) / 6.0

    @property
    def variance(self) -> float:
        return ((self.pessimistic - self.optimistic) / 6.0) ** 2


@dataclass(frozen=True)
class PERTResult:
    critical_path: List[str]
    analytical_mean: float
    analytical_std: float
    analytical_prob: float
    mc_mean: float
    mc_std: float
    mc_p90: float
    mc_p95: float
    mc_prob: float
    histogram_bins: List[float]
    histogram_counts: List[int]


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def analyze_pert(
    tasks: List[PERTTask],
    edges: List[Tuple[str, str]],
    deadline: float,
    n_samples: int = 10_000,
    seed: int = 2026,
) -> PERTResult:
    """T4 & F3: Phân tích PERT xấp xỉ chuẩn + mô phỏng Monte Carlo (PERT-Beta)."""
    if not tasks:
        return PERTResult([], 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, [], [])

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
    if len(topo) != len(tasks):
        raise ValueError("PERT graph must be a DAG.")

    # Đường găng giải tích theo kỳ vọng
    es = {tid: 0.0 for tid in topo}
    for u in topo:
        for v in succs[u]:
            es[v] = max(es[v], es[u] + tmap[u].mean)
    ef = {tid: es[tid] + tmap[tid].mean for tid in topo}
    mu_cp = max(ef.values())

    cur = max(topo, key=lambda tid: ef[tid])
    cp = [cur]
    while preds[cur]:
        nxt = next((p for p in preds[cur] if abs(ef[p] - es[cur]) <= 1e-9), None)
        if nxt is None:
            break
        cp.append(nxt)
        cur = nxt
    cp.reverse()

    std_cp = math.sqrt(sum(tmap[tid].variance for tid in cp))
    prob_norm = _normal_cdf((deadline - mu_cp) / std_cp) if std_cp > 1e-12 else (1.0 if mu_cp <= deadline else 0.0)

    # Mô phỏng Monte Carlo với phân phối PERT-Beta (lambda = 4)
    rng = np.random.default_rng(seed)
    idx = {tid: i for i, tid in enumerate(topo)}
    n = len(topo)
    durs = np.zeros((n_samples, n), dtype=np.float64)
    for i, tid in enumerate(topo):
        t = tmap[tid]
        span = t.pessimistic - t.optimistic
        if span <= 1e-12:
            durs[:, i] = t.optimistic
        else:
            alpha = 1.0 + 4.0 * (t.most_likely - t.optimistic) / span
            beta = 1.0 + 4.0 * (t.pessimistic - t.most_likely) / span
            durs[:, i] = t.optimistic + rng.beta(alpha, beta, size=n_samples) * span

    ef_mat = np.zeros((n_samples, n), dtype=np.float64)
    for i, tid in enumerate(topo):
        if not preds[tid]:
            ef_mat[:, i] = durs[:, i]
        else:
            p_idx = [idx[p] for p in preds[tid]]
            ef_mat[:, i] = np.max(ef_mat[:, p_idx], axis=1) + durs[:, i]

    makespans = np.max(ef_mat, axis=1)
    counts, bin_edges = np.histogram(makespans, bins=20)
    return PERTResult(
        critical_path=cp,
        analytical_mean=float(mu_cp),
        analytical_std=float(std_cp),
        analytical_prob=float(prob_norm),
        mc_mean=float(np.mean(makespans)),
        mc_std=float(np.std(makespans, ddof=1)),
        mc_p90=float(np.percentile(makespans, 90)),
        mc_p95=float(np.percentile(makespans, 95)),
        mc_prob=float(np.mean(makespans <= deadline)),
        histogram_bins=[float(x) for x in bin_edges],
        histogram_counts=[int(x) for x in counts],
    )


@dataclass(frozen=True)
class StochasticPolicyMetrics:
    policy: str
    mean_makespan: float
    std_makespan: float
    p95_makespan: float
    on_time_prob: float


def evaluate_stochastic_rcpsp(
    pert_tasks: List[PERTTask],
    demands: Dict[str, Tuple[int, ...]],
    edges: List[Tuple[str, str]],
    capacities: Tuple[int, ...],
    deadline: int,
    n_scenarios: int = 300,
    seed: int = 2026,
) -> List[StochasticPolicyMetrics]:
    """Hướng mở rộng: Đánh giá và so sánh các chính sách lập lịch RCPSP ngẫu nhiên bằng mô phỏng."""
    rng = np.random.default_rng(seed)
    scenarios: List[List[RCPSPTask]] = []
    for _ in range(n_scenarios):
        sc_tasks: List[RCPSPTask] = []
        for t in pert_tasks:
            span = t.pessimistic - t.optimistic
            if span <= 1e-12:
                d = int(round(t.optimistic))
            else:
                alpha = 1.0 + 4.0 * (t.most_likely - t.optimistic) / span
                beta = 1.0 + 4.0 * (t.pessimistic - t.most_likely) / span
                d = max(1, int(round(t.optimistic + float(rng.beta(alpha, beta)) * span)))
            sc_tasks.append(RCPSPTask(t.id, d, demands[t.id]))
        scenarios.append(sc_tasks)

    policies: List[Literal["LFT", "EST", "MTS"]] = ["LFT", "EST", "MTS"]
    report: List[StochasticPolicyMetrics] = []
    for pol in policies:
        ms_list = [
            solve_sgs(sc, edges, capacities, rule=pol, scheme="serial", use_fbi=True)[1]
            for sc in scenarios
        ]
        arr = np.array(ms_list, dtype=np.float64)
        report.append(
            StochasticPolicyMetrics(
                policy=pol,
                mean_makespan=float(np.mean(arr)),
                std_makespan=float(np.std(arr, ddof=1)),
                p95_makespan=float(np.percentile(arr, 95)),
                on_time_prob=float(np.mean(arr <= deadline)),
            )
        )
    return report
