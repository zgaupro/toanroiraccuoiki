from __future__ import annotations

import pytest
from projectcpm.core.pert import PERTTask, analyze_pert, evaluate_stochastic_rcpsp


def test_t4_pert_merge_bias_jensen() -> None:
    """T4: Kiểm chứng bất đẳng thức E[max] >= max E trên mạng 3 nhánh song song."""
    tasks = [
        PERTTask("B1", 2, 5, 14),
        PERTTask("B2", 2, 5, 14),
        PERTTask("B3", 2, 5, 14),
        PERTTask("END", 1, 1, 1),
    ]
    edges = [("B1", "END"), ("B2", "END"), ("B3", "END")]
    res = analyze_pert(tasks, edges, deadline=7.0, n_samples=10_000, seed=2026)

    assert res.analytical_mean == pytest.approx(7.0)
    assert res.analytical_prob == pytest.approx(0.5)
    assert res.mc_mean > res.analytical_mean + 1.0  # PERT giải tích lạc quan rõ rệt
    assert res.mc_prob < res.analytical_prob


def test_extension_stochastic_rcpsp_policies() -> None:
    """Hướng mở rộng: Chạy so sánh 3 chính sách LFT, EST, MTS có seed tái lập."""
    tasks = [
        PERTTask("J1", 1, 2, 4),
        PERTTask("J2", 1, 1, 3),
        PERTTask("J3", 1, 2, 5),
        PERTTask("J4", 1, 2, 4),
    ]
    demands = {"J1": (2,), "J2": (2,), "J3": (3,), "J4": (2,)}
    edges = [("J2", "J3"), ("J3", "J4")]

    r1 = evaluate_stochastic_rcpsp(tasks, demands, edges, (4,), deadline=7, n_scenarios=100, seed=2026)
    r2 = evaluate_stochastic_rcpsp(tasks, demands, edges, (4,), deadline=7, n_scenarios=100, seed=2026)
    assert len(r1) == 3
    assert r1 == r2  # Đảm bảo tính tái lập 100% (R4)
