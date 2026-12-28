from __future__ import annotations

import random
import time
from typing import List, Tuple

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from projectcpm.core.cpm import (
    EPS,
    recalculate_with_progress,
    solve_cpm,
    solve_cpm_dag,
    solve_cpm_general,
)
from projectcpm.core.models import (
    Constraint,
    RelationType,
    Task,
    TaskProgress,
    TaskStatus,
)


def _sample_10_tasks() -> Tuple[List[Task], List[Constraint]]:
    tasks = [
        Task("A", 3), Task("B", 4), Task("C", 2), Task("D", 6), Task("E", 5),
        Task("F", 3), Task("G", 4), Task("H", 3), Task("I", 2), Task("J", 2),
    ]
    constraints = [
        Constraint("A", "B"), Constraint("A", "C"),
        Constraint("B", "D"), Constraint("B", "F"),
        Constraint("C", "E"),
        Constraint("D", "G"), Constraint("F", "G"), Constraint("E", "G"),
        Constraint("G", "H"), Constraint("G", "I"),
        Constraint("H", "J"), Constraint("I", "J"),
    ]
    return tasks, constraints


def test_n2_hand_calculated_10_tasks() -> None:
    """N2: Kiểm chứng kết quả CPM trùng khớp tính tay trên dự án mẫu 10 công việc."""
    tasks, constraints = _sample_10_tasks()
    res = solve_cpm(tasks, constraints)
    res_bf = solve_cpm_general(tasks, constraints)

    assert res.feasible and res_bf.feasible
    assert res.makespan == pytest.approx(22.0)
    assert res_bf.makespan == pytest.approx(22.0)
    assert res.critical_tasks == ["A", "B", "D", "G", "H", "J"]

    expected_slack = {
        "A": 0, "B": 0, "C": 3, "D": 0, "E": 3,
        "F": 3, "G": 0, "H": 0, "I": 1, "J": 0,
    }
    for tid, slk in expected_slack.items():
        assert res.schedules[tid].slack == pytest.approx(slk)
        assert res_bf.schedules[tid].es == pytest.approx(res.schedules[tid].es)
        assert res_bf.schedules[tid].ls == pytest.approx(res.schedules[tid].ls)


def test_n2_1000_random_dags_against_networkx() -> None:
    """N2: Đối chứng trên 1000 DAG ngẫu nhiên (seed cố định) với NetworkX."""
    rng = random.Random(2026)
    for _ in range(1000):
        n = rng.randint(1, 35)
        tasks = [Task(f"T{i}", float(rng.randint(0, 20))) for i in range(n)]
        constraints: List[Constraint] = []

        g_nx = nx.DiGraph()
        g_nx.add_node("__S__")
        g_nx.add_node("__T__")
        for t in tasks:
            g_nx.add_edge("__S__", t.id, weight=0.0)
            g_nx.add_edge(t.id, "__T__", weight=t.duration)

        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.25:
                    constraints.append(Constraint(f"T{i}", f"T{j}", RelationType.FS, 0.0))
                    g_nx.add_edge(f"T{i}", f"T{j}", weight=tasks[i].duration)

        res = solve_cpm_dag(tasks, constraints)
        nx_makespan = nx.dag_longest_path_length(g_nx, weight="weight")
        assert res.feasible
        assert res.makespan == pytest.approx(nx_makespan)


def test_f1_detect_directed_cycle() -> None:
    """F1: Phát hiện quan hệ vòng tròn trên đồ thị không có max-lag."""
    tasks = [Task("A", 2), Task("B", 3), Task("C", 4)]
    constraints = [Constraint("A", "B"), Constraint("B", "C"), Constraint("C", "A")]
    res = solve_cpm(tasks, constraints)
    assert not res.feasible
    assert res.conflict_cycle is not None
    assert res.conflict_cycle[0] == res.conflict_cycle[-1]


def test_f7_max_lag_feasible_and_conflict_cycle() -> None:
    """T5 & F7: Ràng buộc độ trễ tối đa hợp lệ và phát hiện chu trình mâu thuẫn."""
    tasks, constraints = _sample_10_tasks()
    # Hợp lệ: G bắt đầu trong vòng <= 12 ngày sau khi A kết thúc (ES_G = 13 <= EF_A + 12 = 15)
    ok_res = solve_cpm(tasks, constraints + [Constraint("A", "G", RelationType.FS, 12.0, is_max=True)])
    assert ok_res.feasible
    assert ok_res.makespan == pytest.approx(22.0)

    # Mâu thuẫn: G phải bắt đầu trong vòng <= 4 ngày sau khi A kết thúc (13 > 7)
    bad_res = solve_cpm(tasks, constraints + [Constraint("A", "G", RelationType.FS, 4.0, is_max=True)])
    assert not bad_res.feasible
    assert bad_res.conflict_cycle is not None
    assert "A" in bad_res.conflict_cycle and "G" in bad_res.conflict_cycle


def test_f5_recalculate_with_actual_progress() -> None:
    """F5: Cập nhật tiến độ thực tế làm thay đổi đường găng."""
    tasks, constraints = _sample_10_tasks()
    # Giả sử tại ngày 8: A xong đúng hạn (0..3), B xong (3..7), C bị trễ nặng đang làm còn 6 ngày (xong ở ngày 14)
    progress = [
        TaskProgress("A", TaskStatus.COMPLETED, actual_start=0.0, actual_finish=3.0),
        TaskProgress("B", TaskStatus.COMPLETED, actual_start=3.0, actual_finish=7.0),
        TaskProgress("C", TaskStatus.IN_PROGRESS, actual_start=3.0, remaining_duration=6.0),
    ]
    res = recalculate_with_progress(tasks, constraints, progress, status_date=8.0)
    assert res.feasible
    # Nhánh C (xong ngày 14) -> E (14..19) -> G (19..23) -> H (23..26) -> J (26..28) trở thành đường găng mới!
    assert res.makespan == pytest.approx(28.0)
    assert "C" in res.critical_tasks and "E" in res.critical_tasks


# --- R3: Property-Based Testing (Hypothesis) cho các bất biến toán học M2 ---
@st.composite
def random_dag_strategy(draw: st.DrawFn) -> Tuple[List[Task], List[Constraint]]:
    n = draw(st.integers(min_value=1, max_value=15))
    durations = draw(st.lists(st.integers(min_value=0, max_value=30), min_size=n, max_size=n))
    tasks = [Task(f"J{i}", float(durations[i])) for i in range(n)]
    constraints: List[Constraint] = []
    for i in range(n):
        for j in range(i + 1, n):
            if draw(st.booleans()):
                constraints.append(Constraint(f"J{i}", f"J{j}", RelationType.FS, 0.0))
    return tasks, constraints


@given(random_dag_strategy())
@settings(max_examples=200)
def test_r3_mathematical_invariants_cpm(data: Tuple[List[Task], List[Constraint]]) -> None:
    """Kiểm thử thuộc tính cho mọi bất biến đã chứng minh ở T1, T2."""
    tasks, constraints = data
    res = solve_cpm_dag(tasks, constraints)
    assert res.feasible

    # 1. Dự trữ không âm và ES <= LS, EF <= LF <= T với mọi công việc
    for s in res.schedules.values():
        assert s.es >= -EPS
        assert s.slack >= -EPS
        assert s.es <= s.ls + EPS
        assert s.ef <= res.makespan + EPS
        assert s.lf <= res.makespan + EPS

    # 2. Mọi ràng buộc tiên quyết được thỏa bởi cả lịch sớm (ES) lẫn lịch muộn (LS)
    for c in constraints:
        su = res.schedules[c.src]
        sv = res.schedules[c.dst]
        assert sv.es >= su.ef - EPS
        assert sv.ls >= su.lf - EPS

    # 3. T2: Luôn tồn tại ít nhất một công việc găng và một đường găng độ dài đúng bằng T
    assert len(res.critical_tasks) >= 1
    assert any(abs(s.ef - res.makespan) <= EPS and s.is_critical for s in res.schedules.values())

    # 4. Nhất quán giữa Kahn+DP (T1) và Bellman-Ford (T5)
    res_bf = solve_cpm_general(tasks, constraints)
    assert res_bf.feasible
    assert abs(res_bf.makespan - res.makespan) <= EPS


def test_n3_performance_20k_tasks_under_1s() -> None:
    """N3: Dự án 20.000 công việc tính lại dưới 1 giây."""
    rng = random.Random(42)
    n = 20_000
    tasks = [Task(f"T{i}", float(rng.randint(1, 20))) for i in range(n)]
    constraints = [
        Constraint(f"T{i}", f"T{rng.randint(i + 1, min(n - 1, i + 200))}")
        for i in range(n - 1)
        for _ in range(3)
    ]
    t0 = time.perf_counter()
    res = solve_cpm_dag(tasks, constraints)
    dt = time.perf_counter() - t0
    assert res.feasible
    assert dt < 1.0, f"Too slow: {dt:.3f}s"
