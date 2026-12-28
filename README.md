# toanroiraccuoikiprojectcpm/
├── .github/workflows/ci.yml        # R9: CI tự động (pytest, coverage >=85%, mypy, Lean 4)
├── lean/
│   └── CriticalPath.lean           # M6: Hình thức hóa T1 & T2 bằng Lean 4 (không sorry)
├── src/projectcpm/
│   ├── core/
│   │   ├── models.py               # Cấu trúc dữ liệu Task, Constraint, Progress
│   │   ├── cpm.py                  # TV1: T1, T5, F1, F2, F5, F7
│   │   ├── crashing.py             # TV2: T6 (Fulkerson)
│   │   ├── rcpsp.py                # TV2: T7 (SGS, FBI)
│   │   └── pert.py                 # TV3: T4 (PERT, Monte Carlo, RCPSP ngẫu nhiên)
│   └── api/                        # TV3: FastAPI REST API (R2)
├── frontend/                       # TV3: React + Gantt UI (R2)
├── tests/
│   └── test_cpm.py                 # TV1: Unit test, Hypothesis (R3), đối chứng NetworkX (N2)
├── pyproject.toml                  # Khai báo phụ thuộc có phiên bản (R4)
└── README.md                       # Hướng dẫn cài đặt & tái lập (R4)