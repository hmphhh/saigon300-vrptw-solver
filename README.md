# Saigon 300 VRPTW Solver

Clean team implementation reproducing the Best Insertion Heuristic (BIH) baseline on the **Saigon 300** benchmark and preparing a shared evaluation framework for future VRPTW algorithms.

## Dataset Credit

Dataset instances (`instances/`), directed asymmetric OSRM matrices (`matrices/`), and BIH reference outputs (`results/tables/`, `results/routes_json/`) are sourced from the official Saigon 300 benchmark repository:
- **Repository:** [ltlong-SGU/Saigon300-VRPTW](https://github.com/ltlong-SGU/Saigon300-VRPTW)
- **Paper:** Tan-Long Le, Tan-Quoc Phan, and Phan-Thuan Do, *Construction and Verification of a Semi-Synthetic VRPTW Benchmark with Directed Road-Network Costs in Ho Chi Minh City* (CC BY 4.0 for dataset; MIT License for code).

## Project Structure

```text
saigon300-vrptw-solver/
├── docs/superpowers/specs/   # Stage 1 design spec & team contract
├── instances/                # 56 HCMC_*.txt VRPTW instances (300 customers + depot)
├── matrices/                 # 8 directed 301x301 OSRM distance (m) & time (s) matrices
├── results/                  # Paper BIH reference tables & JSON routes for verification
├── src/                      # Team implementation
│   ├── models.py             # Shared frozen dataclasses (Customer, Instance, metrics)
│   ├── loader.py             # Person 1: instance & matrix loader (time_sec / 60)
│   ├── evaluator.py          # Person 1: route/solution checker & objective_key
│   ├── bih.py                # Person 2: deterministic 4-policy BIH
│   └── compare.py            # Person 1: 56-instance runner & comparison vs paper Tables 6-7
└── tests/
    └── test_contract.py      # Stage 1 shared interface contract tests
```

## Quick Start

```bash
pip install -r requirements.txt
python3 -m pytest -v
python3 -m src.compare
```

## BIH Verification Results (vs. Paper Tables 6–7)

All **56/56** Saigon 300 instances are feasible and match the paper's published BIH baseline with **0 difference** across vehicles, distance, and travel time:

| Family | Instances | Feasible | Matched | Vehicles (Ours / Paper) | Distance km (Ours / Paper) | Travel Time min (Ours / Paper) |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 9 | 9/9 | 9/9 | 34.44 / 34.44 | 1,692.28 / 1,692.28 | 2,295.48 / 2,295.48 |
| C2 | 8 | 8/8 | 8/8 | 10.38 / 10.38 | 1,244.24 / 1,244.24 | 1,871.45 / 1,871.45 |
| R1 | 12 | 12/12 | 12/12 | 30.58 / 30.58 | 2,174.24 / 2,174.24 | 2,968.85 / 2,968.85 |
| R2 | 11 | 11/11 | 11/11 | 6.36 / 6.36 | 1,514.75 / 1,514.75 | 2,207.86 / 2,207.86 |
| RC1 | 8 | 8/8 | 8/8 | 30.00 / 30.00 | 1,791.89 / 1,791.89 | 2,454.81 / 2,454.81 |
| RC2 | 8 | 8/8 | 8/8 | 7.88 / 7.88 | 1,357.17 / 1,357.17 | 1,932.15 / 1,932.15 |
| **OVERALL** | **56** | **56/56** | **56/56** | **20.23 / 20.23** | **1,663.04 / 1,663.04** | **2,332.84 / 2,332.84** |

- Per-instance comparison: [`output/comparison_56_instances.csv`](output/comparison_56_instances.csv)
- Per-family summary: [`output/comparison_by_family.csv`](output/comparison_by_family.csv)

## Branches

- `main`: Shared Stage 1 contract & verified merges.
- `feat/data-compare`: Person 1 (`src/loader.py`, `src/evaluator.py`, `src/compare.py`).
- `feat/bih`: Person 2 (`src/bih.py`, `tests/test_bih.py`).
