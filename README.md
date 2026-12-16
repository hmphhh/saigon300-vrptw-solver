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
```

## Branches

- `main`: Shared Stage 1 contract & verified merges.
- `feat/data-compare`: Person 1 (`src/loader.py`, `src/evaluator.py`, `src/compare.py`).
- `feat/bih`: Person 2 (`src/bih.py`, `tests/test_bih.py`).
