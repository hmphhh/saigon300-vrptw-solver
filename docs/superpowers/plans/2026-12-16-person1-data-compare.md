# Person 1 (Stage 2: Data Loader, Evaluator & Paper Comparison) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Person 1's modules (`src/loader.py`, `src/evaluator.py`, `src/compare.py`) on branch `feat/data-compare` and verify them against all 56 Saigon 300 instances and reference BIH outputs without modifying Person 2's `src/bih.py` or frozen Stage 1 contracts.

**Architecture:** Three focused modules under `src/`: `loader.py` parses `instances/HCMC_*.txt` and directed `matrices/*.csv` (converting OSRM seconds to minutes), `evaluator.py` checks VRPTW route and solution constraints and computes lexicographic metrics, and `compare.py` runs a solver across instances and writes per-instance and per-family comparison CSVs against the paper's Tables 6–7. `compare.py` exposes an internal `compare_with_solver(...)` helper so the comparison pipeline can be tested end-to-end immediately before `src/bih.py` merges.

**Tech Stack:** Python 3.10+, `numpy`, `pandas`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-16-saigon300-bih-design.md`

## Global Constraints

- Repository root: `/run/media/nhgiakkk/New Volume/HUST/20261/SOICT 2026/saigon300-vrptw-solver`, working branch `feat/data-compare`.
- Owned files only: `src/loader.py`, `src/evaluator.py`, `src/compare.py`, `tests/test_loader_evaluator.py`, `tests/test_compare.py`. Do NOT edit `src/models.py`, `src/__init__.py`, `src/bih.py`, or `tests/test_contract.py`.
- All Stage 1 contract signatures tested by `tests/test_contract.py` MUST stay intact (exact parameter names for `load_instance`, `check_route`, `evaluate_solution`, `run_comparison`).
- Directed routing costs: `Distance_Matrix_*.csv` is in meters; `Time_Matrix_*.csv` is in seconds and must be divided by `60.0` to minutes; matrices are asymmetric (`d[i, j] != d[j, i]`).
- Floating-point constraint tolerance: `1e-9` for capacity (`load > capacity + 1e-9`), customer due date (`start_service > due + 1e-9`), and depot return (`finish > depot.due + 1e-9`).

## Review Focus

- **UTF-8 BOM in reference CSVs:** `results/tables/BIH_summary_56_instances.csv` and `BIH_summary_by_family.csv` start with `\ufeff`; reading without `utf-8-sig` breaks column lookup on `instance`/`family` — pinned in Task 3.
- **Asymmetric direction & seconds-to-minutes conversion:** Loading a transposed matrix or forgetting `/ 60.0` silently corrupts feasibility and travel times — pinned in Task 1 against raw CSV entries (`8007.0` vs `7609.2` m, `658.3 / 60.0` min).
- **Non-finite or invalid route inputs:** Empty/short routes, missing depot endpoints, out-of-range node IDs, or `NaN`/`inf` arc costs must return `RouteMetrics(feasible=False, ...)` instead of crashing — pinned in Task 2.
- **Exact parity with paper evaluator across all 56 instances:** Subtle differences in waiting time, depot `ready`, or tolerance would cause false diffs against Tables 6–7 — pinned in Task 2 by re-evaluating all 56 `results/routes_json/*_BIH.json` files against `BIH_summary_56_instances.csv`.
- **Stage 1 signature & `compare.py` isolation before `bih.py` merges:** `compare.py` must keep `run_comparison(repo_root, output_dir, limit)` exact while still being testable with an injected solver before Person 2 merges — pinned in Task 3 and full `pytest` run.

---

### Task 1: Dataset & Asymmetric Matrix Loader (`src/loader.py`)

**Files:**
- Modify: `src/loader.py`
- Create: `tests/test_loader_evaluator.py`

**Interfaces:**
- Consumes: `src.models.Customer`, `src.models.Instance`
- Produces:
  - `family_of_instance(instance_name: str) -> str`
  - `matrix_group_for_family(family: str) -> str`
  - `load_instance(name: str, repo_root: Path | None = None) -> Instance`
  - `load_all_instances(repo_root: Path | None = None) -> dict[str, Instance]`

- [ ] **Step 1: Write failing loader tests in `tests/test_loader_evaluator.py`**

```python
from pathlib import Path
import numpy as np
import pytest
from src.loader import (
    family_of_instance,
    load_all_instances,
    load_instance,
    matrix_group_for_family,
)

def test_family_and_matrix_group_mapping() -> None:
    assert family_of_instance("HCMC_C101") == "C1"
    assert family_of_instance("HCMC_C208") == "C2"
    assert family_of_instance("HCMC_R112") == "R1"
    assert family_of_instance("HCMC_R211") == "R2"
    assert family_of_instance("HCMC_RC108") == "RC1"
    assert family_of_instance("HCMC_RC208") == "RC2"
    with pytest.raises(ValueError):
        family_of_instance("UNKNOWN_999")

    assert matrix_group_for_family("C1") == "C1"
    assert matrix_group_for_family("C2") == "C2"
    assert matrix_group_for_family("R1") == "R"
    assert matrix_group_for_family("R2") == "R"
    assert matrix_group_for_family("RC1") == "RC"
    assert matrix_group_for_family("RC2") == "RC"
    with pytest.raises(ValueError):
        matrix_group_for_family("X1")

def test_load_single_instance_c101_values_and_asymmetry() -> None:
    inst = load_instance("HCMC_C101")
    assert inst.name == "HCMC_C101"
    assert inst.family == "C1"
    assert inst.capacity == 30000.0
    assert inst.max_vehicles == 100
    assert len(inst.customers) == 301
    assert inst.customers[0].due == 137.0
    assert inst.customers[1].demand == 2000.0
    assert inst.distance_m.shape == (301, 301)
    assert inst.time_min.shape == (301, 301)
    assert inst.distance_m[0, 1] == pytest.approx(8007.0)
    assert inst.distance_m[1, 0] == pytest.approx(7609.2)
    assert inst.time_min[0, 1] == pytest.approx(658.3 / 60.0)
    assert inst.time_min[1, 0] == pytest.approx(689.1 / 60.0)

def test_load_missing_instance_and_bad_matrix_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_instance("HCMC_C199")
    # Also construct a temp repo with a NaN matrix entry and assert ValueError
```

- [ ] **Step 2: Run loader tests to verify RED**

Run: `python3 -m pytest tests/test_loader_evaluator.py -v`
Expected: FAIL with `NotImplementedError` on `family_of_instance` / `load_instance`.

- [ ] **Step 3: Implement `family_of_instance`, `matrix_group_for_family`, `load_instance`, `load_all_instances` in `src/loader.py`**

Implement helper `_read_matrix(path: Path) -> np.ndarray` (reads CSV with `pd.read_csv(path, index_col=0)`, validates shape `(301, 301)` and all finite, raises `ValueError` otherwise) and `_parse_instance_txt(path: Path)` (parses `NUMBER`/`CAPACITY` and 301 `Customer` rows `0..300`, validates contiguous IDs `0..300`). In `load_all_instances`, cache the 4 matrix pairs (`C1, C2, R, RC`) once, divide `Time_Matrix_*.csv` by `60.0`, load all 56 `HCMC_*.txt` sorted by name, and raise `ValueError` if count != 56. Also add a test `test_load_all_56_instances` verifying `len(instances) == 56` and exact family counts `{C1:9, C2:8, R1:12, R2:11, RC1:8, RC2:8}`.

- [ ] **Step 4: Run loader tests + full suite to verify GREEN**

Run: `python3 -m pytest -v`
Expected: PASS (all contract + loader tests green, 0 failures).

- [ ] **Step 5: Commit Task 1**

```bash
git add src/loader.py tests/test_loader_evaluator.py
git commit -m "feat: implement Saigon 300 instance and asymmetric matrix loader"
```

---

### Task 2: Route & Solution Evaluator (`src/evaluator.py`)

**Files:**
- Modify: `src/evaluator.py`
- Modify: `tests/test_loader_evaluator.py`

**Interfaces:**
- Consumes: `src.models.Instance`, `src.models.RouteMetrics`, `src.models.SolutionMetrics`, `src.loader.load_all_instances`
- Produces:
  - `check_route(instance: Instance, route: Sequence[int]) -> RouteMetrics`
  - `evaluate_solution(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics`
  - `objective_key(metrics: SolutionMetrics) -> tuple[int, float, float]` (already implemented)

- [ ] **Step 1: Write failing evaluator tests in `tests/test_loader_evaluator.py`**

Add unit tests on a small synthetic asymmetric `Instance` plus a full 56-instance parity test:
- `test_check_route_valid_with_waiting`: verifies early arrival waits until `ready`, asymmetric `distance_m` and `time_min` sums, `load`, `finish_time_min`, and `feasible=True`.
- `test_check_route_rejects_invalid_cases`: tests (a) route not starting/ending at `0` or len `< 2`, (b) unknown node ID, (c) `NaN`/`inf` arc cost, (d) load `> capacity + 1e-9`, (e) `start_service > due + 1e-9`, (f) return to depot `> depot.due + 1e-9`.
- `test_evaluate_solution_detects_coverage_and_vehicle_errors`: tests missing customer, duplicate customer, extra node, and `len(routes) > max_vehicles`.
- `test_evaluate_solution_matches_all_56_paper_reference_jsons`: loads all 56 instances and all 56 `results/routes_json/*_BIH.json` route lists, evaluates each via `evaluate_solution`, and asserts exact `feasible is True`, exact `vehicles`, `distance_km` within `1e-4`, and `travel_time_min` within `1e-4` against `results/tables/BIH_summary_56_instances.csv`.

- [ ] **Step 2: Run evaluator tests to verify RED**

Run: `python3 -m pytest tests/test_loader_evaluator.py -k "check_route or evaluate_solution" -v`
Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `check_route` and `evaluate_solution` in `src/evaluator.py`**

- `check_route(instance, route)`: verify `len(route) >= 2`, `route[0] == 0`, `route[-1] == 0`; start at `current_time = max(0.0, depot.ready)`; for each arc `(prev, node)` verify `node in instance.customers` and finite `distance_m[prev, node]` / `time_min[prev, node]`; accumulate distance/travel_time; compute `arrival = current_time + arc_time`, `start = max(arrival, customer.ready)`; reject if `start > customer.due + 1e-9`; for `node != 0`, accumulate `load` and reject if `load > instance.capacity + 1e-9`; advance `current_time = start + customer.service`; after loop reject if `current_time > depot.due + 1e-9`. Return `RouteMetrics`.
- `evaluate_solution(instance, routes)`: check each route with `check_route`; verify all expected customer IDs (`set(instance.customers) - {0}`) are served exactly once (no missing, duplicate, or extra IDs) and `len(routes) <= instance.max_vehicles`; aggregate `distance_km = sum(distance_m) / 1000.0`, `travel_time_min`, and collect all errors into `SolutionMetrics`.

- [ ] **Step 4: Run full test suite to verify GREEN**

Run: `python3 -m pytest -v`
Expected: PASS including 56/56 exact match against `results/routes_json/*_BIH.json` and `BIH_summary_56_instances.csv`.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/evaluator.py tests/test_loader_evaluator.py
git commit -m "feat: implement VRPTW route checker and solution evaluator verified on 56 instances"
```

---

### Task 3: 56-Instance Comparison Runner (`src/compare.py`)

**Files:**
- Modify: `src/compare.py`
- Create: `tests/test_compare.py`

**Interfaces:**
- Consumes: `src.loader.load_all_instances`, `src.evaluator.evaluate_solution`, `src.bih.solve_bih`
- Produces:
  - `compare_with_solver(solver, repo_root: Path | None = None, output_dir: Path | None = None, limit: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `run_comparison(repo_root: Path | None = None, output_dir: Path | None = None, limit: int = 0) -> None` (exact Stage 1 signature)
  - `main(argv: Sequence[str] | None = None) -> int`

- [ ] **Step 1: Write failing comparison tests in `tests/test_compare.py`**

Write tests using `tmp_path` as `output_dir`:
- `test_compare_with_reference_routes_matches_paper`: inject a tiny test solver that returns the pre-saved routes from `results/routes_json/{inst.name}_BIH.json`, call `compare_with_solver(solver, output_dir=tmp_path, limit=3)`, and assert:
  - `comparison_56_instances.csv` and `comparison_by_family.csv` exist with expected columns (no `\ufeff` BOM leakage in column names),
  - all 3 rows have `delta_vehicles == 0`, `abs(delta_distance_km) < 1e-4`, `abs(delta_travel_time_min) < 1e-4`, and `status == "MATCH"`,
  - `comparison_by_family.csv` contains an `OVERALL` summary row.
- `test_compare_flags_diff_when_solution_differs`: inject a solver returning single-customer routes `[[0, c, 0] for c in range(1, 301)]` with `limit=1`, and assert `delta_vehicles != 0` and `status == "DIFF"`.
- `test_run_comparison_delegates_to_solve_bih`: verify `run_comparison(limit=1, output_dir=tmp_path)` calls `src.bih.solve_bih` (currently raises `NotImplementedError` until Person 2 merges).

- [ ] **Step 2: Run comparison tests to verify RED**

Run: `python3 -m pytest tests/test_compare.py -v`
Expected: FAIL (`ImportError` on `compare_with_solver` / `NotImplementedError`).

- [ ] **Step 3: Implement `compare_with_solver`, `run_comparison`, and `main` in `src/compare.py`**

- Read `results/tables/BIH_summary_56_instances.csv` and `results/tables/BIH_summary_by_family.csv` with `encoding="utf-8-sig"`.
- Order instances by family (`C1, C2, R1, R2, RC1, RC2`) then numeric suffix (matching the paper's table order); apply `limit > 0` if set.
- For each instance, time `solver(inst)`, evaluate via `evaluate_solution(inst, routes)`, compute `delta_vehicles`, `delta_distance_km`, `delta_travel_time_min`, and mark `status = "MATCH"` iff `our_feasible == paper_feasible and delta_vehicles == 0 and abs(delta_distance_km) <= 1e-3 and abs(delta_travel_time_min) <= 1e-3`, else `"DIFF"`.
- Aggregate `comparison_by_family.csv` over families present plus an `OVERALL` row comparing our averages to the paper's averages (when `limit == 0`, paper overall equals `20.23` vehicles, `1663.04` km, `2332.84` min).
- Print a compact summary table to stdout and write both CSVs to `output_dir` (default `repo_root / "output"`).
- Implement `main(argv=None)` with `argparse` flags `--repo-root`, `--output`, `--limit`.

- [ ] **Step 4: Run full test suite to verify GREEN**

Run: `python3 -m pytest -v`
Expected: PASS across `tests/test_contract.py`, `tests/test_loader_evaluator.py`, and `tests/test_compare.py` (0 failures).

- [ ] **Step 5: Commit Task 3**

```bash
git add src/compare.py tests/test_compare.py
git commit -m "feat: implement 56-instance BIH comparison runner against paper tables"
```
