# Saigon 300 BIH Reproduction — Stage 1 Design & Team Contract

**Date:** 2026-12-16
**Approach:** Approach A — Clean Python re-implementation of the paper's Best Insertion Heuristic (BIH) in `src/` and automated comparison against the paper's published Tables 6–7 (`results/tables/BIH_summary_56_instances.csv` and `results/tables/BIH_summary_by_family.csv`).

## 1. Goal & Non-Goals

- **Goal:** Faithfully re-implement the Saigon 300 VRPTW loader, route evaluator, deterministic BIH algorithm (Paper Sections 2.1, 4.2–4.3), and 56-instance comparison pipeline so our team reproduces and verifies the paper's baseline answers (`56/56` feasible, avg `20.23` vehicles, `1,663.04` km, `2,332.84` min).
- **Non-Goals (for now):** OR-Tools re-implementation (Section 4.5), new metaheuristics (planned for next phase using the same `loader.py` + `evaluator.py`), or modifying the authors' existing `code/` folder.

## 2. Approaches Considered

- **Approach A (Chosen):** Clean modular Python package in `src/` (`models.py`, `loader.py`, `evaluator.py`, `bih.py`, `compare.py`) split cleanly between 2 teammates. Fast (~2 min for all 56 instances), deterministic exact match against paper Tables 6–7, ready to swap in new solvers later.
- **Approach B (Deferred):** Approach A + independent OR-Tools re-implementation (~84 min at 90s/instance, hardware-dependent results).
- **Approach C (Rejected):** Only patching paths in `code/run_bih_saigon300.py` — does not fulfill self-implementation requirement.

## 3. Team Split & File Ownership

| Role | Branch | Owned Files | Responsibility |
|---|---|---|---|
| **Person 1** | `feat/data-compare` | `src/loader.py`, `src/evaluator.py`, `src/compare.py`, `tests/test_loader_evaluator.py` | Load 56 instances + 8 asymmetric OSRM matrices (`time_min = time_sec / 60.0`); implement route/solution feasibility & metrics; verify evaluator against `results/routes_json/*.json`; run all 56 instances and generate comparison tables vs paper. |
| **Person 2** | `feat/bih` | `src/bih.py`, `tests/test_bih.py` | Implement deterministic 4-policy BIH (`earliest_due`, `farthest`, `largest_demand`, `earliest_ready`), directed insertion cost + tie-breaking, route construction, and lexicographic best-policy selection; unit test on synthetic small instances before merge. |
| **Shared (Frozen in Stage 1)** | `main` | `src/models.py`, `src/__init__.py`, `tests/test_contract.py` | Shared immutable dataclasses and function contracts. Do not break signatures without both teammates agreeing. |

## 4. Shared Data & Function Contract

### Data Models (`src/models.py`)
- `Customer(customer_id, x_utm, y_utm, lat, lon, demand, ready, due, service)`
- `Instance(name, family, capacity, max_vehicles, customers, distance_m, time_min)`
  - `customers`: `dict[int, Customer]` with keys `0..N-1` (`0` = depot; `N = 301` for Saigon 300).
  - `distance_m`: asymmetric `np.ndarray` shape `(N, N)` in **meters**.
  - `time_min`: asymmetric `np.ndarray` shape `(N, N)` in **minutes** (`Time_Matrix_*.csv / 60.0`).
- `Route`: `list[int]` of the form `[0, c1, c2, ..., ck, 0]`.
- `RouteMetrics(feasible, distance_m, travel_time_min, load, finish_time_min, errors=())`
- `SolutionMetrics(feasible, vehicles, distance_km, travel_time_min, served_customers, expected_customers, errors=())`

### Module Interfaces
- `src/loader.py`:
  - `family_of_instance(instance_name: str) -> str`
  - `matrix_group_for_family(family: str) -> str` (`C1->C1`, `C2->C2`, `R1/R2->R`, `RC1/RC2->RC`)
  - `load_instance(name: str, repo_root: Path | None = None) -> Instance`
  - `load_all_instances(repo_root: Path | None = None) -> dict[str, Instance]`
- `src/evaluator.py`:
  - `check_route(instance: Instance, route: Sequence[int]) -> RouteMetrics`
  - `evaluate_solution(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics`
  - `objective_key(metrics: SolutionMetrics) -> tuple[int, float, float]` (implemented in Stage 1)
- `src/bih.py`:
  - `SEED_POLICIES = ("earliest_due", "farthest", "largest_demand", "earliest_ready")`
  - `customer_order(instance: Instance, policy: str) -> list[int]`
  - `insertion_score(instance: Instance, route: Sequence[int], customer_id: int, pos: int) -> tuple[float, float, float, int, int]`
  - `build_solution(instance: Instance, policy: str, route_checker: Callable | None = None) -> list[list[int]]`
  - `solve_bih(instance: Instance, route_checker: Callable | None = None, solution_evaluator: Callable | None = None) -> tuple[list[list[int]], str]`
- `src/compare.py`:
  - `run_comparison(repo_root: Path | None = None, output_dir: Path | None = None, limit: int = 0) -> None`

## 5. Exact BIH Specification (for 100% Match with Paper Tables 6–7)

1. **Customer orderings (`customer_order`)** over customer IDs `1..N-1`:
   - `earliest_due`: `(due, ready, customer_id)` ascending
   - `farthest`: `(-distance_m[0, i], due, customer_id)` ascending
   - `largest_demand`: `(-demand, due, customer_id)` ascending
   - `earliest_ready`: `(ready, due, customer_id)` ascending
2. **Directed insertion score (`insertion_score`)** for inserting `cid` at index `pos` (`1 <= pos <= len(route) - 1`) between `prev_node = route[pos - 1]` and `next_node = route[pos]`:
   - `delta_distance = distance_m[prev_node, cid] + distance_m[cid, next_node] - distance_m[prev_node, next_node]`
   - `delta_time = time_min[prev_node, cid] + time_min[cid, next_node] - time_min[prev_node, next_node]`
   - Score tuple: `(float(delta_distance), float(delta_time), float(customers[cid].due), int(cid), int(pos))`
   - When comparing across routes, append `route_idx` as the final tie-breaker: `score + (route_idx,)`.
3. **Construction (`build_solution`)**:
   - Start with `routes = []`.
   - For each `cid` in `customer_order(instance, policy)`:
     - Check every `route_idx` and `pos` in `range(1, len(route))`; keep feasible insertions (via `route_checker`) and pick the minimum `score + (route_idx,)`.
     - If no feasible insertion exists, append new route `[0, cid, 0]`.
4. **Policy selection (`solve_bih`)**:
   - Evaluate all 4 policies in `SEED_POLICIES` order and keep the first minimum under `objective_key(evaluate_solution(instance, routes))`.

## 6. Acceptance Criteria

- **Smoke check (3 representative instances):** `HCMC_C101` (`38` veh, `1268.0147` km, `1803.70` min), `HCMC_R101`, `HCMC_RC101` match `results/tables/BIH_summary_56_instances.csv`.
- **Full benchmark (56 instances):** `56/56` feasible; averages match Paper Tables 6–7 (`20.23` vehicles, `1,663.04` km, `2,332.84` min) with `0` vehicle diff and `< 1e-3` floating-point diff.
