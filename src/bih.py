"""Deterministic multi-policy Best Insertion Heuristic (BIH) for Saigon 300 (Person 2)."""

from __future__ import annotations

from typing import Callable, Sequence

from src.evaluator import check_route, evaluate_solution
from src.models import Instance, RouteMetrics, SolutionMetrics

SEED_POLICIES: tuple[str, ...] = (
    "earliest_due",
    "farthest",
    "largest_demand",
    "earliest_ready",
)

RouteChecker = Callable[[Instance, Sequence[int]], RouteMetrics]
SolutionEvaluator = Callable[[Instance, Sequence[Sequence[int]]], SolutionMetrics]


def customer_order(instance: Instance, policy: str) -> list[int]:
    """Return customer IDs (1..N-1) sorted deterministically according to policy.

    Supported policies:
    - earliest_due: (due, ready, customer_id) ascending
    - farthest: (-distance_m[0, i], due, customer_id) ascending
    - largest_demand: (-demand, due, customer_id) ascending
    - earliest_ready: (ready, due, customer_id) ascending
    """
    raise NotImplementedError("Person 2: implement customer_order in feat/bih")


def insertion_score(
    instance: Instance,
    route: Sequence[int],
    customer_id: int,
    pos: int,
) -> tuple[float, float, float, int, int]:
    """Compute directed insertion cost tuple (delta_distance_m, delta_time_min, due, cid, pos)."""
    raise NotImplementedError("Person 2: implement insertion_score in feat/bih")


def build_solution(
    instance: Instance,
    policy: str,
    route_checker: RouteChecker | None = None,
) -> list[list[int]]:
    """Construct feasible routes [0, ..., 0] for one ordering policy using Best Insertion.

    Defaults to src.evaluator.check_route when route_checker is None.
    Passing a custom route_checker allows isolated unit tests before Person 1 merges.
    """
    _ = route_checker or check_route
    raise NotImplementedError("Person 2: implement build_solution in feat/bih")


def solve_bih(
    instance: Instance,
    route_checker: RouteChecker | None = None,
    solution_evaluator: SolutionEvaluator | None = None,
) -> tuple[list[list[int]], str]:
    """Run all 4 SEED_POLICIES and return (best_routes, best_policy) by objective_key."""
    _ = route_checker or check_route
    _ = solution_evaluator or evaluate_solution
    raise NotImplementedError("Person 2: implement solve_bih in feat/bih")
