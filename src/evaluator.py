"""Route and solution feasibility checker and objective evaluator (Person 1)."""

from __future__ import annotations

from typing import Sequence

from src.models import Instance, RouteMetrics, SolutionMetrics


def objective_key(metrics: SolutionMetrics) -> tuple[int, float, float]:
    """Lexicographic objective key: feasible first, then (vehicles, distance_km, travel_time_min)."""
    infeasible_penalty = 0 if metrics.feasible else 1
    return (
        infeasible_penalty * 10_000 + metrics.vehicles,
        metrics.distance_km,
        metrics.travel_time_min,
    )


def check_route(instance: Instance, route: Sequence[int]) -> RouteMetrics:
    """Validate one route [0, c1, ..., ck, 0] for capacity, time windows, and depot return."""
    raise NotImplementedError("Person 1: implement check_route in feat/data-compare")


def evaluate_solution(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics:
    """Validate all routes, unique customer coverage (1..N-1), vehicle limit, and totals."""
    raise NotImplementedError("Person 1: implement evaluate_solution in feat/data-compare")
