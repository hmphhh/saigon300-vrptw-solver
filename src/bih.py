"""Deterministic multi-policy Best Insertion Heuristic (BIH) for Saigon 300 (Person 2)."""

from __future__ import annotations

from typing import Callable, Sequence

from src.evaluator import check_route, evaluate_solution, objective_key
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
    customers = instance.customers
    ids = [cid for cid in customers if cid != 0]

    if policy == "earliest_due":
        def key(cid: int) -> tuple:
            c = customers[cid]
            return (c.due, c.ready, cid)
    elif policy == "farthest":
        def key(cid: int) -> tuple:
            return (-float(instance.distance_m[0, cid]), customers[cid].due, cid)
    elif policy == "largest_demand":
        def key(cid: int) -> tuple:
            c = customers[cid]
            return (-c.demand, c.due, cid)
    elif policy == "earliest_ready":
        def key(cid: int) -> tuple:
            c = customers[cid]
            return (c.ready, c.due, cid)
    else:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {SEED_POLICIES}")

    return sorted(ids, key=key)


def insertion_score(
    instance: Instance,
    route: Sequence[int],
    customer_id: int,
    pos: int,
) -> tuple[float, float, float, int, int]:
    """Compute directed insertion cost tuple (delta_distance_m, delta_time_min, due, cid, pos)."""
    if not 1 <= pos <= len(route) - 1:
        raise ValueError(f"pos={pos} out of range [1, {len(route) - 1}] for route of length {len(route)}")
    prev_node = route[pos - 1]
    next_node = route[pos]
    dist = instance.distance_m
    tmat = instance.time_min
    delta_distance = dist[prev_node, customer_id] + dist[customer_id, next_node] - dist[prev_node, next_node]
    delta_time = tmat[prev_node, customer_id] + tmat[customer_id, next_node] - tmat[prev_node, next_node]
    return (
        float(delta_distance),
        float(delta_time),
        float(instance.customers[customer_id].due),
        int(customer_id),
        int(pos),
    )


def build_solution(
    instance: Instance,
    policy: str,
    route_checker: RouteChecker | None = None,
) -> list[list[int]]:
    """Construct feasible routes [0, ..., 0] for one ordering policy using Best Insertion.

    Defaults to src.evaluator.check_route when route_checker is None.
    Passing a custom route_checker allows isolated unit tests before Person 1 merges.
    """
    checker = route_checker or check_route
    routes: list[list[int]] = []

    for cid in customer_order(instance, policy):
        # Score every candidate first, then test feasibility in ascending score order.
        # The first feasible candidate is exactly the minimum feasible score + (route_idx,),
        # but this avoids calling the (expensive) checker on every position.
        candidates = sorted(
            insertion_score(instance, route, cid, pos) + (route_idx,)
            for route_idx, route in enumerate(routes)
            for pos in range(1, len(route))
        )
        for score in candidates:
            pos, route_idx = score[4], score[5]
            route = routes[route_idx]
            trial = route[:pos] + [cid] + route[pos:]
            if checker(instance, trial).feasible:
                routes[route_idx] = trial
                break
        else:
            routes.append([0, cid, 0])

    return routes


def solve_bih(
    instance: Instance,
    route_checker: RouteChecker | None = None,
    solution_evaluator: SolutionEvaluator | None = None,
) -> tuple[list[list[int]], str]:
    """Run all 4 SEED_POLICIES and return (best_routes, best_policy) by objective_key."""
    evaluator_fn = solution_evaluator or evaluate_solution

    best_routes: list[list[int]] | None = None
    best_policy = ""
    best_key: tuple | None = None
    for policy in SEED_POLICIES:
        routes = build_solution(instance, policy, route_checker)
        key = objective_key(evaluator_fn(instance, routes))
        if best_key is None or key < best_key:  # strict: keep the first minimum
            best_routes, best_policy, best_key = routes, policy, key

    assert best_routes is not None
    return best_routes, best_policy
