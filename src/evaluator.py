"""Route and solution feasibility checker and objective evaluator (Person 1)."""

from __future__ import annotations

import math
from typing import Sequence

from src.models import Instance, RouteMetrics, SolutionMetrics

TOL = 1e-9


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
    if len(route) < 2 or route[0] != 0 or route[-1] != 0:
        return RouteMetrics(
            feasible=False,
            distance_m=0.0,
            travel_time_min=0.0,
            load=0.0,
            finish_time_min=0.0,
            errors=("Route must start and end at depot 0 with at least 2 nodes.",),
        )

    customers = instance.customers
    distance_m_mat = instance.distance_m
    time_min_mat = instance.time_min
    capacity = instance.capacity
    depot = customers[0]

    current_time = max(0.0, depot.ready)
    load = 0.0
    total_distance_m = 0.0
    total_travel_time = 0.0
    errors: list[str] = []

    prev = route[0]
    for pos, node in enumerate(route[1:], start=1):
        if node not in customers:
            return RouteMetrics(
                feasible=False,
                distance_m=total_distance_m,
                travel_time_min=total_travel_time,
                load=load,
                finish_time_min=current_time,
                errors=(f"Unknown node ID {node} at position {pos}.",),
            )
        if node == 0 and pos < len(route) - 1:
            errors.append(f"Depot 0 appears mid-route at position {pos}.")

        arc_d = float(distance_m_mat[prev, node])
        arc_t = float(time_min_mat[prev, node])
        if not (math.isfinite(arc_d) and math.isfinite(arc_t)):
            return RouteMetrics(
                feasible=False,
                distance_m=total_distance_m,
                travel_time_min=total_travel_time,
                load=load,
                finish_time_min=current_time,
                errors=(f"Non-finite arc cost on {prev}->{node}.",),
            )

        total_distance_m += arc_d
        total_travel_time += arc_t
        arrival = current_time + arc_t
        customer = customers[node]
        start_service = max(arrival, customer.ready)
        if start_service > customer.due + TOL:
            errors.append(
                f"Time window violated at node {node}: start={start_service:.4f} > due={customer.due:.4f}."
            )

        if node != 0:
            load += customer.demand
            if load > capacity + TOL:
                errors.append(
                    f"Capacity exceeded at node {node}: load={load:.2f} > Q={capacity:.2f}."
                )

        current_time = start_service + customer.service
        prev = node

    if current_time > depot.due + TOL:
        errors.append(f"Late return to depot: finish={current_time:.4f} > due={depot.due:.4f}.")

    return RouteMetrics(
        feasible=len(errors) == 0,
        distance_m=total_distance_m,
        travel_time_min=total_travel_time,
        load=load,
        finish_time_min=current_time,
        errors=tuple(errors),
    )


def evaluate_solution(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics:
    """Validate all routes, unique customer coverage (1..N-1), vehicle limit, and totals."""
    route_evals = [check_route(instance, route) for route in routes]
    expected = set(instance.customers) - {0}
    served_list = [node for route in routes for node in route if node != 0]
    served_set = set(served_list)

    missing = sorted(expected - served_set)
    extra = sorted(served_set - expected)
    has_duplicates = len(served_list) != len(served_set)

    errors: list[str] = []
    for idx, r_eval in enumerate(route_evals, start=1):
        for err in r_eval.errors:
            errors.append(f"Route {idx}: {err}")
    if has_duplicates:
        errors.append("Duplicate customer service detected.")
    if missing:
        errors.append(f"Missing customers: {missing[:20]}.")
    if extra:
        errors.append(f"Unexpected customer IDs: {extra[:20]}.")
    if len(routes) > instance.max_vehicles:
        errors.append(f"Vehicle count {len(routes)} exceeds max_vehicles {instance.max_vehicles}.")

    return SolutionMetrics(
        feasible=len(errors) == 0,
        vehicles=len(routes),
        distance_km=sum(r.distance_m for r in route_evals) / 1000.0,
        travel_time_min=sum(r.travel_time_min for r in route_evals),
        served_customers=len(served_set & expected),
        expected_customers=len(expected),
        errors=tuple(errors),
    )
