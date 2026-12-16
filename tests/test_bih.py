"""Unit tests for src/bih.py on tiny synthetic instances.

These inject a simple route_checker / solution_evaluator so BIH can be tested
independently of src/evaluator.py (Person 1).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest

from src import bih
from src.models import Customer, Instance, RouteMetrics, SolutionMetrics


# --------------------------------------------------------------------------- helpers


def make_instance(
    rows: list[tuple[float, float, float, float]],
    distance_m: list[list[float]],
    time_min: list[list[float]] | None = None,
    capacity: float = 100.0,
    max_vehicles: int = 10,
) -> Instance:
    """rows[i] = (demand, ready, due, service); row 0 is the depot."""
    customers = {
        i: Customer(i, 0.0, 0.0, 0.0, 0.0, demand, ready, due, service)
        for i, (demand, ready, due, service) in enumerate(rows)
    }
    dist = np.array(distance_m, dtype=float)
    tmat = np.array(time_min, dtype=float) if time_min is not None else dist / 100.0
    return Instance("MINI", "C1", capacity, max_vehicles, customers, dist, tmat)


def simple_check_route(instance: Instance, route: Sequence[int]) -> RouteMetrics:
    """Minimal VRPTW route checker: capacity, time windows (waiting allowed), depot return."""
    errors: list[str] = []
    if len(route) < 2 or route[0] != 0 or route[-1] != 0:
        errors.append("route must start and end at depot")
    load = sum(instance.customers[c].demand for c in route[1:-1])
    if load > instance.capacity:
        errors.append("capacity")
    t = instance.customers[0].ready
    dist = travel = 0.0
    for a, b in zip(route, route[1:]):
        dist += instance.distance_m[a, b]
        travel += instance.time_min[a, b]
        t += instance.time_min[a, b]
        cust = instance.customers[b]
        t = max(t, cust.ready)
        if t > cust.due:
            errors.append(f"late at {b}")
        if b != 0:
            t += cust.service
    return RouteMetrics(not errors, dist, travel, load, t, tuple(errors))


def simple_evaluate_solution(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics:
    metrics = [simple_check_route(instance, r) for r in routes]
    served = [c for r in routes for c in r[1:-1]]
    expected = len(instance.customers) - 1
    feasible = (
        all(m.feasible for m in metrics)
        and sorted(served) == list(range(1, expected + 1))
        and len(routes) <= instance.max_vehicles
    )
    return SolutionMetrics(
        feasible,
        len(routes),
        sum(m.distance_m for m in metrics) / 1000.0,
        sum(m.travel_time_min for m in metrics),
        len(set(served)),
        expected,
    )


def always_feasible(instance: Instance, route: Sequence[int]) -> RouteMetrics:
    return RouteMetrics(True, 0.0, 0.0, 0.0, 0.0)


def never_feasible(instance: Instance, route: Sequence[int]) -> RouteMetrics:
    return RouteMetrics(False, 0.0, 0.0, 0.0, 0.0, ("nope",))


# Five customers on a line: depot at 0, customer i at position 1000*i metres.
# Asymmetric: going "outward" (to larger index) costs 10% more than coming back.
def line_distance(n: int = 6) -> list[list[float]]:
    return [
        [abs(i - j) * 1000.0 * (1.1 if j > i else 1.0) for j in range(n)]
        for i in range(n)
    ]


# --------------------------------------------------------------------------- customer_order


@pytest.fixture
def order_instance() -> Instance:
    # (demand, ready, due, service)
    rows = [
        (0, 0, 1000, 0),
        (10, 50, 200, 5),   # 1
        (30, 10, 100, 5),   # 2
        (30, 10, 100, 5),   # 3: ties with 2 on everything except id
        (20, 5, 300, 5),    # 4
        (10, 50, 150, 5),   # 5
    ]
    dist = line_distance()
    dist[0][2] = dist[0][5]  # tie on farthest between 2 and 5 -> broken by due
    return make_instance(rows, dist)


def test_customer_order_earliest_due(order_instance: Instance) -> None:
    # due: 2,3=100 (ready 10) ; 5=150 ; 1=200 ; 4=300
    assert bih.customer_order(order_instance, "earliest_due") == [2, 3, 5, 1, 4]


def test_customer_order_farthest(order_instance: Instance) -> None:
    # dist from depot: 5=5500, 2=5500 (forced tie, due 100 < 150), 4=4400, 3=3300, 1=1100
    assert bih.customer_order(order_instance, "farthest") == [2, 5, 4, 3, 1]


def test_customer_order_largest_demand(order_instance: Instance) -> None:
    # demand 30: 2,3 (due 100, id) ; 20: 4 ; 10: 5 (due 150), 1 (due 200)
    assert bih.customer_order(order_instance, "largest_demand") == [2, 3, 4, 5, 1]


def test_customer_order_earliest_ready(order_instance: Instance) -> None:
    # ready 5: 4 ; ready 10: 2,3 (due 100, id) ; ready 50: 5 (due 150), 1 (due 200)
    assert bih.customer_order(order_instance, "earliest_ready") == [4, 2, 3, 5, 1]


def test_customer_order_excludes_depot_and_rejects_unknown(order_instance: Instance) -> None:
    for policy in bih.SEED_POLICIES:
        order = bih.customer_order(order_instance, policy)
        assert sorted(order) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        bih.customer_order(order_instance, "random")


# --------------------------------------------------------------------------- insertion_score


def test_insertion_score_uses_directed_deltas() -> None:
    dist = [
        [0, 100, 200],
        [150, 0, 70],
        [260, 90, 0],
    ]
    tmat = [
        [0, 1, 2],
        [3, 0, 4],
        [5, 6, 0],
    ]
    inst = make_instance([(0, 0, 999, 0), (1, 0, 40, 0), (1, 0, 50, 0)], dist, tmat)

    # Insert 2 between 0 and 1 in [0, 1, 0]: d(0,2)+d(2,1)-d(0,1) = 200+90-100
    assert bih.insertion_score(inst, [0, 1, 0], 2, 1) == (190.0, 7.0, 50.0, 2, 1)
    # Insert 2 between 1 and 0: d(1,2)+d(2,0)-d(1,0) = 70+260-150 ; t: 4+5-3
    assert bih.insertion_score(inst, [0, 1, 0], 2, 2) == (180.0, 6.0, 50.0, 2, 2)
    # Empty route [0, 0]
    assert bih.insertion_score(inst, [0, 0], 1, 1) == (250.0, 4.0, 40.0, 1, 1)

    score = bih.insertion_score(inst, [0, 1, 0], 2, 1)
    assert all(isinstance(v, float) for v in score[:3])
    assert all(type(v) is int for v in score[3:])


def test_insertion_score_rejects_bad_position() -> None:
    inst = make_instance([(0, 0, 999, 0), (1, 0, 40, 0)], [[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        bih.insertion_score(inst, [0, 0], 1, 0)
    with pytest.raises(ValueError):
        bih.insertion_score(inst, [0, 0], 1, 2)


# --------------------------------------------------------------------------- build_solution


def test_build_solution_all_feasible_builds_single_route_by_cheapest_insertion() -> None:
    rows = [(0, 0, 1000, 0)] + [(1, 0, 1000, 0)] * 5
    inst = make_instance(rows, line_distance())
    routes = bih.build_solution(inst, "earliest_due", route_checker=always_feasible)
    # Every customer fits in one route. On a line every "out then back" tour is optimal
    # (5 * 1100 out + 5 * 1000 back), so many positions tie on delta and the lowest pos wins:
    # e.g. inserting 2 into [0, 1, 0] costs +2100 at both pos=1 and pos=2 -> pos=1.
    assert routes == [[0, 2, 4, 5, 3, 1, 0]]
    route = routes[0]
    assert sum(inst.distance_m[a, b] for a, b in zip(route, route[1:])) == pytest.approx(10500.0)


def test_build_solution_never_feasible_opens_one_route_per_customer() -> None:
    rows = [(0, 0, 1000, 0)] + [(1, 0, 1000, 0)] * 4
    inst = make_instance(rows, line_distance(5))
    routes = bih.build_solution(inst, "earliest_due", route_checker=never_feasible)
    assert routes == [[0, c, 0] for c in bih.customer_order(inst, "earliest_due")]


def test_build_solution_respects_capacity() -> None:
    # Capacity 50, every customer demands 20 -> at most 2 customers per route.
    rows = [(0, 0, 1000, 0)] + [(20, 0, 1000, 0)] * 5
    inst = make_instance(rows, line_distance(), capacity=50.0)
    routes = bih.build_solution(inst, "earliest_due", route_checker=simple_check_route)
    assert len(routes) == 3
    assert all(len(r) - 2 <= 2 for r in routes)
    assert sorted(c for r in routes for c in r[1:-1]) == [1, 2, 3, 4, 5]
    assert all(simple_check_route(inst, r).feasible for r in routes)


def test_build_solution_respects_time_windows() -> None:
    # Customers 1 and 2 both have tight windows that cannot be served by one vehicle.
    dist = [
        [0, 1000, 1000],
        [1000, 0, 5000],
        [1000, 5000, 0],
    ]
    rows = [(0, 0, 1000, 0), (1, 10, 12, 5), (1, 10, 12, 5)]
    inst = make_instance(rows, dist)
    routes = bih.build_solution(inst, "earliest_due", route_checker=simple_check_route)
    assert routes == [[0, 1, 0], [0, 2, 0]]


def test_build_solution_route_idx_tiebreak_prefers_first_route() -> None:
    # Symmetric star: customer 3 costs the same to add to either existing route.
    # Customers 1 and 2 cannot share a route (capacity), customer 3 has zero demand.
    dist = [
        [0, 1000, 1000, 1000],
        [1000, 0, 2000, 1000],
        [1000, 2000, 0, 1000],
        [1000, 1000, 1000, 0],
    ]
    rows = [(0, 0, 1000, 0), (30, 0, 100, 0), (30, 0, 200, 0), (0, 0, 300, 0)]
    inst = make_instance(rows, dist, capacity=50.0)
    routes = bih.build_solution(inst, "earliest_due", route_checker=simple_check_route)
    # Both positions in both routes have delta 1000; pos=1 wins, then route_idx=0.
    assert routes == [[0, 3, 1, 0], [0, 2, 0]]


def test_build_solution_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    n = 7
    dist = rng.integers(500, 5000, size=(n, n)).astype(float)
    np.fill_diagonal(dist, 0.0)
    rows = [(0, 0, 500, 0)] + [
        (float(rng.integers(5, 40)), float(r), float(r + 60), 5.0)
        for r in rng.integers(0, 120, size=n - 1)
    ]
    inst = make_instance(rows, dist.tolist(), capacity=80.0)
    for policy in bih.SEED_POLICIES:
        a = bih.build_solution(inst, policy, route_checker=simple_check_route)
        b = bih.build_solution(inst, policy, route_checker=simple_check_route)
        assert a == b
        assert simple_evaluate_solution(inst, a).feasible


# --------------------------------------------------------------------------- solve_bih


def test_solve_bih_picks_lexicographically_best_policy() -> None:
    rows = [(0, 0, 1000, 0)] + [(20, 0, 1000, 0)] * 5
    inst = make_instance(rows, line_distance(), capacity=50.0)

    routes, policy = bih.solve_bih(
        inst,
        route_checker=simple_check_route,
        solution_evaluator=simple_evaluate_solution,
    )
    assert policy in bih.SEED_POLICIES
    best = simple_evaluate_solution(inst, routes)
    assert best.feasible
    for other in bih.SEED_POLICIES:
        cand = bih.build_solution(inst, other, route_checker=simple_check_route)
        other_metrics = simple_evaluate_solution(inst, cand)
        assert (best.vehicles, best.distance_km, best.travel_time_min) <= (
            other_metrics.vehicles,
            other_metrics.distance_km,
            other_metrics.travel_time_min,
        )


def test_solve_bih_keeps_first_policy_on_ties() -> None:
    rows = [(0, 0, 1000, 0)] + [(1, 0, 1000, 0)] * 4
    inst = make_instance(rows, line_distance(5))

    def constant_evaluator(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics:
        return SolutionMetrics(True, 1, 1.0, 1.0, 4, 4)

    _, policy = bih.solve_bih(inst, route_checker=always_feasible, solution_evaluator=constant_evaluator)
    assert policy == "earliest_due"


def test_solve_bih_selects_policy_reported_best_by_evaluator() -> None:
    rows = [(0, 0, 1000, 0)] + [(1, 0, 1000, 0)] * 4
    inst = make_instance(rows, line_distance(5))
    calls: list[int] = []

    def scripted_evaluator(instance: Instance, routes: Sequence[Sequence[int]]) -> SolutionMetrics:
        # Policies evaluated in SEED_POLICIES order; make the 3rd (largest_demand) best.
        idx = len(calls)
        calls.append(idx)
        vehicles = [5, 5, 3, 3][idx]
        return SolutionMetrics(True, vehicles, 1.0, 1.0, 4, 4)

    _, policy = bih.solve_bih(inst, route_checker=never_feasible, solution_evaluator=scripted_evaluator)
    assert len(calls) == 4
    assert policy == "largest_demand"


# --------------------------------------------------------------------------- end-to-end


def make_example_8() -> Instance:
    """8 customers + depot on a grid (1 unit = 1 km), asymmetric costs, mixed time windows."""
    coords = [(0, 0), (2, 1), (4, 0), (5, 3), (1, 4), (-2, 3), (-3, -1), (-1, -4), (3, -3)]
    rows = [
        (0, 0, 480, 0),      # depot
        (10, 0, 120, 10),    # 1
        (15, 30, 200, 10),   # 2
        (20, 60, 300, 10),   # 3
        (10, 0, 150, 10),    # 4
        (25, 100, 400, 10),  # 5
        (15, 0, 100, 10),    # 6
        (10, 200, 450, 10),  # 7
        (20, 50, 250, 10),   # 8
    ]
    n = len(coords)
    dist = [[0.0] * n for _ in range(n)]
    tmat = [[0.0] * n for _ in range(n)]
    for i, (xi, yi) in enumerate(coords):
        for j, (xj, yj) in enumerate(coords):
            if i == j:
                continue
            km = abs(xi - xj) + abs(yi - yj)          # Manhattan "road" distance
            factor = 1.15 if i < j else 1.0           # one-way streets: asymmetric
            dist[i][j] = km * 1000.0 * factor
            tmat[i][j] = km * 3.0 * factor            # 20 km/h -> 3 min per km
    return make_instance(rows, dist, tmat, capacity=60.0, max_vehicles=5)


def test_solve_bih_end_to_end_8_customers() -> None:
    inst = make_example_8()
    routes, policy = bih.solve_bih(
        inst,
        route_checker=simple_check_route,
        solution_evaluator=simple_evaluate_solution,
    )
    metrics = simple_evaluate_solution(inst, routes)

    assert policy in bih.SEED_POLICIES
    assert metrics.feasible
    assert metrics.served_customers == metrics.expected_customers == 8
    assert sorted(c for r in routes for c in r[1:-1]) == list(range(1, 9))
    assert all(r[0] == 0 and r[-1] == 0 for r in routes)
    assert all(simple_check_route(inst, r).feasible for r in routes)
    # Total demand 125 with capacity 60 -> at least 3 vehicles.
    assert 3 <= metrics.vehicles <= inst.max_vehicles
    # Deterministic: same answer every run.
    assert bih.solve_bih(inst, simple_check_route, simple_evaluate_solution) == (routes, policy)


if __name__ == "__main__":
    # Demo: python3 -m tests.test_bih
    example = make_example_8()
    for pol in bih.SEED_POLICIES:
        r = bih.build_solution(example, pol, route_checker=simple_check_route)
        m = simple_evaluate_solution(example, r)
        print(f"{pol:15s} feasible={m.feasible} veh={m.vehicles} km={m.distance_km:.3f} "
              f"min={m.travel_time_min:.2f} routes={r}")
    best_routes, best_policy = bih.solve_bih(example, simple_check_route, simple_evaluate_solution)
    print(f"BEST -> {best_policy}: {best_routes}")
