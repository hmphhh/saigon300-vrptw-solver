"""Stage 1 contract smoke tests ensuring shared models and interfaces stay compatible."""

from __future__ import annotations

import inspect

import numpy as np

from src import bih, compare, evaluator, loader
from src.models import Customer, Instance, RouteMetrics, SolutionMetrics


def test_models_construct_cleanly() -> None:
    depot = Customer(0, 0.0, 0.0, 10.77, 106.69, 0.0, 0.0, 100.0, 0.0)
    cust = Customer(1, 100.0, 0.0, 10.78, 106.70, 500.0, 10.0, 50.0, 5.0)
    inst = Instance(
        name="MINI_1",
        family="C1",
        capacity=1000.0,
        max_vehicles=5,
        customers={0: depot, 1: cust},
        distance_m=np.array([[0.0, 1200.0], [1500.0, 0.0]]),
        time_min=np.array([[0.0, 3.0], [4.0, 0.0]]),
    )
    assert inst.distance_m[0, 1] != inst.distance_m[1, 0]
    assert RouteMetrics(True, 2700.0, 7.0, 500.0, 19.0).feasible is True


def test_objective_key_lexicographic_order() -> None:
    feasible_fewer_veh = SolutionMetrics(True, 10, 999.0, 999.0, 300, 300)
    feasible_more_veh = SolutionMetrics(True, 11, 100.0, 100.0, 300, 300)
    infeasible = SolutionMetrics(False, 1, 10.0, 10.0, 299, 300, ("missing",))

    assert evaluator.objective_key(feasible_fewer_veh) < evaluator.objective_key(feasible_more_veh)
    assert evaluator.objective_key(feasible_more_veh) < evaluator.objective_key(infeasible)


def test_shared_signatures_exist() -> None:
    assert bih.SEED_POLICIES == ("earliest_due", "farthest", "largest_demand", "earliest_ready")
    assert list(inspect.signature(loader.load_instance).parameters) == ["name", "repo_root"]
    assert list(inspect.signature(evaluator.check_route).parameters) == ["instance", "route"]
    assert list(inspect.signature(evaluator.evaluate_solution).parameters) == ["instance", "routes"]
    assert list(inspect.signature(bih.build_solution).parameters) == [
        "instance",
        "policy",
        "route_checker",
    ]
    assert list(inspect.signature(bih.solve_bih).parameters) == [
        "instance",
        "route_checker",
        "solution_evaluator",
    ]
    assert list(inspect.signature(compare.run_comparison).parameters) == [
        "repo_root",
        "output_dir",
        "limit",
    ]
