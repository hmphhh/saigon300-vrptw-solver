"""Tests for Saigon 300 dataset loader and VRPTW evaluator (Person 1)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from src.loader import (
    DEFAULT_REPO_ROOT,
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


def test_load_all_56_instances() -> None:
    instances = load_all_instances()
    assert len(instances) == 56
    counts: dict[str, int] = {}
    for inst in instances.values():
        counts[inst.family] = counts.get(inst.family, 0) + 1
    assert counts == {"C1": 9, "C2": 8, "R1": 12, "R2": 11, "RC1": 8, "RC2": 8}


def test_load_missing_instance_and_bad_matrix_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_instance("HCMC_C199")

    # Build minimal temp repo with one corrupted NaN entry in Distance_Matrix_C1.csv
    (tmp_path / "instances").mkdir()
    (tmp_path / "matrices").mkdir()
    shutil.copy(DEFAULT_REPO_ROOT / "instances" / "HCMC_C101.txt", tmp_path / "instances" / "HCMC_C101.txt")
    shutil.copy(DEFAULT_REPO_ROOT / "matrices" / "Time_Matrix_C1.csv", tmp_path / "matrices" / "Time_Matrix_C1.csv")
    dist_text = (DEFAULT_REPO_ROOT / "matrices" / "Distance_Matrix_C1.csv").read_text(encoding="utf-8")
    corrupted = dist_text.replace("8007.0", "NaN", 1)
    (tmp_path / "matrices" / "Distance_Matrix_C1.csv").write_text(corrupted, encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite|NaN"):
        load_instance("HCMC_C101", repo_root=tmp_path)


def _make_mini_instance(
    distance_m: np.ndarray | None = None,
    time_min: np.ndarray | None = None,
    capacity: float = 100.0,
    max_vehicles: int = 2,
    depot_due: float = 100.0,
) -> "Instance":
    from src.models import Customer, Instance

    customers = {
        0: Customer(0, 0.0, 0.0, 10.77, 106.69, 0.0, 0.0, depot_due, 0.0),
        1: Customer(1, 100.0, 0.0, 10.78, 106.70, 60.0, 10.0, 30.0, 5.0),
        2: Customer(2, 200.0, 0.0, 10.79, 106.71, 50.0, 25.0, 45.0, 4.0),
    }
    if distance_m is None:
        distance_m = np.array(
            [
                [0.0, 1000.0, 2000.0],
                [1200.0, 0.0, 800.0],
                [2500.0, 900.0, 0.0],
            ],
            dtype=float,
        )
    if time_min is None:
        time_min = np.array(
            [
                [0.0, 4.0, 8.0],
                [5.0, 0.0, 3.0],
                [9.0, 4.0, 0.0],
            ],
            dtype=float,
        )
    return Instance(
        name="MINI_TEST",
        family="C1",
        capacity=capacity,
        max_vehicles=max_vehicles,
        customers=customers,
        distance_m=distance_m,
        time_min=time_min,
    )


def test_check_route_valid_with_waiting() -> None:
    from src.evaluator import check_route

    inst = _make_mini_instance(capacity=120.0)
    # 0 -> 1: arrive 4, wait to ready=10, service 5 -> depart 15
    # 1 -> 2: arrive 18, wait to ready=25, service 4 -> depart 29
    # 2 -> 0: arrive 38 <= depot.due=100
    metrics = check_route(inst, [0, 1, 2, 0])
    assert metrics.feasible is True
    assert metrics.distance_m == pytest.approx(1000.0 + 800.0 + 2500.0)
    assert metrics.travel_time_min == pytest.approx(4.0 + 3.0 + 9.0)
    assert metrics.load == pytest.approx(110.0)
    assert metrics.finish_time_min == pytest.approx(38.0)
    assert metrics.errors == ()


def test_check_route_rejects_invalid_cases() -> None:
    from src.evaluator import check_route

    inst = _make_mini_instance(capacity=100.0, depot_due=35.0)

    # Bad endpoints / too short
    assert check_route(inst, [0]).feasible is False
    assert check_route(inst, [1, 2, 0]).feasible is False
    assert check_route(inst, [0, 1, 2]).feasible is False

    # Out-of-range node ID
    assert check_route(inst, [0, 99, 0]).feasible is False

    # Non-finite arc cost
    bad_d = inst.distance_m.copy()
    bad_d[0, 1] = np.nan
    assert check_route(_make_mini_instance(distance_m=bad_d), [0, 1, 0]).feasible is False

    # Capacity exceeded: 60 + 50 = 110 > 100
    assert check_route(_make_mini_instance(capacity=100.0, depot_due=100.0), [0, 1, 2, 0]).feasible is False

    # Time window violated: 0->2 (ready 25, service 4 -> depart 29), 2->1 (time 4 -> arrive 33 > due 30)
    assert check_route(_make_mini_instance(capacity=120.0, depot_due=100.0), [0, 2, 1, 0]).feasible is False

    # Late depot return: route finishes at 38 > depot_due=35
    assert check_route(_make_mini_instance(capacity=120.0, depot_due=35.0), [0, 1, 2, 0]).feasible is False


def test_evaluate_solution_detects_coverage_and_vehicle_errors() -> None:
    from src.evaluator import evaluate_solution

    inst = _make_mini_instance(capacity=100.0, max_vehicles=2)

    ok = evaluate_solution(inst, [[0, 1, 0], [0, 2, 0]])
    assert ok.feasible is True
    assert ok.vehicles == 2
    assert ok.served_customers == 2
    assert ok.expected_customers == 2
    assert ok.distance_km == pytest.approx((1000.0 + 1200.0 + 2000.0 + 2500.0) / 1000.0)
    assert ok.travel_time_min == pytest.approx(4.0 + 5.0 + 8.0 + 9.0)

    # Missing customer 2
    missing = evaluate_solution(inst, [[0, 1, 0]])
    assert missing.feasible is False
    assert missing.served_customers == 1

    # Duplicate customer 1
    dup = evaluate_solution(inst, [[0, 1, 0], [0, 1, 0], [0, 2, 0]])
    assert dup.feasible is False

    # Exceeds max_vehicles (1 vehicle limit, 2 routes used)
    too_many = evaluate_solution(_make_mini_instance(max_vehicles=1), [[0, 1, 0], [0, 2, 0]])
    assert too_many.feasible is False


def test_evaluate_solution_matches_all_56_paper_reference_jsons() -> None:
    import json
    import pandas as pd
    from src.evaluator import evaluate_solution

    instances = load_all_instances()
    summary_df = pd.read_csv(
        DEFAULT_REPO_ROOT / "results" / "tables" / "BIH_summary_56_instances.csv",
        encoding="utf-8-sig",
    )
    assert len(summary_df) == 56

    for _, row in summary_df.iterrows():
        name = str(row["instance"])
        ref_json = DEFAULT_REPO_ROOT / "results" / "routes_json" / f"{name}_BIH.json"
        payload = json.loads(ref_json.read_text(encoding="utf-8"))
        routes = [r["nodes"] for r in payload["routes"]]

        metrics = evaluate_solution(instances[name], routes)
        assert metrics.feasible is True, f"{name}: {metrics.errors}"
        assert metrics.vehicles == int(row["vehicles"]), name
        assert metrics.distance_km == pytest.approx(float(row["distance_km"]), abs=1e-4), name
        assert metrics.travel_time_min == pytest.approx(float(row["travel_time_min"]), abs=1e-4), name
