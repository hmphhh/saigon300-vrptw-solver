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
