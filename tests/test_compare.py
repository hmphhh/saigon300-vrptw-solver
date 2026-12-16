"""Tests for 56-instance BIH comparison runner against paper Tables 6-7 (Person 1)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.loader import DEFAULT_REPO_ROOT
from src.models import Instance


def _reference_json_solver(inst: Instance) -> tuple[list[list[int]], str]:
    ref_path = DEFAULT_REPO_ROOT / "results" / "routes_json" / f"{inst.name}_BIH.json"
    payload = json.loads(ref_path.read_text(encoding="utf-8"))
    routes = [list(map(int, r["nodes"])) for r in payload["routes"]]
    return routes, str(payload["best_seed_policy"])


def test_compare_with_reference_routes_matches_paper(tmp_path: Path) -> None:
    from src.compare import compare_with_solver

    df_inst, df_fam = compare_with_solver(
        _reference_json_solver,
        repo_root=DEFAULT_REPO_ROOT,
        output_dir=tmp_path,
        limit=3,
    )

    inst_csv = tmp_path / "comparison_56_instances.csv"
    fam_csv = tmp_path / "comparison_by_family.csv"
    assert inst_csv.exists()
    assert fam_csv.exists()

    loaded_inst = pd.read_csv(inst_csv)
    loaded_fam = pd.read_csv(fam_csv)
    assert "instance" in loaded_inst.columns
    assert "family" in loaded_fam.columns
    assert not any(col.startswith("\ufeff") for col in loaded_inst.columns)
    assert not any(col.startswith("\ufeff") for col in loaded_fam.columns)

    assert len(df_inst) == 3
    assert list(df_inst["instance"]) == ["HCMC_C101", "HCMC_C102", "HCMC_C103"]
    assert (df_inst["delta_vehicles"] == 0).all()
    assert (df_inst["delta_distance_km"].abs() < 1e-4).all()
    assert (df_inst["delta_travel_time_min"].abs() < 1e-4).all()
    assert (df_inst["status"] == "MATCH").all()

    assert "OVERALL" in set(df_fam["family"])
    overall = df_fam.loc[df_fam["family"] == "OVERALL"].iloc[0]
    assert overall["delta_vehicles_mean"] == pytest.approx(0.0, abs=1e-6)
    assert overall["delta_distance_km_mean"] == pytest.approx(0.0, abs=1e-4)
    assert overall["delta_travel_time_min_mean"] == pytest.approx(0.0, abs=1e-4)


def test_compare_flags_diff_when_solution_differs(tmp_path: Path) -> None:
    from src.compare import compare_with_solver

    def trivial_solver(inst: Instance) -> tuple[list[list[int]], str]:
        routes = [[0, cid, 0] for cid in sorted(inst.customers) if cid != 0]
        return routes, "trivial"

    df_inst, _ = compare_with_solver(
        trivial_solver,
        repo_root=DEFAULT_REPO_ROOT,
        output_dir=tmp_path,
        limit=1,
    )
    row = df_inst.iloc[0]
    assert row["our_vehicles"] == 300
    assert row["our_feasible"] == False  # exceeds max_vehicles=100
    assert row["delta_vehicles"] != 0
    assert row["status"] == "DIFF"


def test_run_comparison_delegates_to_solve_bih(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.compare as compare_mod

    called_instances: list[str] = []

    def spy_solver(inst: Instance) -> tuple[list[list[int]], str]:
        called_instances.append(inst.name)
        return _reference_json_solver(inst)

    monkeypatch.setattr(compare_mod, "solve_bih", spy_solver)
    compare_mod.run_comparison(repo_root=DEFAULT_REPO_ROOT, output_dir=tmp_path, limit=2)

    assert called_instances == ["HCMC_C101", "HCMC_C102"]
    df = pd.read_csv(tmp_path / "comparison_56_instances.csv")
    assert len(df) == 2
    assert (df["status"] == "MATCH").all()
