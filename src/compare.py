"""Run BIH across all 56 Saigon 300 instances and compare against paper Tables 6-7 (Person 1)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from src.bih import solve_bih
from src.evaluator import evaluate_solution
from src.loader import DEFAULT_REPO_ROOT, family_of_instance, load_all_instances
from src.models import Instance

FAMILY_ORDER: dict[str, int] = {"C1": 0, "C2": 1, "R1": 2, "R2": 3, "RC1": 4, "RC2": 5}
FLOAT_MATCH_TOL = 1e-3

SolverFn = Callable[[Instance], tuple[list[list[int]], str]]


def _instance_sort_key(instance_name: str) -> tuple[int, int]:
    family = family_of_instance(instance_name)
    digits = "".join(ch for ch in instance_name if ch.isdigit())
    return (FAMILY_ORDER[family], int(digits) if digits else 0)


def _aggregate_family_table(df_inst: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    present_families = sorted(df_inst["family"].unique(), key=lambda f: FAMILY_ORDER[f])

    def _summarize(label: str, group: pd.DataFrame) -> dict[str, object]:
        our_veh = float(group["our_vehicles"].mean())
        paper_veh = float(group["paper_vehicles"].mean())
        our_dist = float(group["our_distance_km"].mean())
        paper_dist = float(group["paper_distance_km"].mean())
        our_time = float(group["our_travel_time_min"].mean())
        paper_time = float(group["paper_travel_time_min"].mean())
        return {
            "family": label,
            "instance_count": int(len(group)),
            "our_feasible_count": int(group["our_feasible"].sum()),
            "matched_count": int((group["status"] == "MATCH").sum()),
            "our_vehicles_mean": round(our_veh, 6),
            "paper_vehicles_mean": round(paper_veh, 6),
            "delta_vehicles_mean": round(our_veh - paper_veh, 6),
            "our_distance_km_mean": round(our_dist, 6),
            "paper_distance_km_mean": round(paper_dist, 6),
            "delta_distance_km_mean": round(our_dist - paper_dist, 6),
            "our_travel_time_min_mean": round(our_time, 6),
            "paper_travel_time_min_mean": round(paper_time, 6),
            "delta_travel_time_min_mean": round(our_time - paper_time, 6),
            "runtime_sec_mean": round(float(group["runtime_sec"].mean()), 6),
        }

    for family in present_families:
        rows.append(_summarize(family, df_inst.loc[df_inst["family"] == family]))
    rows.append(_summarize("OVERALL", df_inst))
    return pd.DataFrame(rows)


def compare_with_solver(
    solver: SolverFn,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
    limit: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run solver on Saigon 300 instances, compare against paper BIH tables, and write CSVs."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    out_dir = Path(output_dir) if output_dir is not None else (root / "output")
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_path = root / "results" / "tables" / "BIH_summary_56_instances.csv"
    if not ref_path.exists():
        raise FileNotFoundError(f"Paper reference table not found: {ref_path}")
    ref_df = pd.read_csv(ref_path, encoding="utf-8-sig")
    ref_by_name = {str(row["instance"]): row for _, row in ref_df.iterrows()}

    instances = load_all_instances(repo_root=root)
    ordered_names = sorted(instances, key=_instance_sort_key)
    if limit > 0:
        ordered_names = ordered_names[:limit]

    rows: list[dict[str, object]] = []
    for name in ordered_names:
        inst = instances[name]
        if name not in ref_by_name:
            raise KeyError(f"Instance {name} missing from paper reference table {ref_path}.")
        ref = ref_by_name[name]

        t0 = time.perf_counter()
        routes, best_policy = solver(inst)
        elapsed = time.perf_counter() - t0

        metrics = evaluate_solution(inst, routes)
        paper_feasible = bool(ref["feasible"])
        paper_vehicles = int(ref["vehicles"])
        paper_distance_km = float(ref["distance_km"])
        paper_travel_time_min = float(ref["travel_time_min"])

        delta_vehicles = metrics.vehicles - paper_vehicles
        delta_distance_km = metrics.distance_km - paper_distance_km
        delta_travel_time_min = metrics.travel_time_min - paper_travel_time_min

        is_match = (
            metrics.feasible == paper_feasible
            and delta_vehicles == 0
            and abs(delta_distance_km) <= FLOAT_MATCH_TOL
            and abs(delta_travel_time_min) <= FLOAT_MATCH_TOL
        )
        rows.append(
            {
                "instance": name,
                "family": inst.family,
                "our_feasible": metrics.feasible,
                "paper_feasible": paper_feasible,
                "our_vehicles": metrics.vehicles,
                "paper_vehicles": paper_vehicles,
                "delta_vehicles": delta_vehicles,
                "our_distance_km": round(metrics.distance_km, 6),
                "paper_distance_km": round(paper_distance_km, 6),
                "delta_distance_km": round(delta_distance_km, 6),
                "our_travel_time_min": round(metrics.travel_time_min, 6),
                "paper_travel_time_min": round(paper_travel_time_min, 6),
                "delta_travel_time_min": round(delta_travel_time_min, 6),
                "best_policy": best_policy,
                "runtime_sec": round(elapsed, 6),
                "status": "MATCH" if is_match else "DIFF",
            }
        )

    df_inst = pd.DataFrame(rows)
    df_fam = _aggregate_family_table(df_inst)

    df_inst.to_csv(out_dir / "comparison_56_instances.csv", index=False, encoding="utf-8")
    df_fam.to_csv(out_dir / "comparison_by_family.csv", index=False, encoding="utf-8")

    print(df_fam.to_string(index=False))
    return df_inst, df_fam


def run_comparison(
    repo_root: Path | None = None,
    output_dir: Path | None = None,
    limit: int = 0,
) -> None:
    """Solve Saigon 300 instances with src.bih.solve_bih and export comparison tables."""
    compare_with_solver(solve_bih, repo_root=repo_root, output_dir=output_dir, limit=limit)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Saigon 300 BIH implementation and compare against paper Tables 6-7."
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root directory.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for CSVs.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Run only the first N instances (0 = all 56 instances).",
    )
    args = parser.parse_args(argv)
    run_comparison(repo_root=args.repo_root, output_dir=args.output, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
