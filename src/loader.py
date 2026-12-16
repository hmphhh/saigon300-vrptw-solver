"""Dataset loader for Saigon 300 instances and asymmetric OSRM matrices (Person 1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models import Customer, Instance

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_NODES = 301
EXPECTED_INSTANCE_COUNT = 56


def family_of_instance(instance_name: str) -> str:
    """Return one of C1, C2, R1, R2, RC1, RC2 for an instance name like HCMC_C101."""
    stem = Path(instance_name).stem.upper()
    if not stem.startswith("HCMC_"):
        raise ValueError(f"Unrecognized Saigon 300 instance name: {instance_name}")
    suffix = stem[len("HCMC_") :]
    for family in ("RC1", "RC2", "C1", "C2", "R1", "R2"):
        if suffix.startswith(family):
            return family
    raise ValueError(f"Unrecognized Saigon 300 family in: {instance_name}")


def matrix_group_for_family(family: str) -> str:
    """Map instance family to matrix group: C1->C1, C2->C2, R1/R2->R, RC1/RC2->RC."""
    if family in {"C1", "C2"}:
        return family
    if family in {"R1", "R2"}:
        return "R"
    if family in {"RC1", "RC2"}:
        return "RC"
    raise ValueError(f"Invalid Saigon 300 family: {family}")


def _read_matrix(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Matrix file not found: {path}")
    df = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    matrix = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if matrix.shape != (EXPECTED_NODES, EXPECTED_NODES):
        raise ValueError(
            f"Matrix {path.name} has shape {matrix.shape}, expected {(EXPECTED_NODES, EXPECTED_NODES)}."
        )
    if not np.isfinite(matrix).all():
        bad_count = int((~np.isfinite(matrix)).sum())
        raise ValueError(f"Matrix {path.name} contains {bad_count} non-finite/NaN entries.")
    return matrix


def _parse_instance_txt(path: Path) -> tuple[int, float, dict[int, Customer]]:
    if not path.exists():
        raise FileNotFoundError(f"Instance file not found: {path}")
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()

    max_vehicles: int | None = None
    capacity: float | None = None
    for idx, line in enumerate(lines):
        upper = line.strip().upper()
        if upper.startswith("NUMBER") and "CAPACITY" in upper:
            for probe in lines[idx + 1 : idx + 5]:
                parts = probe.split()
                if len(parts) >= 2:
                    max_vehicles = int(float(parts[0]))
                    capacity = float(parts[1])
                    break
            break
    if max_vehicles is None or capacity is None or max_vehicles <= 0 or capacity <= 0:
        raise ValueError(f"Could not parse valid NUMBER/CAPACITY in {path.name}.")

    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip().upper().startswith("CUST NO."):
            start_idx = idx + 1
            break
    if start_idx is None:
        raise ValueError(f"Could not find CUSTOMER table header in {path.name}.")

    customers: dict[int, Customer] = {}
    for line in lines[start_idx:]:
        parts = line.split()
        if len(parts) < 9:
            continue
        try:
            cid = int(parts[0])
            customers[cid] = Customer(
                customer_id=cid,
                x_utm=float(parts[1]),
                y_utm=float(parts[2]),
                lat=float(parts[3]),
                lon=float(parts[4]),
                demand=float(parts[5]),
                ready=float(parts[6]),
                due=float(parts[7]),
                service=float(parts[8]),
            )
        except ValueError:
            continue

    expected_ids = set(range(EXPECTED_NODES))
    if set(customers) != expected_ids:
        missing = sorted(expected_ids - set(customers))[:10]
        extra = sorted(set(customers) - expected_ids)[:10]
        raise ValueError(
            f"{path.name}: expected customer IDs 0..{EXPECTED_NODES - 1} (missing={missing}, extra={extra})."
        )
    return max_vehicles, capacity, customers


def _load_matrix_pair(matrices_dir: Path, group: str) -> tuple[np.ndarray, np.ndarray]:
    distance_m = _read_matrix(matrices_dir / f"Distance_Matrix_{group}.csv")
    time_sec = _read_matrix(matrices_dir / f"Time_Matrix_{group}.csv")
    return distance_m, time_sec / 60.0


def load_instance(name: str, repo_root: Path | None = None) -> Instance:
    """Load one Saigon 300 instance from instances/ and its asymmetric matrices from matrices/.

    Note: Distance_Matrix_*.csv is in meters; Time_Matrix_*.csv is in seconds and must be
    divided by 60.0 to convert to minutes.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    stem = Path(name).stem
    txt_path = root / "instances" / f"{stem}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Instance file not found: {txt_path}")

    family = family_of_instance(stem)
    group = matrix_group_for_family(family)
    max_vehicles, capacity, customers = _parse_instance_txt(txt_path)
    distance_m, time_min = _load_matrix_pair(root / "matrices", group)

    return Instance(
        name=stem,
        family=family,
        capacity=capacity,
        max_vehicles=max_vehicles,
        customers=customers,
        distance_m=distance_m,
        time_min=time_min,
    )


def load_all_instances(repo_root: Path | None = None) -> dict[str, Instance]:
    """Load all 56 Saigon 300 instances keyed by instance name (e.g., 'HCMC_C101')."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    instances_dir = root / "instances"
    matrices_dir = root / "matrices"

    matrix_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {
        group: _load_matrix_pair(matrices_dir, group) for group in ("C1", "C2", "R", "RC")
    }

    instances: dict[str, Instance] = {}
    for txt_path in sorted(instances_dir.glob("HCMC_*.txt")):
        stem = txt_path.stem
        family = family_of_instance(stem)
        group = matrix_group_for_family(family)
        max_vehicles, capacity, customers = _parse_instance_txt(txt_path)
        distance_m, time_min = matrix_cache[group]
        instances[stem] = Instance(
            name=stem,
            family=family,
            capacity=capacity,
            max_vehicles=max_vehicles,
            customers=customers,
            distance_m=distance_m,
            time_min=time_min,
        )

    if len(instances) != EXPECTED_INSTANCE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_INSTANCE_COUNT} Saigon 300 instances in {instances_dir}, found {len(instances)}."
        )
    return instances
