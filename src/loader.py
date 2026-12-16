"""Dataset loader for Saigon 300 instances and asymmetric OSRM matrices (Person 1)."""

from __future__ import annotations

from pathlib import Path

from src.models import Instance

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


def family_of_instance(instance_name: str) -> str:
    """Return one of C1, C2, R1, R2, RC1, RC2 for an instance name like HCMC_C101."""
    raise NotImplementedError("Person 1: implement family_of_instance in feat/data-compare")


def matrix_group_for_family(family: str) -> str:
    """Map instance family to matrix group: C1->C1, C2->C2, R1/R2->R, RC1/RC2->RC."""
    raise NotImplementedError("Person 1: implement matrix_group_for_family in feat/data-compare")


def load_instance(name: str, repo_root: Path | None = None) -> Instance:
    """Load one Saigon 300 instance from instances/ and its asymmetric matrices from matrices/.

    Note: Distance_Matrix_*.csv is in meters; Time_Matrix_*.csv is in seconds and must be
    divided by 60.0 to convert to minutes.
    """
    raise NotImplementedError("Person 1: implement load_instance in feat/data-compare")


def load_all_instances(repo_root: Path | None = None) -> dict[str, Instance]:
    """Load all 56 Saigon 300 instances keyed by instance name (e.g., 'HCMC_C101')."""
    raise NotImplementedError("Person 1: implement load_all_instances in feat/data-compare")
