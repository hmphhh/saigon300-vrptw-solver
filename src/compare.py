"""Run BIH across all 56 Saigon 300 instances and compare against paper Tables 6-7 (Person 1)."""

from __future__ import annotations

from pathlib import Path


def run_comparison(
    repo_root: Path | None = None,
    output_dir: Path | None = None,
    limit: int = 0,
) -> None:
    """Solve Saigon 300 instances with src.bih.solve_bih and export comparison tables."""
    raise NotImplementedError("Person 1: implement run_comparison in feat/data-compare")


def main() -> int:
    raise NotImplementedError("Person 1: implement CLI entrypoint in feat/data-compare")


if __name__ == "__main__":
    raise SystemExit(main())
