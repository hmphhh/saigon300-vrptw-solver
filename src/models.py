"""Shared immutable data models for the Saigon 300 VRPTW implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Customer:
    """Single node in a VRPTW instance (customer_id == 0 is the depot)."""

    customer_id: int
    x_utm: float
    y_utm: float
    lat: float
    lon: float
    demand: float
    ready: float
    due: float
    service: float


@dataclass(frozen=True)
class Instance:
    """Complete VRPTW instance with directed OSRM distance and travel-time matrices."""

    name: str
    family: str
    capacity: float
    max_vehicles: int
    customers: dict[int, Customer]
    distance_m: np.ndarray  # shape (N, N), meters, asymmetric
    time_min: np.ndarray  # shape (N, N), minutes (= seconds / 60), asymmetric


@dataclass(frozen=True)
class RouteMetrics:
    """Feasibility and cost evaluation for a single route [0, ..., 0]."""

    feasible: bool
    distance_m: float
    travel_time_min: float
    load: float
    finish_time_min: float
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SolutionMetrics:
    """Feasibility and lexicographic objective metrics for a full VRPTW solution."""

    feasible: bool
    vehicles: int
    distance_km: float
    travel_time_min: float
    served_customers: int
    expected_customers: int
    errors: tuple[str, ...] = ()
