"""Build a bank route."""

from __future__ import annotations

import math

import pandas as pd

from bank_robber import (
    BankProblem,
    greedy_travel_aware,
    variable_neighborhood_descent,
    vns,
)


def robber_algorithm(
    df: pd.DataFrame,
    improvement_seconds: float = 60.0,
    seed: int = 0,
) -> list[int]:
    """Build a route with greedy construction, local search and VNS.

    VNS runs for improvement_seconds after construction and local search.
    """
    if not math.isfinite(improvement_seconds) or improvement_seconds < 0:
        raise ValueError("improvement_seconds must be finite and non-negative")
    problem = BankProblem(df)
    initial = greedy_travel_aware(problem)
    route, _ = variable_neighborhood_descent(problem, initial)
    if improvement_seconds > 0:
        route = vns(
            problem,
            route,
            seconds=improvement_seconds,
            seed=seed,
            magnitudes=(1, 3, 5),
            jitter_strength=0.05,
        ).route
    if not problem.stats(route).valid:
        raise RuntimeError("Search returned an invalid route")
    return route
