"""Greedy construction, local search and metaheuristics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd


SPEED = 30.0
TIME_LIMIT = 24.0
EPS = 1e-12
# Reserve a small margin for rounding in incremental time sums.
FEASIBILITY_MARGIN = 1e-9


@dataclass(frozen=True)
class RouteStats:
    money: float
    robbery_time: float
    interbank_travel_time: float
    escape_time: float
    total_time: float
    banks_visited: int
    valid: bool


class BankProblem:

    REQUIRED_COLUMNS = (
        "id",
        "x_coordinate",
        "y_coordinate",
        "money",
        "time (hr)",
    )

    def __init__(
        self,
        df: pd.DataFrame,
        speed: float = SPEED,
        time_limit: float = TIME_LIMIT,
    ) -> None:
        missing = [column for column in self.REQUIRED_COLUMNS if column not in df]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if not all(math.isfinite(v) and v > 0 for v in (speed, time_limit)):
            raise ValueError("speed and time_limit must be finite and positive")

        self.df = df.reset_index(drop=True).copy()
        self.ids = self.df["id"].to_numpy()
        expected = np.arange(len(self.df))
        if not np.array_equal(self.ids, expected):
            raise ValueError(
                "The supplied checker treats route IDs as DataFrame row positions; "
                "the id column must thus equal 0, 1, ..., n-1."
            )
        self.ids = expected
        self.x = self.df["x_coordinate"].to_numpy(dtype=float)
        self.y = self.df["y_coordinate"].to_numpy(dtype=float)
        self.money = self.df["money"].to_numpy(dtype=float)
        self.robbery = self.df["time (hr)"].to_numpy(dtype=float)
        if not all(
            np.all(np.isfinite(values))
            for values in (self.x, self.y, self.money, self.robbery)
        ):
            raise ValueError("Bank data must contain only finite numeric values")
        if np.any(self.money < 0) or np.any(self.robbery < 0):
            raise ValueError("Money and robbery times must be non-negative")
        self.speed = float(speed)
        self.time_limit = float(time_limit)
        self.escape = np.hypot(self.x, self.y) / self.speed

    def distance_time(self, a: int, b: int) -> float:
        return math.hypot(self.x[a] - self.x[b], self.y[a] - self.y[b]) / self.speed

    def stats(self, route: Sequence[int]) -> RouteStats:
        route = list(route)
        ids_valid = (
            all(isinstance(bank, (int, np.integer)) and not isinstance(bank, (bool, np.bool_)) for bank in route)
            and len(route) == len(set(route))
            and all(0 <= bank < len(self.ids) for bank in route)
        )
        if not ids_valid:
            return RouteStats(0, 0, 0, 0, math.inf, len(route), False)
        if not route:
            return RouteStats(0, 0, 0, 0, 0, 0, True)

        array = np.asarray(route, dtype=int)
        robbery_time = float(self.robbery[array].sum())
        travel = 0.0
        if len(array) > 1:
            travel = float(
                np.hypot(
                    np.diff(self.x[array]),
                    np.diff(self.y[array]),
                ).sum()
                / self.speed
            )
        escape = float(self.escape[array[-1]])
        total = robbery_time + travel + escape
        # Use the checker's subtraction order at the time boundary.
        remaining = self.time_limit
        previous = route[0]
        for bank in route:
            remaining -= self.robbery[bank]
            remaining -= self.distance_time(previous, bank)
            previous = bank
        remaining -= math.hypot(self.x[route[-1]], self.y[route[-1]]) / self.speed
        return RouteStats(
            money=float(self.money[array].sum()),
            robbery_time=robbery_time,
            interbank_travel_time=travel,
            escape_time=escape,
            total_time=total,
            banks_visited=len(route),
            valid=remaining >= 0,
        )

    def append_delta(self, route: Sequence[int], bank: int) -> float:
        if not route:
            return float(self.robbery[bank] + self.escape[bank])
        last = route[-1]
        return float(
            self.robbery[bank]
            + self.distance_time(last, bank)
            + self.escape[bank]
            - self.escape[last]
        )

    def insertion_delta(self, route: Sequence[int], bank: int, position: int) -> float:
        """Extra time for inserting a bank before position."""
        m = len(route)
        if not 0 <= position <= m:
            raise IndexError("invalid insertion position")
        delta = float(self.robbery[bank])
        if m == 0:
            return delta + float(self.escape[bank])
        if position == 0:
            return delta + self.distance_time(bank, route[0])
        previous = route[position - 1]
        if position == m:
            return (
                delta
                + self.distance_time(previous, bank)
                + float(self.escape[bank] - self.escape[previous])
            )
        following = route[position]
        return (
            delta
            + self.distance_time(previous, bank)
            + self.distance_time(bank, following)
            - self.distance_time(previous, following)
        )


def is_better(
    candidate: Sequence[int],
    incumbent: Sequence[int],
    problem: BankProblem,
) -> bool:
    a = problem.stats(candidate)
    b = problem.stats(incumbent)
    if not a.valid:
        return False
    if not b.valid:
        return True
    if a.money > b.money + EPS:
        return True
    return abs(a.money - b.money) <= EPS and a.total_time < b.total_time - EPS


def greedy_static(problem: BankProblem, criterion: str) -> list[int]:
    if criterion == "money":
        score = problem.money
    elif criterion == "money_per_robbery":
        score = np.divide(
            problem.money,
            problem.robbery,
            out=np.full_like(problem.money, np.inf),
            where=problem.robbery > 0,
        )
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    # Sort by descending score, then bank ID.
    order = np.lexsort((problem.ids, -score))
    route: list[int] = []
    total = 0.0
    for raw_bank in order:
        bank = int(raw_bank)
        delta = problem.append_delta(route, bank)
        if total + delta <= problem.time_limit - FEASIBILITY_MARGIN:
            route.append(bank)
            total += delta
    return route


def greedy_travel_aware(
    problem: BankProblem,
    initial_route: Sequence[int] = (),
    rng: random.Random | None = None,
    jitter_strength: float = 0.1,
    deadline: float | None = None,
) -> list[int]:
    """Append feasible banks using money / (robbery + inbound travel)."""
    if jitter_strength < 0:
        raise ValueError("jitter_strength must be non-negative")
    route = list(initial_route)
    selected = np.zeros(len(problem.ids), dtype=bool)
    if route:
        selected[np.asarray(route, dtype=int)] = True
    total = problem.stats(route).total_time

    while deadline is None or time.perf_counter() < deadline:
        candidates = np.flatnonzero(~selected)
        if len(candidates) == 0:
            break
        if route:
            inbound = (
                np.hypot(
                    problem.x[candidates] - problem.x[route[-1]],
                    problem.y[candidates] - problem.y[route[-1]],
                )
                / problem.speed
            )
        else:
            inbound = np.zeros(len(candidates))
        denominator = problem.robbery[candidates] + inbound
        scores = np.divide(
            problem.money[candidates],
            denominator,
            out=np.full(len(candidates), np.inf),
            where=denominator > 0,
        )
        if rng is None:
            order = np.lexsort((candidates, -scores))
        else:
            # Perturb scores to vary the reconstruction.
            jitter = np.asarray(
                [
                    rng.uniform(1.0 - jitter_strength, 1.0 + jitter_strength)
                    for _ in candidates
                ]
            )
            order = np.lexsort((candidates, -(scores * jitter)))

        added = False
        for index in order:
            if deadline is not None and time.perf_counter() >= deadline:
                return route
            bank = int(candidates[index])
            delta = problem.append_delta(route, bank)
            if total + delta <= problem.time_limit - FEASIBILITY_MARGIN:
                route.append(bank)
                selected[bank] = True
                total += delta
                added = True
                break
        if not added:
            break
    return route


def two_opt(
    problem: BankProblem,
    route: Sequence[int],
    deadline: float | None = None,
) -> tuple[list[int], bool]:
    """Best-improvement path 2-opt, accounting for the final escape edge."""
    result = list(route)
    completed = True
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            return result, False
        best_delta = -EPS
        best_pair: tuple[int, int] | None = None
        m = len(result)
        if m < 2:
            break
        route_array = np.asarray(result, dtype=int)
        route_x = problem.x[route_array]
        route_y = problem.y[route_array]
        distances = (
            np.hypot(
                route_x[:, None] - route_x[None, :],
                route_y[:, None] - route_y[None, :],
            )
            / problem.speed
        )
        for i in range(m - 1):
            if deadline is not None and time.perf_counter() >= deadline:
                return result, False
            js = np.arange(i + 1, m)
            old_left = distances[i - 1, i] if i else 0.0
            new_left = distances[i - 1, js] if i else np.zeros(len(js))
            deltas = np.empty(len(js))
            non_final = js < m - 1
            if np.any(non_final):
                j_values = js[non_final]
                deltas[non_final] = (
                    new_left[non_final]
                    + distances[i, j_values + 1]
                    - old_left
                    - distances[j_values, j_values + 1]
                )
            if not np.all(non_final):
                deltas[~non_final] = (
                    new_left[~non_final]
                    + problem.escape[result[i]]
                    - old_left
                    - problem.escape[result[-1]]
                )
            offset = int(np.argmin(deltas))
            delta = float(deltas[offset])
            if delta < best_delta:
                best_delta = delta
                best_pair = (i, int(js[offset]))
        if best_pair is None:
            break
        i, j = best_pair
        result[i : j + 1] = reversed(result[i : j + 1])
    return result, completed


def best_insertion(
    problem: BankProblem,
    route: Sequence[int],
    deadline: float | None = None,
) -> tuple[list[int], bool, bool]:
    """Insert the richest feasible bank at its least-time position."""
    result = list(route)
    if deadline is not None and time.perf_counter() >= deadline:
        return result, False, False
    selected = set(result)
    order = np.lexsort((problem.ids, -problem.money))
    total = problem.stats(result).total_time
    route_array = np.asarray(result, dtype=int)
    for raw_bank in order:
        if deadline is not None and time.perf_counter() >= deadline:
            return result, False, False
        bank = int(raw_bank)
        if bank in selected:
            continue
        if not result:
            deltas = np.asarray([problem.robbery[bank] + problem.escape[bank]])
        else:
            m = len(result)
            deltas = np.empty(m + 1)
            distances_to_bank = (
                np.hypot(
                    problem.x[route_array] - problem.x[bank],
                    problem.y[route_array] - problem.y[bank],
                )
                / problem.speed
            )
            deltas[0] = problem.robbery[bank] + distances_to_bank[0]
            if m > 1:
                old_edges = (
                    np.hypot(
                        np.diff(problem.x[route_array]),
                        np.diff(problem.y[route_array]),
                    )
                    / problem.speed
                )
                deltas[1:m] = (
                    problem.robbery[bank]
                    + distances_to_bank[:-1]
                    + distances_to_bank[1:]
                    - old_edges
                )
            deltas[m] = (
                problem.robbery[bank]
                + distances_to_bank[-1]
                + problem.escape[bank]
                - problem.escape[result[-1]]
            )
        best_position = int(np.argmin(deltas))
        best_delta = float(deltas[best_position])
        if total + best_delta <= problem.time_limit - FEASIBILITY_MARGIN:
            result.insert(best_position, bank)
            return result, True, True
    return result, False, True


def variable_neighborhood_descent(
    problem: BankProblem,
    route: Sequence[int],
    deadline: float | None = None,
) -> tuple[list[int], bool]:
    """Alternate complete 2-opt and insertion scans until locally optimal."""
    result = list(route)
    while True:
        result, complete = two_opt(problem, result, deadline)
        if not complete:
            return result, False
        result, inserted, complete = best_insertion(problem, result, deadline)
        if not complete:
            return result, False
        if not inserted:
            return result, True


@dataclass
class SearchResult:
    route: list[int]
    iterations: int
    time_to_best: float
    local_optimum: bool
    diagnostics: dict[str, object] = field(default_factory=dict)


def search_deadline(seconds: float | None, max_iterations: int | None) -> float | None:
    """Validate search limits and set the deadline."""
    if max_iterations is not None and (
        isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0
    ):
        raise ValueError("max_iterations must be a non-negative integer")
    if seconds is None:
        if max_iterations is None:
            raise ValueError("Provide seconds or max_iterations")
        return None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and non-negative")
    return time.perf_counter() + seconds


def vns(
    problem: BankProblem,
    initial: Sequence[int],
    seconds: float | None,
    seed: int,
    magnitudes: Sequence[int] = (1, 3, 5),
    jitter_strength: float = 0.1,
    *,
    max_iterations: int | None = None,
) -> SearchResult:
    rng = random.Random(seed)
    started = time.perf_counter()
    deadline = search_deadline(seconds, max_iterations)
    if not magnitudes or any(not isinstance(k, int) or k <= 0 for k in magnitudes):
        raise ValueError("magnitudes must contain positive integers")
    if not math.isfinite(jitter_strength) or not 0 <= jitter_strength <= 1:
        raise ValueError("jitter_strength must be between zero and one")
    incumbent = list(initial)
    if not problem.stats(incumbent).valid:
        raise ValueError("Initial route must be valid")
    time_to_best = 0.0
    iterations = 0
    k = 0
    while incumbent and (max_iterations is None or iterations < max_iterations):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        magnitude = min(magnitudes[k], len(incumbent))
        removed_positions = set(rng.sample(range(len(incumbent)), magnitude))
        shaken = [
            bank for position, bank in enumerate(incumbent)
            if position not in removed_positions
        ]
        rebuilt = greedy_travel_aware(
            problem, shaken, rng=rng, jitter_strength=jitter_strength, deadline=deadline,
        )
        candidate, _ = variable_neighborhood_descent(problem, rebuilt, deadline)
        iterations += 1
        if is_better(candidate, incumbent, problem):
            incumbent = candidate
            time_to_best = time.perf_counter() - started
            k = 0
        else:
            k = (k + 1) % len(magnitudes)
    return SearchResult(incumbent, iterations, time_to_best, False)


def annealing_proposal(
    problem: BankProblem,
    current: Sequence[int],
    rng: random.Random,
    proposal_mode: str = "guided",
) -> tuple[list[int], str] | None:
    """Propose an insertion, deletion or replacement."""
    selected = np.zeros(len(problem.ids), dtype=bool)
    selected[list(current)] = True
    unvisited = np.flatnonzero(~selected)
    moves = (["insert"] if len(unvisited) else []) + (["delete"] if current else [])
    if current and len(unvisited):
        moves.append("replace")
    if not moves:
        return None
    move = rng.choice(moves)
    candidate = list(current)
    if move == "delete":
        candidate.pop(rng.randrange(len(candidate)))
        return candidate, move
    if proposal_mode == "uniform":
        bank = int(rng.choice(unvisited))
        if move == "insert":
            candidate.insert(rng.randrange(len(candidate) + 1), bank)
        else:
            candidate[rng.randrange(len(candidate))] = bank
        return candidate, move
    if move == "replace":
        candidate.pop(rng.randrange(len(candidate)))
    # Rank banks from a random anchor, then find the best insertion position.
    inbound = np.zeros(len(unvisited))
    if candidate:
        anchor = rng.choice(candidate)
        inbound = np.hypot(problem.x[unvisited] - problem.x[anchor],
                           problem.y[unvisited] - problem.y[anchor]) / problem.speed
    denominator = problem.robbery[unvisited] + inbound
    scores = np.divide(problem.money[unvisited], denominator,
                       out=np.full(len(unvisited), np.inf), where=denominator > 0)
    order = np.lexsort((unvisited, -scores))
    bank = int(unvisited[rng.choice(order[:64])])
    position = min(range(len(candidate) + 1),
                   key=lambda pos: problem.insertion_delta(candidate, bank, pos))
    candidate.insert(position, bank)
    return candidate, move


def annealing_loss_scale(
    problem: BankProblem,
    initial: Sequence[int],
    seed: int = 0,
    samples: int = 128,
    proposal_mode: str = "guided",
    deadline: float | None = None,
) -> float:
    """Estimate a typical reward loss from feasible moves."""
    rng = random.Random(seed)
    original = problem.stats(initial).money
    losses = []
    for _ in range(samples):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        proposal = annealing_proposal(problem, initial, rng, proposal_mode)
        if proposal is None:
            break
        stats = problem.stats(proposal[0])
        loss = original - stats.money
        if stats.valid and loss > 0:
            losses.append(loss)
    if losses:
        return float(np.median(losses))
    # Empty routes and zero-value routes may have no worsening move.
    positive = problem.money[list(initial)] if initial else problem.money
    positive = positive[positive > 0]
    return float(np.median(positive)) if len(positive) else 1.0


def simulated_annealing(
    problem: BankProblem,
    initial: Sequence[int],
    seconds: float | None,
    seed: int,
    initial_temperature: float | None = None,
    final_temperature: float | None = None,
    *,
    max_iterations: int | None = None,
    initial_acceptance_probability: float = 0.5,
    final_acceptance_probability: float = 0.01,
    proposal_mode: str = "guided",
) -> SearchResult:
    rng = random.Random(seed)
    started = time.perf_counter()
    deadline = search_deadline(seconds, max_iterations)
    if proposal_mode not in ("guided", "uniform"):
        raise ValueError("Unknown proposal mode")
    for probability in (initial_acceptance_probability, final_acceptance_probability):
        if not math.isfinite(probability) or not 0 < probability < 1:
            raise ValueError("Acceptance probabilities must be between zero and one")
    for temperature in (initial_temperature, final_temperature):
        if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Temperatures must be finite and positive")
    current = list(initial)
    current_stats = problem.stats(current)
    if not current_stats.valid:
        raise ValueError("Initial route must be valid")
    best = list(current)
    time_to_best = 0.0
    iterations = 0
    diagnostics: dict[str, object] = {
        "proposal_mode": proposal_mode,
        "proposals": {move: 0 for move in ("insert", "delete", "replace")},
        "feasible": {move: 0 for move in ("insert", "delete", "replace")},
        "accepted": {move: 0 for move in ("insert", "delete", "replace")},
        "accepted_worse": 0,
        "best_improvements": 0,
    }
    if max_iterations == 0 or (deadline is not None and time.perf_counter() >= deadline):
        return SearchResult(best, 0, 0.0, False, diagnostics)
    typical_loss = None
    if initial_temperature is None or final_temperature is None:
        typical_loss = annealing_loss_scale(problem, initial, seed, proposal_mode=proposal_mode, deadline=deadline)
    t0 = initial_temperature if initial_temperature is not None else -typical_loss / math.log(initial_acceptance_probability)
    t1 = final_temperature if final_temperature is not None else -typical_loss / math.log(final_acceptance_probability)
    diagnostics.update(loss_scale=typical_loss, initial_temperature=t0, final_temperature=t1)
    while max_iterations is None or iterations < max_iterations:
        now = time.perf_counter()
        if deadline is not None and now >= deadline:
            break
        fraction = (now - started) / max(seconds, EPS) if seconds is not None else iterations / max_iterations
        temperature = t0 * ((t1 / t0) ** min(1.0, fraction))
        proposal = annealing_proposal(problem, current, rng, proposal_mode)
        if proposal is None:
            break
        candidate, move = proposal
        diagnostics["proposals"][move] += 1
        candidate_stats = problem.stats(candidate)
        iterations += 1
        if not candidate_stats.valid:
            continue
        diagnostics["feasible"][move] += 1
        delta_cost = current_stats.money - candidate_stats.money
        accepted = delta_cost <= 0 or rng.random() < math.exp(-delta_cost / temperature)
        if accepted:
            diagnostics["accepted"][move] += 1
            diagnostics["accepted_worse"] += int(delta_cost > 0)
            current = candidate
            current_stats = candidate_stats
            if is_better(current, best, problem):
                best = list(current)
                time_to_best = time.perf_counter() - started
                diagnostics["best_improvements"] += 1
    return SearchResult(best, iterations, time_to_best, False, diagnostics)


Algorithm = Callable[[BankProblem], list[int]]


def deterministic_methods(problem: BankProblem) -> Iterable[tuple[str, list[int], bool]]:
    richest = greedy_static(problem, "money")
    ratio = greedy_static(problem, "money_per_robbery")
    travel = greedy_travel_aware(problem)
    reordered, complete_2opt = two_opt(problem, travel)
    improved, local_optimum = variable_neighborhood_descent(problem, reordered)
    yield "Richest feasible bank first", richest, False
    yield "Money / robbery time", ratio, False
    yield "Money / (robbery + travel time)", travel, False
    yield "Travel-aware greedy + 2-opt", reordered, complete_2opt
    yield "Travel-aware greedy + 2-opt + insertion", improved, local_optimum
