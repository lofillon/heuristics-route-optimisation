"""Tests for route timing and search moves."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np

import pandas as pd

from bank_robber import (
    annealing_loss_scale,
    BankProblem,
    best_insertion,
    greedy_static,
    greedy_travel_aware,
    simulated_annealing,
    two_opt,
    variable_neighborhood_descent,
    vns,
)
from check_solution import check_solution
from solution import robber_algorithm


def frame(rows: list[tuple[int, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["id", "x_coordinate", "y_coordinate", "money", "time (hr)"],
    )


class EvaluationTests(unittest.TestCase):
    def test_fractional_boolean_and_string_ids_are_invalid(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1)]))
        for bank in (0.5, 0.0, True, "0", None, []):
            with self.subTest(bank=bank):
                self.assertFalse(problem.stats([bank]).valid)
        self.assertTrue(problem.stats([np.int64(0)]).valid)

    def test_strict_time_boundary_matches_checker(self) -> None:
        for hours in (24.0, 24.0 + 1e-10):
            with self.subTest(hours=hours):
                problem = BankProblem(frame([(0, 0, 0, 100, hours)]))
                self.assertEqual(problem.stats([0]).valid, hours <= 24)
                if hours > 24:
                    with self.assertRaises(AssertionError):
                        check_solution([0], problem.df)
                else:
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(check_solution([0], problem.df), 100)

    def test_fractional_dataframe_ids_are_not_truncated(self) -> None:
        with self.assertRaises(ValueError):
            BankProblem(frame([(0.5, 0, 0, 100, 1)]))

    def test_first_bank_has_no_inbound_trip_but_has_escape(self) -> None:
        problem = BankProblem(frame([(0, 30, 40, 1000, 1)]))
        stats = problem.stats([0])
        self.assertAlmostEqual(stats.robbery_time, 1)
        self.assertAlmostEqual(stats.interbank_travel_time, 0)
        self.assertAlmostEqual(stats.escape_time, 5 / 3)
        self.assertAlmostEqual(stats.total_time, 8 / 3)

    def test_order_changes_interbank_and_escape_time(self) -> None:
        problem = BankProblem(
            frame([(0, 0, 0, 100, 0), (1, 30, 0, 100, 0)])
        )
        self.assertAlmostEqual(problem.stats([0, 1]).total_time, 2)
        self.assertAlmostEqual(problem.stats([1, 0]).total_time, 1)

    def test_empty_route_is_valid(self) -> None:
        problem = BankProblem(frame([(0, 1, 1, 100, 1)]))
        stats = problem.stats([])
        self.assertTrue(stats.valid)
        self.assertEqual(stats.money, 0)

    def test_duplicate_and_unknown_ids_are_invalid(self) -> None:
        problem = BankProblem(frame([(0, 1, 1, 100, 1)]))
        self.assertFalse(problem.stats([0, 0]).valid)
        self.assertFalse(problem.stats([1]).valid)

    def test_internal_evaluator_matches_supplied_checker(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 2, 0, 100, 1),
                    (1, 3, 4, 250, 2),
                    (2, 0, 1, 75, 0.5),
                ]
            )
        )
        route = [0, 2, 1]
        with redirect_stdout(io.StringIO()):
            score = check_solution(route, problem.df)
        self.assertEqual(score, problem.stats(route).money)
        self.assertTrue(problem.stats(route).valid)

    def test_append_delta_matches_full_route_evaluation(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 0, 0, 100, 1),
                    (1, 3, 4, 200, 0.5),
                    (2, -2, 1, 300, 0.25),
                ]
            )
        )
        route = [0, 1]
        expected = problem.stats(route + [2]).total_time - problem.stats(route).total_time
        self.assertAlmostEqual(problem.append_delta(route, 2), expected)

    def test_insertion_deltas_match_full_route_evaluation(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 0, 0, 100, 1),
                    (1, 3, 4, 200, 0.5),
                    (2, -2, 1, 300, 0.25),
                    (3, 1, -3, 400, 0.75),
                ]
            )
        )
        route = [0, 1, 3]
        before = problem.stats(route).total_time
        for position in range(len(route) + 1):
            candidate = list(route)
            candidate.insert(position, 2)
            expected = problem.stats(candidate).total_time - before
            self.assertAlmostEqual(
                problem.insertion_delta(route, 2, position),
                expected,
            )


class AlgorithmTests(unittest.TestCase):
    def test_default_submission_runs_selected_vns_budget(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1)]))
        result = vns(problem, [0], None, 0, max_iterations=0)
        with patch("solution.vns", return_value=result) as search:
            self.assertEqual(robber_algorithm(problem.df), [0])
        self.assertEqual(search.call_args.kwargs["seconds"], 60)
        self.assertEqual(search.call_args.kwargs["jitter_strength"], 0.05)

    def test_vns_executes_and_repeats_fixed_iterations(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 1, 0, 200, 2)]))
        first = vns(problem, [0], None, 7, max_iterations=8)
        second = vns(problem, [0], None, 7, max_iterations=8)
        self.assertEqual(first.iterations, 8)
        self.assertEqual(first.route, second.route)
        self.assertEqual(problem.stats(first.route).money, 300)
        self.assertTrue(problem.stats(first.route).valid)

    def test_vns_retains_best_when_reconstruction_is_interrupted(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 0, 0, 200, 1)]))
        with patch("bank_robber.variable_neighborhood_descent", return_value=([0], False)):
            result = vns(problem, [0, 1], None, 0, max_iterations=1)
        self.assertEqual(result.route, [0, 1])

    def test_expired_local_search_preserves_route(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 1, 0, 200, 1)]))
        with patch("bank_robber.time.perf_counter", return_value=10):
            self.assertEqual(two_opt(problem, [0], deadline=9), ([0], False))
            self.assertEqual(best_insertion(problem, [0], deadline=9), ([0], False, False))
            self.assertEqual(variable_neighborhood_descent(problem, [0], deadline=9), ([0], False))
            self.assertEqual(greedy_travel_aware(problem, [0], deadline=9), [0])
        self.assertEqual(vns(problem, [0], 0, 0).iterations, 0)
        self.assertEqual(simulated_annealing(problem, [0], 0, 0).iterations, 0)

    def test_annealing_accepts_loss_and_retains_best(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 0, 0, 200, 1)]))
        proposals = [([0, 1], "insert"), ([0], "delete")]
        with patch("bank_robber.annealing_proposal", side_effect=proposals):
            result = simulated_annealing(problem, [0], None, 0,
                                         initial_temperature=1e12, final_temperature=1e12,
                                         max_iterations=2)
        self.assertEqual(result.route, [0, 1])
        self.assertEqual(result.diagnostics["accepted_worse"], 1)
        self.assertEqual(result.diagnostics["best_improvements"], 1)

    def test_annealing_rejects_cold_loss_and_infeasible_move(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 0, 0, 200, 25)]))
        proposals = [([], "delete"), ([0, 1], "insert")]
        with patch("bank_robber.annealing_proposal", side_effect=proposals):
            result = simulated_annealing(problem, [0], None, 0,
                                         initial_temperature=1e-10, final_temperature=1e-10,
                                         max_iterations=2)
        self.assertEqual(result.route, [0])
        self.assertEqual(sum(result.diagnostics["accepted"].values()), 0)
        self.assertEqual(result.diagnostics["feasible"]["insert"], 0)

    def test_annealing_calibration_uses_feasible_move_losses(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 60000, 1), (1, 0, 0, 100, 25)]))
        proposals = [([], "delete"), ([1], "replace"), ([0, 1], "insert")]
        with patch("bank_robber.annealing_proposal", side_effect=proposals):
            self.assertEqual(annealing_loss_scale(problem, [0], samples=3), 60000)

    def test_annealing_diagnostic_counts_agree(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1), (1, 1, 0, 200, 2)]))
        result = simulated_annealing(problem, [0], None, 3, max_iterations=50)
        self.assertEqual(sum(result.diagnostics["proposals"].values()), result.iterations)
        for move in ("insert", "delete", "replace"):
            self.assertLessEqual(result.diagnostics["accepted"][move], result.diagnostics["feasible"][move])
            self.assertLessEqual(result.diagnostics["feasible"][move], result.diagnostics["proposals"][move])

    def test_search_rejects_invalid_parameters(self) -> None:
        problem = BankProblem(frame([(0, 0, 0, 100, 1)]))
        for temperature in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                simulated_annealing(problem, [0], 0, 0, initial_temperature=temperature)
        with self.assertRaises(ValueError):
            vns(problem, [0], None, 0)
        with self.assertRaises(ValueError):
            robber_algorithm(problem.df, improvement_seconds=-1)

    def test_two_opt_accounts_for_escape_edge(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 0, 0, 10, 0),
                    (1, 30, 0, 10, 0),
                    (2, 0, 1, 10, 0),
                ]
            )
        )
        original = [0, 1, 2]
        improved, complete = two_opt(problem, original)
        self.assertTrue(complete)
        self.assertLess(problem.stats(improved).total_time, problem.stats(original).total_time)

    def test_insertion_finds_feasible_position(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 0, 0, 10, 0),
                    (1, 300, 0, 10, 0),
                    (2, 150, 0, 100, 0),
                ]
            ),
            time_limit=21,
        )
        result, inserted, complete = best_insertion(problem, [0, 1])
        self.assertTrue(complete)
        self.assertTrue(inserted)
        self.assertEqual(result, [0, 2, 1])

    def test_greedy_methods_are_deterministic(self) -> None:
        problem = BankProblem(
            frame(
                [
                    (0, 0, 0, 100, 1),
                    (1, 1, 0, 200, 2),
                    (2, 2, 0, 50, 0.1),
                ]
            )
        )
        self.assertEqual(
            greedy_static(problem, "money"),
            greedy_static(problem, "money"),
        )
        self.assertEqual(
            greedy_travel_aware(problem),
            greedy_travel_aware(problem),
        )

    def test_simulated_annealing_repeats_for_same_seed(self) -> None:
        # Use a fixed number of moves so timing does not affect this test.
        problem = BankProblem(
            frame([(0, 0, 0, 100, 1), (1, 1, 0, 200, 2)])
        )
        first = simulated_annealing(problem, [0], None, 7, max_iterations=30)
        second = simulated_annealing(problem, [0], None, 7, max_iterations=30)
        self.assertEqual(first.route, second.route)
        self.assertEqual(first.iterations, 30)
        self.assertEqual(first.diagnostics, second.diagnostics)

    def test_submission_entry_point_returns_valid_unique_ids(self) -> None:
        data = frame(
            [(0, 0, 0, 100, 1), (1, 1, 0, 200, 2), (2, 2, 0, 50, 0.1)]
        )
        route = robber_algorithm(data, improvement_seconds=0)
        self.assertEqual(len(route), len(set(route)))
        self.assertTrue(BankProblem(data).stats(route).valid)


if __name__ == "__main__":
    unittest.main()
