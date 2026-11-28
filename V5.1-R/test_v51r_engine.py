
import unittest

from v51r_engine import (
    MatchInput,
    poisson_pmf,
    poisson_cdf,
    calculate_goal_probabilities,
    build_score_matrix,
    mathematical_audit,
    calculate,
    remove_vig_two_way,
)


class TestV51REngine(unittest.TestCase):

    def setUp(self):
        self.match = MatchInput(
            home_team="测试主队",
            away_team="测试客队",
            competition="英超",
            kickoff="2026-11-29",
            data_cutoff="2026-11-29",
            lambda_home=1.50,
            lambda_away=1.10,
            over25_odds=1.90,
            under25_odds=1.95,
            over30_odds=2.20,
            under30_odds=1.70,
        )

    def test_poisson_probability(self):
        total = sum(
            poisson_pmf(i, 2.6)
            for i in range(100)
        )
        self.assertAlmostEqual(total, 1.0, places=10)

    def test_cdf(self):
        self.assertAlmostEqual(
            poisson_cdf(2, 1.0),
            sum(poisson_pmf(i, 1.0) for i in range(3)),
            places=12
        )

    def test_over_under_25_sum(self):
        result = calculate_goal_probabilities(1.5, 1.1)

        self.assertAlmostEqual(
            result["over25"] + result["under25"],
            1.0,
            places=10
        )

    def test_over_under_30_sum(self):
        result = calculate_goal_probabilities(1.5, 1.1)

        total = (
            result["over30_win"]
            + result["push30"]
            + result["under30_win"]
        )

        self.assertAlmostEqual(total, 1.0, places=10)

    def test_three_goals_is_push(self):
        result = calculate_goal_probabilities(1.5, 1.1)

        self.assertGreater(result["push30"], 0)
        self.assertAlmostEqual(
            result["push30"],
            poisson_pmf(3, 2.6),
            places=12
        )

    def test_score_matrix_and_tail(self):
        result = build_score_matrix(1.5, 1.1)

        total = (
            result["matrix_total"]
            + result["tail_probability"]
        )

        self.assertAlmostEqual(total, 1.0, places=10)

    def test_matrix_matches_analytic(self):
        analytic = calculate_goal_probabilities(1.5, 1.1)
        matrix = build_score_matrix(1.5, 1.1)

        audit = mathematical_audit(analytic, matrix)

        self.assertTrue(
            audit["passed"],
            msg=str(audit["errors"])
        )

    def test_reject_unsupported_competition(self):
        self.match.competition = "欧协联"

        with self.assertRaises(ValueError):
            calculate(self.match)

    def test_reject_invalid_lambda(self):
        self.match.lambda_home = 0

        with self.assertRaises(ValueError):
            calculate(self.match)

    def test_reject_incomplete_odds_pair(self):
        self.match.under25_odds = None

        with self.assertRaises(ValueError):
            calculate(self.match)

    def test_reject_invalid_odds(self):
        self.match.over25_odds = 1.0

        with self.assertRaises(ValueError):
            calculate(self.match)

    def test_remove_vig(self):
        result = remove_vig_two_way(2.0, 2.0)

        self.assertAlmostEqual(
            result["over_probability"],
            0.5
        )

        self.assertAlmostEqual(
            result["under_probability"],
            0.5
        )

    def test_complete_calculation(self):
        result = calculate(self.match)

        self.assertIn("3.0", result["markets"])
        self.assertIn("2.5", result["markets"])

        self.assertTrue(
            result["mathematical_audit"]["passed"]
        )

    def test_three_goal_push_not_counted_as_win(self):
        result = calculate_goal_probabilities(1.5, 1.1)

        self.assertAlmostEqual(
            result["over30_win"],
            1.0 - poisson_cdf(3, 2.6),
            places=12
        )

        self.assertAlmostEqual(
            result["under30_win"],
            poisson_cdf(2, 2.6),
            places=12
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
