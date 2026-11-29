
import unittest

from v51r_engine import (
    MatchInput,
    poisson_pmf,
    poisson_cdf,
    remove_vig,
    expected_value_two_way,
    expected_value_three_way,
    score_matrix,
    calculate,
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

    def test_poisson_cdf(self):
        expected = sum(
            poisson_pmf(i, 1.0)
            for i in range(3)
        )
        self.assertAlmostEqual(
            poisson_cdf(2, 1.0),
            expected,
            places=12
        )

    def test_negative_goal_count(self):
        self.assertEqual(poisson_pmf(-1, 2.6), 0.0)
        self.assertEqual(poisson_cdf(-1, 2.6), 0.0)

    def test_over_under_25_sum(self):
        result = calculate(self.match)
        market = result["over_under_2_5"]

        self.assertAlmostEqual(
            market["over_probability"]
            + market["under_probability"],
            1.0,
            places=10
        )

    def test_over_under_30_sum(self):
        result = calculate(self.match)
        market = result["over_under_3_0"]

        total = (
            market["over_win_probability"]
            + market["push_probability"]
            + market["under_win_probability"]
        )

        self.assertAlmostEqual(total, 1.0, places=10)

    def test_three_goals_is_push(self):
        result = calculate(self.match)
        market = result["over_under_3_0"]

        self.assertAlmostEqual(
            market["push_probability"],
            poisson_pmf(3, 2.6),
            places=12
        )

    def test_score_matrix_shape(self):
        result = score_matrix(1.5, 1.1)

        self.assertEqual(len(result["matrix"]), 11)

        for row in result["matrix"]:
            self.assertEqual(len(row), 11)

    def test_score_matrix_and_tail(self):
        result = score_matrix(1.5, 1.1)

        self.assertAlmostEqual(
            result["matrix_probability"]
            + result["tail_probability"],
            1.0,
            places=10
        )

    def test_matrix_matches_analytic_over25(self):
        result = calculate(self.match)
        matrix = result["score_matrix"]

        matrix_over25 = sum(
            matrix["matrix"][h][a]
            for h in range(11)
            for a in range(11)
            if h + a >= 3
        ) + matrix["tail_probability"]

        self.assertAlmostEqual(
            matrix_over25,
            result["over_under_2_5"]["over_probability"],
            places=9
        )

    def test_audit_passes(self):
        result = calculate(self.match)

        self.assertTrue(
            result["audit"]["all_passed"],
            msg=str(result["audit"])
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
        result = remove_vig(2.0, 2.0)

        self.assertAlmostEqual(result["over"], 0.5)
        self.assertAlmostEqual(result["under"], 0.5)

    def test_two_way_ev(self):
        ev = expected_value_two_way(0.5, 2.0)
        self.assertAlmostEqual(ev, 0.0)

    def test_three_way_ev(self):
        ev = expected_value_three_way(
            win=0.4,
            lose=0.4,
            odds=2.0
        )
        self.assertAlmostEqual(ev, 0.0)

    def test_complete_calculation(self):
        result = calculate(self.match)

        self.assertIn("over_under_2_5", result)
        self.assertIn("over_under_3_0", result)
        self.assertIn("score_matrix", result)
        self.assertIn("odds_analysis", result)
        self.assertIn("audit", result)

    def test_model_status_discloses_limitations(self):
        result = calculate(self.match)
        status = result["model_status"]

        self.assertEqual(
            status["500_match_out_of_sample_validation"],
            "Not completed"
        )

        self.assertEqual(
            status["automatic_lambda_estimation"],
            "Not implemented"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
