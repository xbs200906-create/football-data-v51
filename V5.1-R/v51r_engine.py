
"""
V5.1-R Experimental 0.2
Football Over/Under Probability Engine

说明：
1. 本程序是独立泊松分布实验基线。
2. 不代表原版V5.1的完整55项指标模型。
3. 不自动采集比赛数据，也不自动估算lambda。
4. lambda必须由经过核验的数据分析提供。
5. 尚未完成500场样本外验证，不代表已验证盈利。
"""

from dataclasses import dataclass, asdict
from math import exp, factorial, isclose
from typing import Optional


VERSION = "V5.1-R Experimental 0.2"

ALLOWED_COMPETITIONS = {
    "英超",
    "西甲",
    "德甲",
    "意甲",
    "法甲",
    "欧冠",
    "欧联",
}


@dataclass
class MatchInput:
    home_team: str
    away_team: str
    competition: str
    kickoff: str
    data_cutoff: str
    lambda_home: float
    lambda_away: float
    over25_odds: Optional[float] = None
    under25_odds: Optional[float] = None
    over30_odds: Optional[float] = None
    under30_odds: Optional[float] = None


def validate_match(match: MatchInput):
    if match.competition not in ALLOWED_COMPETITIONS:
        raise ValueError(
            f"不支持的赛事：{match.competition}"
        )

    if not match.home_team or not match.away_team:
        raise ValueError("主队和客队名称不能为空")

    if match.lambda_home <= 0 or match.lambda_away <= 0:
        raise ValueError("lambda必须大于0")

    odds_pairs = [
        (match.over25_odds, match.under25_odds, "2.5"),
        (match.over30_odds, match.under30_odds, "3.0"),
    ]

    for over_odds, under_odds, label in odds_pairs:
        if (over_odds is None) != (under_odds is None):
            raise ValueError(
                f"{label}盘口必须同时提供大小两边赔率"
            )

        if over_odds is not None:
            if over_odds <= 1 or under_odds <= 1:
                raise ValueError("赔率必须大于1")


def poisson_pmf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0
    if lam < 0:
        raise ValueError("lambda不能小于0")

    return exp(-lam) * (lam ** k) / factorial(k)


def poisson_cdf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0

    return sum(
        poisson_pmf(i, lam)
        for i in range(k + 1)
    )


def remove_vig(over_odds: float, under_odds: float):
    over_raw = 1.0 / over_odds
    under_raw = 1.0 / under_odds
    total = over_raw + under_raw

    return {
        "over": over_raw / total,
        "under": under_raw / total,
        "overround": total - 1.0,
    }


def expected_value_two_way(probability: float, odds: float):
    return probability * (odds - 1.0) - (1.0 - probability)


def expected_value_three_way(win: float, lose: float, odds: float):
    # 走水不盈利也不亏损
    return win * (odds - 1.0) - lose


def score_matrix(lambda_home: float, lambda_away: float):
    matrix = []

    for home_goals in range(11):
        row = []

        for away_goals in range(11):
            probability = (
                poisson_pmf(home_goals, lambda_home)
                * poisson_pmf(away_goals, lambda_away)
            )
            row.append(probability)

        matrix.append(row)

    matrix_probability = sum(
        sum(row) for row in matrix
    )

    tail_probability = 1.0 - matrix_probability

    return {
        "matrix": matrix,
        "matrix_probability": matrix_probability,
        "tail_probability": tail_probability,
    }


def calculate(match: MatchInput):
    validate_match(match)

    lambda_total = match.lambda_home + match.lambda_away

    # 2.5盘口：总进球0、1、2为小球
    under25 = poisson_cdf(2, lambda_total)
    over25 = 1.0 - under25

    # 3.0盘口：0、1、2球小球全赢；
    # 3球走水；4球及以上大球全赢
    under30_win = poisson_cdf(2, lambda_total)
    push30 = poisson_pmf(3, lambda_total)
    over30_win = 1.0 - poisson_cdf(3, lambda_total)

    matrix_result = score_matrix(
        match.lambda_home,
        match.lambda_away,
    )

    result = {
        "version": VERSION,
        "match": {
            "home_team": match.home_team,
            "away_team": match.away_team,
            "competition": match.competition,
            "kickoff": match.kickoff,
            "data_cutoff": match.data_cutoff,
        },
        "lambda": {
            "home": match.lambda_home,
            "away": match.lambda_away,
            "total": lambda_total,
        },
        "over_under_2_5": {
            "over_probability": over25,
            "under_probability": under25,
            "probability_sum": over25 + under25,
        },
        "over_under_3_0": {
            "over_win_probability": over30_win,
            "push_probability": push30,
            "under_win_probability": under30_win,
            "probability_sum": (
                over30_win + push30 + under30_win
            ),
        },
        "score_matrix": matrix_result,
        "odds_analysis": {},
        "audit": {},
        "model_status": {
            "engine": "Independent Poisson baseline",
            "original_v51_55_indicators": "Not restored",
            "automatic_data_collection": "Not implemented",
            "automatic_lambda_estimation": "Not implemented",
            "dixon_coles": "Not enabled",
            "bivariate_poisson": "Not enabled",
            "500_match_out_of_sample_validation": "Not completed",
        },
    }

    if match.over25_odds is not None:
        fair25 = remove_vig(
            match.over25_odds,
            match.under25_odds,
        )

        result["odds_analysis"]["2.5"] = {
            "market_no_vig": fair25,
            "over_ev": expected_value_two_way(
                over25, match.over25_odds
            ),
            "under_ev": expected_value_two_way(
                under25, match.under25_odds
            ),
        }

    if match.over30_odds is not None:
        fair30 = remove_vig(
            match.over30_odds,
            match.under30_odds,
        )

        result["odds_analysis"]["3.0"] = {
            "market_no_vig_conditional_on_no_push": fair30,
            "over_ev": expected_value_three_way(
                over30_win,
                under30_win,
                match.over30_odds,
            ),
            "under_ev": expected_value_three_way(
                under30_win,
                over30_win,
                match.under30_odds,
            ),
            "over_fair_odds": (
                1.0 + under30_win / over30_win
                if over30_win > 0 else None
            ),
            "under_fair_odds": (
                1.0 + over30_win / under30_win
                if under30_win > 0 else None
            ),
        }

    # 数学审计
    matrix_total = matrix_result["matrix_probability"]
    tail = matrix_result["tail_probability"]

    audit = {
        "over_under_2_5_sum_is_1": isclose(
            over25 + under25, 1.0, abs_tol=1e-10
        ),
        "over_under_3_0_sum_is_1": isclose(
            over30_win + push30 + under30_win,
            1.0,
            abs_tol=1e-10,
        ),
        "matrix_plus_tail_is_1": isclose(
            matrix_total + tail,
            1.0,
            abs_tol=1e-10,
        ),
        "matrix_matches_analytic_2_5": isclose(
            sum(
                matrix_result["matrix"][h][a]
                for h in range(11)
                for a in range(11)
                if h + a >= 3
            ) + (
                1.0 - matrix_total
            ),
            over25,
            abs_tol=1e-9,
        ),
    }

    audit["all_passed"] = all(audit.values())
    result["audit"] = audit

    return result


if __name__ == "__main__":
    # 以下仅用于演示程序运行，不是真实比赛预测
    demo = MatchInput(
        home_team="演示主队",
        away_team="演示客队",
        competition="英超",
        kickoff="示例时间",
        data_cutoff="示例数据截止时间",
        lambda_home=1.50,
        lambda_away=1.10,
        over25_odds=1.90,
        under25_odds=1.95,
        over30_odds=2.50,
        under30_odds=1.55,
    )

    output = calculate(demo)

    print("版本：", output["version"])
    print("比赛：", output["match"])
    print("双方lambda：", output["lambda"])
    print("大小2.5：", output["over_under_2_5"])
    print("大小3.0：", output["over_under_3_0"])
    print("赔率分析：", output["odds_analysis"])
    print("数学审计：", output["audit"])
    print("模型状态：", output["model_status"])
