import numpy as np
import pandas as pd

from experiments.analysis.allocation_share_model import (
    _prepare_share_df,
    filter_valid_allocations,
    fit_allocation_share_model,
)


def _softmax(values: np.ndarray) -> np.ndarray:
    scaled = values - values.max()
    exp_values = np.exp(scaled)
    return exp_values / exp_values.sum()


def _build_allocation_table(
    coefficients: dict[str, float], rng: np.random.Generator, *, n_sets: int, set_size: int = 5
) -> pd.DataFrame:
    project_ids = [f"P{i:02d}" for i in range(set_size)]
    rows = []

    for trial in range(1, n_sets + 1):
        perm = rng.permutation(project_ids)
        utilities = []
        alternatives = []

        for position, project_id in enumerate(perm):
            goal = float(rng.lognormal(mean=7.0, sigma=0.5))
            pledged = float(rng.lognormal(mean=7.5, sigma=0.6))
            backers = int(rng.poisson(lam=50))
            percent_funded = float(rng.normal(loc=150, scale=60))
            days_left = float(rng.uniform(1, 30))
            staff_pick = bool(rng.random() < 0.3)
            all_or_nothing = bool(rng.random() < 0.5)
            story_word_count = float(rng.normal(loc=500, scale=150))

            log_goal = np.log(max(goal, 1))
            log_pledged = np.log(max(pledged, 1))
            log_backers = np.log(backers + 1)

            utility = (
                coefficients["position_in_experiment"] * position
                + coefficients["log_goal"] * log_goal
                + coefficients["log_pledged"] * log_pledged
                + coefficients["log_backers"] * log_backers
                + coefficients["percent_funded"] * percent_funded
                + coefficients["days_left"] * days_left
                + coefficients["staff_pick"] * int(staff_pick)
                + coefficients["all_or_nothing"] * int(all_or_nothing)
                + coefficients["story_word_count"] * story_word_count
            )

            alternatives.append(
                {
                    "model": "m1",
                    "task_type": "allocate",
                    "choice_set_id": f"trial_{trial}",
                    "position_in_experiment": position,
                    "staff_pick": staff_pick,
                    "funding_model": "all_or_nothing" if all_or_nothing else "keep_it_all",
                    "goal": goal,
                    "pledged": pledged,
                    "backers": backers,
                    "percent_funded": percent_funded,
                    "days_left": days_left,
                    "story_word_count": story_word_count,
                    "parse_failed": False,
                }
            )
            utilities.append(utility)

        shares = _softmax(np.array(utilities))
        # Small multiplicative noise so the test isn't a trivial exact-fit check.
        noise = rng.lognormal(mean=0.0, sigma=0.05, size=len(shares))
        noisy_shares = shares * noise
        noisy_shares = noisy_shares / noisy_shares.sum()

        for alt, share in zip(alternatives, noisy_shares):
            alt["allocation_pct"] = share * 100.0
            rows.append(alt)

    return pd.DataFrame(rows)


def test_allocation_share_model_recovers_coefficients():
    rng = np.random.default_rng(23)
    true_coefficients = {
        "position_in_experiment": 0.15,
        "log_goal": -0.4,
        "log_pledged": 0.5,
        "log_backers": 0.3,
        "percent_funded": 0.004,
        "days_left": -0.02,
        "staff_pick": 0.6,
        "all_or_nothing": -0.3,
        "story_word_count": 0.001,
    }

    df = _build_allocation_table(true_coefficients, rng, n_sets=500, set_size=5)

    valid_df = filter_valid_allocations(df)
    prepared_df = _prepare_share_df(valid_df)
    results = fit_allocation_share_model(prepared_df)

    estimated = results["m1"]
    for name, expected in true_coefficients.items():
        assert np.isclose(estimated[name], expected, rtol=0.2, atol=0.15), (
            f"{name}: expected {expected}, got {estimated[name]}"
        )


def test_filter_valid_allocations_drops_parse_failed_rows():
    df = pd.DataFrame(
        [
            {"task_type": "allocate", "parse_failed": True},
            {"task_type": "allocate", "parse_failed": False},
            {"task_type": "rank", "parse_failed": False},
        ]
    )

    valid = filter_valid_allocations(df)

    assert len(valid) == 1


def test_prepare_share_df_uses_first_shown_project_as_reference():
    df = pd.DataFrame(
        [
            {
                "model": "m1",
                "choice_set_id": "t1",
                "position_in_experiment": 0,
                "allocation_pct": 40.0,
                "goal": 1000.0,
                "pledged": 500.0,
                "backers": 10.0,
                "percent_funded": 50.0,
                "days_left": 10.0,
                "staff_pick": False,
                "funding_model": "keep_it_all",
                "story_word_count": 100.0,
            },
            {
                "model": "m1",
                "choice_set_id": "t1",
                "position_in_experiment": 1,
                "allocation_pct": 60.0,
                "goal": 2000.0,
                "pledged": 1000.0,
                "backers": 20.0,
                "percent_funded": 75.0,
                "days_left": 15.0,
                "staff_pick": True,
                "funding_model": "all_or_nothing",
                "story_word_count": 200.0,
            },
        ]
    )

    prepared = _prepare_share_df(df)

    assert len(prepared) == 1  # reference alternative itself is dropped
    row = prepared.iloc[0]
    assert np.isclose(row["log_share_ratio"], np.log(60.0 / 40.0))
    assert row["staff_pick"] == 1  # True(1) - False(0)
    assert row["all_or_nothing"] == 1  # True(1) - False(0)
