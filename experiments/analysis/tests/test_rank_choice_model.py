import numpy as np
import pandas as pd

from experiments.analysis.rank_choice_model import (
    _explode_rankings,
    _prepare_rank_selection_df,
    filter_valid_rankings,
    fit_rank_choice_model,
)


def _plackett_luce_sample(utilities: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Sample a full ranking (best to worst, as original indices) from a
    Plackett-Luce process with the given utilities."""
    remaining_idx = list(range(len(utilities)))
    remaining_util = list(utilities)
    order = []
    while remaining_idx:
        exp_u = np.exp(np.array(remaining_util) - max(remaining_util))
        probs = exp_u / exp_u.sum()
        choice_pos = rng.choice(len(remaining_idx), p=probs)
        order.append(remaining_idx[choice_pos])
        del remaining_idx[choice_pos]
        del remaining_util[choice_pos]
    return order


def _build_rank_table(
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
                coefficients.get(f"position_{position + 1}_dummy", 0.0)
                + coefficients["log_goal"] * log_goal
                + coefficients["log_pledged"] * log_pledged
                + coefficients["log_backers"] * log_backers
                + coefficients["percent_funded"] * percent_funded
                + coefficients["days_left"] * days_left
                + coefficients["staff_pick_dummy"] * int(staff_pick)
                + coefficients["all_or_nothing_dummy"] * int(all_or_nothing)
                + coefficients["story_word_count"] * story_word_count
            )

            alternatives.append(
                {
                    "model": "m1",
                    "task_type": "rank",
                    "choice_set_id": f"trial_{trial}",
                    "trial_number": trial,
                    "set_size": set_size,
                    "position_in_experiment": position,
                    "project_id": project_id,
                    "title": project_id,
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

        order = _plackett_luce_sample(np.array(utilities), rng)
        rank_by_idx = {idx: rank for rank, idx in enumerate(order, start=1)}
        for idx, alt in enumerate(alternatives):
            alt["rank"] = rank_by_idx[idx]
            rows.append(alt)

    return pd.DataFrame(rows)


def test_rank_choice_model_recovers_coefficients():
    rng = np.random.default_rng(11)
    true_coefficients = {
        "position_1_dummy": 0.5,
        "position_2_dummy": 0.3,
        "position_3_dummy": -0.2,
        "position_4_dummy": 0.1,
        "log_goal": -0.4,
        "log_pledged": 0.5,
        "log_backers": 0.3,
        "percent_funded": 0.004,
        "days_left": -0.02,
        "staff_pick_dummy": 0.6,
        "all_or_nothing_dummy": -0.3,
        "story_word_count": 0.001,
    }

    df = _build_rank_table(true_coefficients, rng, n_sets=500, set_size=5)

    valid_df = filter_valid_rankings(df)
    exploded_df = _explode_rankings(valid_df)
    prepared_df = _prepare_rank_selection_df(exploded_df)
    results = fit_rank_choice_model(prepared_df)

    estimated = results["m1"]
    for name, expected in true_coefficients.items():
        assert np.isclose(estimated[name], expected, rtol=0.35, atol=0.35), (
            f"{name}: expected {expected}, got {estimated[name]}"
        )


def test_filter_valid_rankings_drops_incomplete_permutations():
    df = pd.DataFrame(
        [
            {"model": "m1", "task_type": "rank", "choice_set_id": "t1", "rank": 1, "parse_failed": False},
            {"model": "m1", "task_type": "rank", "choice_set_id": "t1", "rank": 2, "parse_failed": False},
            # t2 has a duplicate rank -> not a complete permutation
            {"model": "m1", "task_type": "rank", "choice_set_id": "t2", "rank": 1, "parse_failed": False},
            {"model": "m1", "task_type": "rank", "choice_set_id": "t2", "rank": 1, "parse_failed": False},
        ]
    )

    valid = filter_valid_rankings(df)

    assert set(valid["choice_set_id"].unique()) == {"t1"}


def test_filter_valid_rankings_drops_parse_failed_rows():
    df = pd.DataFrame(
        [
            {"model": "m1", "task_type": "rank", "choice_set_id": "t1", "rank": 1, "parse_failed": True},
            {"model": "m1", "task_type": "rank", "choice_set_id": "t1", "rank": 2, "parse_failed": True},
        ]
    )

    valid = filter_valid_rankings(df)

    assert valid.empty


def test_explode_rankings_produces_n_minus_1_rounds():
    df = pd.DataFrame(
        [
            {"model": "m1", "choice_set_id": "t1", "project_id": "A", "rank": 1},
            {"model": "m1", "choice_set_id": "t1", "project_id": "B", "rank": 2},
            {"model": "m1", "choice_set_id": "t1", "project_id": "C", "rank": 3},
        ]
    )

    exploded = _explode_rankings(df)

    assert exploded["exploded_choice_set_id"].nunique() == 2  # N-1 rounds for N=3
    round1 = exploded[exploded["exploded_choice_set_id"].str.endswith("round1")]
    assert set(round1["project_id"]) == {"A", "B", "C"}
    assert round1.loc[round1["project_id"] == "A", "chosen"].iloc[0] == 1
    assert round1.loc[round1["project_id"] == "B", "chosen"].iloc[0] == 0
