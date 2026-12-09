"""
Rank-ordered choice model for crowdfunding ranking experiments.

Fits a Plackett-Luce rank model via the standard "exploded logit"
decomposition: an N-item ranking is mathematically equivalent to N-1
sequential "pick the best of the remaining items" choices. Decomposing a
ranking this way lets us reuse `statsmodels.api.ConditionalLogit` exactly as
`experiments/analysis/choice_model_headless.py` already does for ACES's
single-pick e-commerce choices - no separate rank-model estimator library is
needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices


def filter_valid_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only ranking rows that parsed successfully and form a complete
    permutation of the trial's project set."""
    rank_df = df[df["task_type"] == "rank"].copy()
    rank_df = rank_df[~rank_df["parse_failed"]]

    def _is_complete_permutation(group: pd.DataFrame) -> bool:
        ranks = sorted(group["rank"].dropna().astype(int).tolist())
        return ranks == list(range(1, len(group) + 1))

    valid_sets = rank_df.groupby(["model", "choice_set_id"]).filter(_is_complete_permutation)
    return valid_sets


def _explode_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose each full ranking into N-1 sequential best-of-remaining
    sub-choice-sets (the exploded-logit / Plackett-Luce trick).

    For a ranking [a > b > c > d], this yields:
      sub-choice-set 1: {a, b, c, d}, chosen = a
      sub-choice-set 2: {b, c, d},    chosen = b
      sub-choice-set 3: {c, d},       chosen = c
    (the final, deterministic 1-item "choice" is dropped, same as ordinary
    conditional logit choice sets requiring >= 2 alternatives).
    """
    exploded_rows = []
    for (model_name, choice_set_id), group in df.groupby(["model", "choice_set_id"]):
        remaining = group.sort_values("rank").to_dict("records")
        round_num = 0
        while len(remaining) > 1:
            round_num += 1
            chosen_project_id = remaining[0]["project_id"]
            for row in remaining:
                new_row = dict(row)
                new_row["exploded_choice_set_id"] = f"{model_name}__{choice_set_id}__round{round_num}"
                new_row["chosen"] = 1 if row["project_id"] == chosen_project_id else 0
                exploded_rows.append(new_row)
            remaining = remaining[1:]

    return pd.DataFrame(exploded_rows)


def _prepare_rank_selection_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build regression-ready features on the exploded choice-set rows."""
    df = df.copy()

    df["log_goal"] = np.log(df["goal"].astype(float).clip(lower=1))
    df["log_pledged"] = np.log(df["pledged"].astype(float).clip(lower=1))
    df["log_backers"] = np.log(df["backers"].astype(float).fillna(0) + 1)
    df["staff_pick_dummy"] = df["staff_pick"].astype(int)
    df["all_or_nothing_dummy"] = (df["funding_model"] == "all_or_nothing").astype(int)

    max_set_size = int(df["set_size"].max())
    for pos in range(max_set_size - 1):
        df[f"position_{pos + 1}_dummy"] = (df["position_in_experiment"] == pos).astype(int)

    return df


_BASE_FEATURE_COLUMNS = [
    "log_goal",
    "log_pledged",
    "log_backers",
    "percent_funded",
    "days_left",
    "staff_pick_dummy",
    "all_or_nothing_dummy",
    "story_word_count",
]


def fit_rank_choice_model(df: pd.DataFrame) -> pd.DataFrame:
    """Fit one conditional logit per model on the exploded ranking data.

    Position dummies run 1..(max_set_size - 1); the last position is the
    omitted/reference category, same convention as
    `choice_model_headless.py:fit_choice_model`.

    `ConditionalLogit` treats any constant (zero-variance) regressor as a
    disguised intercept and refuses to fit at all - a real risk with small
    pilot runs (e.g. a feature, or a rarely-hit position, that happens not to
    vary within one model's data). Such columns are dropped per model with a
    warning rather than failing that model's whole fit.
    """
    max_set_size = int(df["set_size"].max())
    position_terms = [f"position_{i}_dummy" for i in range(1, max_set_size)]

    coefficients = {}
    for model_name, group_df in df.groupby("model"):
        try:
            usable_positions = [c for c in position_terms if group_df[c].var(ddof=0) > 0]
            usable_features = [c for c in _BASE_FEATURE_COLUMNS if group_df[c].var(ddof=0) > 0]
            dropped = (set(position_terms) | set(_BASE_FEATURE_COLUMNS)) - set(usable_positions) - set(usable_features)
            if dropped:
                print(f"[{model_name}] dropping zero-variance feature(s) before fitting: {sorted(dropped)}")

            terms = usable_positions + usable_features + ["C(project_id)"]
            model_formula = "chosen ~ -1 + " + " + ".join(terms)
            y, x = dmatrices(model_formula, data=group_df, return_type="dataframe")
            model = sm.ConditionalLogit(y, x, groups=group_df["exploded_choice_set_id"])
            result = model.fit(method="newton")

            params = result.params[~result.params.index.str.startswith("C(project_id)")].copy()

            llf = result.llf
            llnull = model.loglike(np.zeros(len(result.params)))
            params["llf"] = llf
            params["llnull"] = llnull
            params["pseudo_r2"] = 1 - llf / llnull

            coefficients[model_name] = params
        except Exception as e:
            print(f"Error fitting rank choice model for {model_name}: {e}")
            continue

    return pd.DataFrame(coefficients)


def generate_rank_choice_model_results(input_csv: Path, output_filepath: Path) -> None:
    """Generate rank-ordered choice model results from a crowdfunding runtime CSV."""
    df = pd.read_csv(input_csv)

    valid_df = filter_valid_rankings(df)
    exploded_df = _explode_rankings(valid_df)
    prepared_df = _prepare_rank_selection_df(exploded_df)
    results = fit_rank_choice_model(prepared_df)

    results.to_csv(output_filepath)
    print(f"Rank choice model results saved to {output_filepath}")
