"""
Continuous-share model for crowdfunding percentage-allocation experiments.

Treats each trial's set of allocation shares as a fractional multinomial
logit: within each choice set, log(share_j / share_reference) is linear in
the DIFFERENCE between alternative j's and the reference alternative's
regressors, with a common coefficient across alternatives. This is the
standard log-odds identity for multinomial/conditional logit (the same
identity `sm.ConditionalLogit` exploits internally via its within-group
likelihood), just applied to observed continuous shares instead of a single
realized 0/1 choice - so allocation-derived sensitivities land on the same
utility scale as the rank-ordered logit in `rank_choice_model.py`, letting
the two tasks' coefficients be compared side by side for the same
underlying preferences.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices

# Shares are clipped away from exactly 0 before taking logs/ratios, so a
# project assigned 0% doesn't blow up the log-ratio.
_SHARE_EPSILON = 1e-3

# Alternative-varying regressors used by both the rank and allocation
# models, kept identical so coefficients are directly comparable.
_FEATURE_COLUMNS = [
    "log_goal",
    "log_pledged",
    "log_backers",
    "percent_funded",
    "days_left",
    "staff_pick",
    "all_or_nothing",
    "story_word_count",
    "position_in_experiment",
]


def filter_valid_allocations(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only allocation rows that parsed successfully. Renormalized rows
    are kept - they represent a usable, just imprecisely-stated, split."""
    alloc_df = df[df["task_type"] == "allocate"].copy()
    alloc_df = alloc_df[~alloc_df["parse_failed"]]
    return alloc_df


def _prepare_share_df(df: pd.DataFrame) -> pd.DataFrame:
    """Pick one reference alternative per choice set (the first-shown
    project) and compute, for every other alternative in that set, the
    dependent variable log(share_j / share_reference) and every regressor as
    (value_j - value_reference)."""
    df = df.copy()
    df["share"] = (df["allocation_pct"].astype(float) / 100.0).clip(lower=_SHARE_EPSILON)
    df["log_goal"] = np.log(df["goal"].astype(float).clip(lower=1))
    df["log_pledged"] = np.log(df["pledged"].astype(float).clip(lower=1))
    df["log_backers"] = np.log(df["backers"].astype(float).fillna(0) + 1)
    df["staff_pick"] = df["staff_pick"].astype(int)
    df["all_or_nothing"] = (df["funding_model"] == "all_or_nothing").astype(int)
    df["story_word_count"] = df["story_word_count"].astype(float).fillna(0)

    rows = []
    for (model_name, choice_set_id), group in df.groupby(["model", "choice_set_id"]):
        group = group.sort_values("position_in_experiment")
        reference = group.iloc[0]

        for _, row in group.iloc[1:].iterrows():
            new_row = {
                "model": model_name,
                "choice_set_id": choice_set_id,
                "log_share_ratio": np.log(row["share"] / reference["share"]),
            }
            for col in _FEATURE_COLUMNS:
                new_row[col] = row[col] - reference[col]
            rows.append(new_row)

    return pd.DataFrame(rows)


def fit_allocation_share_model(df: pd.DataFrame) -> pd.DataFrame:
    """Fit one OLS regression per model on the log-share-ratio data,
    clustering standard errors by choice set.

    A zero-variance feature (e.g. every shown project in a small pilot run
    happening to share the same funding model) makes OLS's design matrix
    rank-deficient for that column. Such columns are dropped per model with
    a warning rather than failing that model's whole fit.
    """
    coefficients = {}
    for model_name, group_df in df.groupby("model"):
        try:
            usable_features = [c for c in _FEATURE_COLUMNS if group_df[c].var(ddof=0) > 0]
            dropped = set(_FEATURE_COLUMNS) - set(usable_features)
            if dropped:
                print(f"[{model_name}] dropping zero-variance feature(s) before fitting: {sorted(dropped)}")

            model_formula = "log_share_ratio ~ " + " + ".join(usable_features) if usable_features else "log_share_ratio ~ 1"
            y, x = dmatrices(model_formula, data=group_df, return_type="dataframe")
            result = sm.OLS(y, x).fit(
                cov_type="cluster", cov_kwds={"groups": group_df["choice_set_id"]}
            )

            params = result.params.copy()
            params["r_squared"] = result.rsquared
            coefficients[model_name] = params
        except Exception as e:
            print(f"Error fitting allocation share model for {model_name}: {e}")
            continue

    return pd.DataFrame(coefficients)


def generate_allocation_share_model_results(input_csv: Path, output_filepath: Path) -> None:
    """Generate allocation share model results from a crowdfunding runtime CSV."""
    df = pd.read_csv(input_csv)

    valid_df = filter_valid_allocations(df)
    prepared_df = _prepare_share_df(valid_df)
    results = fit_allocation_share_model(prepared_df)

    results.to_csv(output_filepath)
    print(f"Allocation share model results saved to {output_filepath}")
