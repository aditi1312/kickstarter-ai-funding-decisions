"""
Flattens a crowdfunding project JSON (see `P01.json`) into the scalar feature
columns the rank/allocation choice models regress on.

The full nested JSON is still what gets serialized into the agent-facing
prompt (see `prompts.py`) so the model reads the real story/risks text; this
flat dict is only for the statistics layer. This mirrors how ACES's
e-commerce dataframe columns feed `experiments/analysis/choice_model.py`
while a richer per-product payload is built fresh in
`headless_runtime/base.py:_create_prompt`.
"""

from typing import Any, Dict


def extract_project_features(project: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one project JSON into the columns used by the choice models.

    Args:
        project: Raw nested project dict, as returned by `loader.load_projects`.

    Returns:
        Flat dict of scalar features (one row's worth of columns).
    """
    listing = project.get("listing", {}) or {}
    funding = project.get("funding", {}) or {}
    pitch = project.get("pitch", {}) or {}
    rewards = project.get("rewards", []) or []

    reward_prices = [r.get("price_usd") for r in rewards if r.get("price_usd") is not None]

    return {
        "project_id": project.get("project_id"),
        "title": listing.get("title"),
        "category": listing.get("category"),
        "parent_category": listing.get("parent_category"),
        "location": listing.get("location"),
        "staff_pick": bool(listing.get("staff_pick", False)),
        "funding_model": funding.get("funding_model"),
        "goal": funding.get("goal"),
        "pledged": funding.get("pledged"),
        "backers": funding.get("backers"),
        "percent_funded": funding.get("percent_funded"),
        "days_left": funding.get("days_left"),
        "story_word_count": pitch.get("story_word_count"),
        "reward_tier_count": len(rewards),
        "reward_price_min": min(reward_prices) if reward_prices else None,
        "reward_price_max": max(reward_prices) if reward_prices else None,
    }
