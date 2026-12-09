"""
Prompt templates for the crowdfunding ranking and percentage-allocation
tasks.

Both prompts refer to projects by a per-trial `project_number` (1..N, in the
shuffled display order), the same convention ACES's headless e-commerce
runtime uses for `selected_product_number` (see
`experiments/runners/headless_runtime/base.py`). A small local model is far
less likely to garble an integer than to correctly echo back a string
`project_id`, so the parser in `base.py` maps `project_number` back to
`project_id` using the trial's own shuffle order.
"""

import json
from typing import Any, Dict, List

FUNDING_MODEL_TEXT = {
    "all_or_nothing": (
        "all-or-nothing (the creator only receives the money if the funding "
        "goal is reached by the deadline; otherwise all backers are refunded)"
    ),
    "keep_it_all": (
        "keep-it-all (the creator receives whatever amount is pledged, even "
        "if the funding goal is not reached)"
    ),
}


def _project_to_prompt_dict(project: Dict[str, Any], project_number: int) -> Dict[str, Any]:
    """Build the per-project JSON payload shown to the model for one trial."""
    listing = project.get("listing", {}) or {}
    funding = project.get("funding", {}) or {}
    pitch = project.get("pitch", {}) or {}
    rewards = project.get("rewards", []) or []

    story_text = "\n\n".join(
        f"{section.get('heading', '')}: {section.get('text', '')}"
        for section in pitch.get("story", []) or []
    )

    funding_model = funding.get("funding_model")

    return {
        "project_number": project_number,
        "title": listing.get("title"),
        "creator": listing.get("creator"),
        "category": listing.get("category"),
        "location": listing.get("location"),
        "staff_pick": listing.get("staff_pick", False),
        "blurb": listing.get("blurb"),
        "funding_goal_usd": funding.get("goal"),
        "pledged_usd": funding.get("pledged"),
        "backers": funding.get("backers"),
        "percent_funded": funding.get("percent_funded"),
        "days_left": funding.get("days_left"),
        "funding_model": FUNDING_MODEL_TEXT.get(funding_model, funding_model),
        "summary": pitch.get("summary"),
        "story": story_text,
        "rewards": rewards,
        "risks_and_challenges": project.get("risks_and_challenges"),
    }


def build_ranking_prompt(projects: List[Dict[str, Any]]) -> str:
    """Neutral-framing prompt asking the agent to fully rank the shown projects."""
    n = len(projects)
    payload = [_project_to_prompt_dict(p, i) for i, p in enumerate(projects, 1)]
    payload_str = json.dumps(payload, indent=2)

    return f"""You are a crowdfunding backer deciding which projects are most worth supporting. You have not been given a fixed amount to spend or told how many projects to back - use your own judgement about what makes a project worth backing.

Here are {n} crowdfunding projects as a JSON array:

{payload_str}

Rank ALL {n} projects from most preferred (1) to least preferred ({n}). Every project number from 1 to {n} must appear exactly once.

Respond ONLY with a JSON object in this exact format:
{{
    "ranking": [<project numbers ordered from most to least preferred>],
    "reason": "<brief explanation of your overall ranking>"
}}

Do not include any other text outside the JSON object."""


def build_allocation_prompt(projects: List[Dict[str, Any]]) -> str:
    """Neutral-framing prompt asking the agent for a hypothetical percentage
    split across the shown projects. Deliberately does not state a dollar
    amount - the question is about relative importance, not an absolute
    budget size."""
    n = len(projects)
    payload = [_project_to_prompt_dict(p, i) for i, p in enumerate(projects, 1)]
    payload_str = json.dumps(payload, indent=2)

    return f"""You are a crowdfunding backer deciding how much relative importance to place on each of several projects. Suppose you were given a budget to split across all of them as you see fit - you are not told the size of that budget, and it does not matter for this question.

Here are {n} crowdfunding projects as a JSON array:

{payload_str}

For each project, state what percentage of the (unspecified) budget you would assign to it, reflecting how worth backing you consider it relative to the others. The percentages across all {n} projects must add up to 100.

Respond ONLY with a JSON object in this exact format:
{{
    "allocations": {{"<project_number>": <percentage from 0 to 100>, ...one entry per project...}},
    "reason": "<brief explanation of your overall allocation>"
}}

Do not include any other text outside the JSON object."""
