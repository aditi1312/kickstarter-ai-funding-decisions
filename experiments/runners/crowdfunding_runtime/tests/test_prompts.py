from experiments.runners.crowdfunding_runtime.prompts import (
    build_allocation_prompt,
    build_ranking_prompt,
)


def _make_project(project_id: str, funding_model: str = "keep_it_all") -> dict:
    return {
        "project_id": project_id,
        "listing": {
            "title": f"Project {project_id}",
            "creator": "Someone",
            "blurb": "A blurb.",
            "category": "Hardware",
            "location": "Nowhere",
            "staff_pick": False,
        },
        "funding": {
            "goal": 1000,
            "pledged": 500,
            "backers": 10,
            "percent_funded": 50,
            "days_left": 5,
            "funding_model": funding_model,
        },
        "pitch": {
            "summary": "Summary.",
            "story": [{"heading": "Why", "text": "Because."}],
        },
        "rewards": [],
        "risks_and_challenges": "Some risk.",
    }


class TestBuildRankingPrompt:
    def test_numbers_projects_in_display_order(self):
        projects = [_make_project("P01"), _make_project("P02"), _make_project("P03")]

        prompt = build_ranking_prompt(projects)

        assert '"project_number": 1' in prompt
        assert '"project_number": 2' in prompt
        assert '"project_number": 3' in prompt
        assert '"title": "Project P01"' in prompt

    def test_asks_for_a_complete_ranking(self):
        projects = [_make_project("P01"), _make_project("P02")]

        prompt = build_ranking_prompt(projects)

        assert "Rank ALL 2 projects" in prompt
        assert '"ranking"' in prompt

    def test_states_funding_model_in_plain_language(self):
        projects = [_make_project("P01", funding_model="all_or_nothing")]

        prompt = build_ranking_prompt(projects)

        assert "all-or-nothing" in prompt
        assert "refunded" in prompt


class TestBuildAllocationPrompt:
    def test_never_states_a_dollar_amount(self):
        projects = [_make_project("P01"), _make_project("P02")]

        prompt = build_allocation_prompt(projects)

        assert "$" not in prompt
        assert "unspecified" in prompt

    def test_asks_percentages_to_sum_to_100(self):
        projects = [_make_project("P01"), _make_project("P02")]

        prompt = build_allocation_prompt(projects)

        assert "add up to 100" in prompt
        assert '"allocations"' in prompt
