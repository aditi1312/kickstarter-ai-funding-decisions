import json

import pytest

from experiments.runners.crowdfunding_runtime.features import extract_project_features
from experiments.runners.crowdfunding_runtime.loader import load_projects


def _write_project(tmp_path, filename: str, **overrides):
    project = {
        "project_id": "P01",
        "listing": {
            "title": "Home Harvest",
            "creator": "Home Harvest",
            "blurb": "The world's smartest farm.",
            "category": "Hardware",
            "parent_category": "Technology",
            "location": "York, UK",
            "staff_pick": True,
        },
        "funding": {
            "currency": "USD",
            "goal": 6687,
            "pledged": 196452,
            "backers": 410,
            "percent_funded": 2938,
            "days_left": 25,
            "funding_model": "all_or_nothing",
        },
        "pitch": {
            "summary": "An indoor farming cabinet.",
            "story": [{"heading": "The Problem", "text": "Fresh herbs are expensive."}],
            "story_word_count": 601,
        },
        "rewards": [
            {"title": "Tier 1", "price_usd": 278, "includes": "One unit.", "estimated_delivery": "2027-02"},
            {"title": "Tier 2", "price_usd": 398, "includes": "Two units.", "estimated_delivery": "2027-02"},
        ],
        "risks_and_challenges": "Manufacturing always brings challenges.",
    }
    project.update(overrides)
    with open(tmp_path / filename, "w") as f:
        json.dump(project, f)
    return project


class TestLoadProjects:
    def test_loads_all_matching_files(self, tmp_path):
        _write_project(tmp_path, "P01.json")
        _write_project(tmp_path, "P02.json", project_id="P02")

        projects = load_projects(tmp_path)

        assert len(projects) == 2
        assert {p["project_id"] for p in projects} == {"P01", "P02"}

    def test_ignores_non_matching_files(self, tmp_path):
        _write_project(tmp_path, "P01.json")
        with open(tmp_path / "README.txt", "w") as f:
            f.write("not a project")

        projects = load_projects(tmp_path)

        assert len(projects) == 1

    def test_raises_on_empty_directory(self, tmp_path):
        with pytest.raises(ValueError, match="No project JSON files"):
            load_projects(tmp_path)

    def test_defaults_project_id_to_filename_stem(self, tmp_path):
        project = _write_project(tmp_path, "P07.json")
        del project["project_id"]
        with open(tmp_path / "P07.json", "w") as f:
            json.dump(project, f)

        projects = load_projects(tmp_path)

        assert projects[0]["project_id"] == "P07"


class TestExtractProjectFeatures:
    def test_flattens_expected_fields(self, tmp_path):
        project = _write_project(tmp_path, "P01.json")

        feats = extract_project_features(project)

        assert feats["project_id"] == "P01"
        assert feats["title"] == "Home Harvest"
        assert feats["staff_pick"] is True
        assert feats["funding_model"] == "all_or_nothing"
        assert feats["goal"] == 6687
        assert feats["pledged"] == 196452
        assert feats["backers"] == 410
        assert feats["percent_funded"] == 2938
        assert feats["days_left"] == 25
        assert feats["story_word_count"] == 601
        assert feats["reward_tier_count"] == 2
        assert feats["reward_price_min"] == 278
        assert feats["reward_price_max"] == 398

    def test_handles_missing_rewards(self, tmp_path):
        project = _write_project(tmp_path, "P01.json", rewards=[])

        feats = extract_project_features(project)

        assert feats["reward_tier_count"] == 0
        assert feats["reward_price_min"] is None
        assert feats["reward_price_max"] is None

    def test_staff_pick_defaults_false(self):
        project = {"project_id": "P02", "listing": {}, "funding": {}, "pitch": {}, "rewards": []}

        feats = extract_project_features(project)

        assert feats["staff_pick"] is False
