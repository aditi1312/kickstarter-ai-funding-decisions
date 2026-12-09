import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.src.typedefs import EngineParams, EngineType
from experiments.runners.crowdfunding_runtime.base import CrowdfundingRuntime


def _write_fake_projects(directory: Path, count: int = 6) -> None:
    for i in range(1, count + 1):
        project = {
            "project_id": f"P{i:02d}",
            "listing": {
                "title": f"Project {i}",
                "creator": "Someone",
                "blurb": "A blurb.",
                "category": "Hardware",
                "location": "Nowhere",
                "staff_pick": i % 3 == 0,
            },
            "funding": {
                "goal": 1000 * i,
                "pledged": 500 * i,
                "backers": 10 * i,
                "percent_funded": 50 + 5 * i,
                "days_left": 5 + i,
                "funding_model": "all_or_nothing" if i % 2 == 0 else "keep_it_all",
            },
            "pitch": {
                "summary": "Summary.",
                "story": [{"heading": "Why", "text": "Because."}],
                "story_word_count": 100 + i,
            },
            "rewards": [{"title": "Tier 1", "price_usd": 10 * i, "includes": "x", "estimated_delivery": "2027-01"}],
            "risks_and_challenges": "Some risk.",
        }
        with open(directory / f"P{i:02d}.json", "w") as f:
            json.dump(project, f)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    _write_fake_projects(tmp_path, count=6)

    engine_params = EngineParams(
        engine_type=EngineType.OPENAI,
        model="fake-model",
        display_name="Fake Model",
        temperature=1.0,
    )

    rt = CrowdfundingRuntime(
        projects_dir=str(tmp_path),
        engine_params_list=[engine_params],
        num_trials=3,
        set_size_range=(4, 6),
        output_dir_override="test_crowdfunding_runtime_tmp",
        seed=123,
    )
    yield rt
    shutil.rmtree(rt.run_output_dir, ignore_errors=True)


class TestSampleTrialProjects:
    def test_set_size_within_range(self, runtime):
        for _ in range(20):
            sampled = runtime._sample_trial_projects()
            assert runtime.set_size_range[0] <= len(sampled) <= runtime.set_size_range[1]

    def test_no_duplicate_projects_within_a_trial(self, runtime):
        sampled = runtime._sample_trial_projects()
        ids = [p["project_id"] for p in sampled]
        assert len(ids) == len(set(ids))


class TestRunSingleTrial:
    def test_both_tasks_use_the_identical_shuffled_set(self, runtime, monkeypatch):
        seen_payloads = []

        def fake_call_model(self, engine_params, prompt):
            seen_payloads.append(prompt)
            n = prompt.count('"project_number"')
            if "allocations" in prompt:
                equal = round(100.0 / n, 4)
                allocations = {str(i): equal for i in range(1, n + 1)}
                return json.dumps({"allocations": allocations, "reason": "equal split"})
            ranking = list(range(1, n + 1))
            return json.dumps({"ranking": ranking, "reason": "shown order"})

        monkeypatch.setattr(CrowdfundingRuntime, "_call_model", fake_call_model)

        ok = runtime.run_single_trial(trial_number=1, engine_params=runtime.engine_params_list[0])

        assert ok is True
        assert len(seen_payloads) == 2

        # Same project titles must appear in both prompts, in the same order,
        # since both tasks must run on the identical shuffled set.
        import re

        def titles_in_order(prompt):
            return re.findall(r'"title": "(Project \d+)"', prompt)

        assert titles_in_order(seen_payloads[0]) == titles_in_order(seen_payloads[1])

    def test_writes_one_row_per_project_per_task(self, runtime, monkeypatch):
        def fake_call_model(self, engine_params, prompt):
            n = prompt.count('"project_number"')
            if "allocations" in prompt:
                equal = round(100.0 / n, 4)
                return json.dumps({"allocations": {str(i): equal for i in range(1, n + 1)}, "reason": "x"})
            return json.dumps({"ranking": list(range(1, n + 1)), "reason": "x"})

        monkeypatch.setattr(CrowdfundingRuntime, "_call_model", fake_call_model)

        engine_params = runtime.engine_params_list[0]
        runtime._initialize_output_file(engine_params)
        runtime.run_single_trial(trial_number=1, engine_params=engine_params)

        df = pd.read_csv(runtime.output_file)
        rank_rows = df[df["task_type"] == "rank"]
        alloc_rows = df[df["task_type"] == "allocate"]

        n = int(df["set_size"].iloc[0])
        assert len(rank_rows) == n
        assert len(alloc_rows) == n
        assert set(rank_rows["rank"].astype(int)) == set(range(1, n + 1))
        assert abs(alloc_rows["allocation_pct"].sum() - 100.0) < 1e-6

    def test_malformed_response_is_flagged_but_still_recorded(self, runtime, monkeypatch):
        def fake_call_model(self, engine_params, prompt):
            return "not valid json at all"

        monkeypatch.setattr(CrowdfundingRuntime, "_call_model", fake_call_model)

        engine_params = runtime.engine_params_list[0]
        runtime._initialize_output_file(engine_params)
        ok = runtime.run_single_trial(trial_number=1, engine_params=engine_params)

        assert ok is True
        df = pd.read_csv(runtime.output_file)
        assert df["parse_failed"].all()


class TestRunFullLoop:
    def test_run_writes_num_trials_worth_of_rows(self, runtime, monkeypatch):
        def fake_call_model(self, engine_params, prompt):
            n = prompt.count('"project_number"')
            if "allocations" in prompt:
                equal = round(100.0 / n, 4)
                return json.dumps({"allocations": {str(i): equal for i in range(1, n + 1)}, "reason": "x"})
            return json.dumps({"ranking": list(range(1, n + 1)), "reason": "x"})

        monkeypatch.setattr(CrowdfundingRuntime, "_call_model", fake_call_model)

        runtime.run()

        df = pd.read_csv(runtime.output_file)
        assert df["trial_number"].nunique() == runtime.num_trials
        assert set(df["task_type"].unique()) == {"rank", "allocate"}
