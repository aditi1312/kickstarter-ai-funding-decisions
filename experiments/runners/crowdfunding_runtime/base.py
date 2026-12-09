"""
Crowdfunding runtime: ranking + percentage-allocation experiments over a
pool of crowdfunding project JSON files (see `P01.json` for the expected
shape).

Unlike `headless_runtime`, there is no flat per-row CSV/HF dataset to
iterate over: each trial samples and shuffles a random 4-6 project subset
on the fly, then runs BOTH the ranking prompt and the percentage-allocation
prompt against that SAME shuffled subset, so the two tasks are directly
comparable for the identical stimulus.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rich import print as _print

from agent.src.typedefs import EngineParams, EngineType
from experiments.runners.crowdfunding_runtime.features import extract_project_features
from experiments.runners.crowdfunding_runtime.loader import load_projects
from experiments.runners.crowdfunding_runtime.prompts import (
    build_allocation_prompt,
    build_ranking_prompt,
)
from experiments.runners.simple_runtime import BaseEvaluationRuntime

# How far (in percentage points) an allocation's total may drift from 100
# before it is renormalized.
_ALLOCATION_SUM_TOLERANCE = 1.0


def _extract_json(response_text: str) -> Dict[str, Any]:
    """Extract a JSON object from model output, tolerating ```json fences or
    leading/trailing prose. Same tolerant-extraction spirit as
    `headless_runtime/base.py:_parse_response`, generalized to any JSON shape."""
    if "```json" in response_text:
        start = response_text.find("```json") + 7
        end = response_text.find("```", start)
        text = response_text[start:end].strip()
    elif "{" in response_text and "}" in response_text:
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        text = response_text[start:end]
    else:
        text = response_text
    return json.loads(text)


def _parse_ranking_response(raw_response: str, n: int) -> Dict[str, Any]:
    """Parse and validate a ranking response.

    Returns a dict with:
      - ranking: list[int], a permutation of 1..n, most to least preferred
      - reason: str
      - parse_failed: bool
    """
    fallback_ranking = list(range(1, n + 1))
    try:
        parsed = _extract_json(raw_response)
        ranking = [int(x) for x in parsed["ranking"]]
        if sorted(ranking) != list(range(1, n + 1)):
            raise ValueError(f"ranking is not a permutation of 1..{n}: {ranking}")
        return {"ranking": ranking, "reason": parsed.get("reason", ""), "parse_failed": False}
    except Exception as e:
        return {
            "ranking": fallback_ranking,
            "reason": f"Parse failed, fell back to shown order: {e}",
            "parse_failed": True,
        }


def _parse_allocation_response(raw_response: str, n: int) -> Dict[str, Any]:
    """Parse and validate an allocation response.

    Returns a dict with:
      - allocations: dict[int, float], project_number -> percentage (sums to 100)
      - reason: str
      - parse_failed: bool
      - renormalized: bool (percentages were rescaled to sum to exactly 100)
    """
    equal_split = {i: 100.0 / n for i in range(1, n + 1)}
    try:
        parsed = _extract_json(raw_response)
        raw_alloc = parsed["allocations"]
        allocations = {int(k): float(v) for k, v in raw_alloc.items()}
        if sorted(allocations.keys()) != list(range(1, n + 1)):
            raise ValueError(f"allocation keys are not exactly 1..{n}: {sorted(allocations.keys())}")

        total = sum(allocations.values())
        if total <= 0:
            raise ValueError("allocation percentages sum to zero or less")

        renormalized = abs(total - 100.0) > _ALLOCATION_SUM_TOLERANCE
        if renormalized:
            allocations = {k: v * 100.0 / total for k, v in allocations.items()}

        return {
            "allocations": allocations,
            "reason": parsed.get("reason", ""),
            "parse_failed": False,
            "renormalized": renormalized,
        }
    except Exception as e:
        return {
            "allocations": equal_split,
            "reason": f"Parse failed, fell back to equal split: {e}",
            "parse_failed": True,
            "renormalized": False,
        }


class CrowdfundingRuntime(BaseEvaluationRuntime):
    """Runtime for crowdfunding ranking + percentage-allocation experiments."""

    def __init__(
        self,
        projects_dir: str,
        engine_params_list: List[EngineParams],
        num_trials: int = 50,
        set_size_range: Tuple[int, int] = (4, 6),
        output_dir_override: Optional[str] = None,
        seed: Optional[int] = None,
        debug_mode: bool = False,
    ):
        """
        Args:
            projects_dir: Directory containing `P*.json` project files.
            engine_params_list: List of model engine parameters to evaluate.
            num_trials: Number of trials to run per model. Unlike
                `headless_runtime`, trials are generated on the fly (there is
                no finite dataset iterator to exhaust), so this must be a
                concrete number rather than an optional cap.
            set_size_range: (min, max) number of projects shown per trial,
                inclusive. Drawn uniformly at random per trial.
            seed: Optional seed for reproducible trial sampling/shuffling.
            debug_mode: Show full tracebacks and skip try/except handling.
        """
        dataset_name = f"crowdfunding_{Path(projects_dir).name}"
        super().__init__(dataset_name, output_dir_override, debug_mode)

        self.projects_dir = projects_dir
        self.projects = load_projects(projects_dir)
        if len(self.projects) < set_size_range[1]:
            raise ValueError(
                f"Only {len(self.projects)} project(s) found in {projects_dir}, "
                f"but set_size_range requires up to {set_size_range[1]} per trial"
            )

        self.engine_params_list = engine_params_list
        self.num_trials = num_trials
        self.set_size_range = set_size_range
        self.rng = random.Random(seed)

        # Keyed by EngineType for hosted providers, or f"vllm::{base_url}" for
        # vLLM so multiple local servers/models don't share a client.
        self._clients: Dict[Any, Any] = {}

        self.output_file: Optional[Path] = None
        self.csv_initialized = False

    # ------------------------------------------------------------------ #
    # Client setup / model calling
    # ------------------------------------------------------------------ #

    def _get_client(self, engine_params: EngineParams):
        engine_type = engine_params.engine_type

        if engine_type == EngineType.VLLM:
            cache_key = f"vllm::{engine_params.base_url}"
            if cache_key not in self._clients:
                import openai
                self._clients[cache_key] = openai.OpenAI(
                    base_url=engine_params.base_url,
                    api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
                )
            return self._clients[cache_key]

        if engine_type not in self._clients:
            if engine_type == EngineType.ANTHROPIC:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("ANTHROPIC_API_KEY not set")
                self._clients[engine_type] = anthropic.Anthropic(api_key=api_key)
            elif engine_type == EngineType.OPENAI:
                import openai
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not set")
                self._clients[engine_type] = openai.OpenAI(api_key=api_key)
            elif engine_type == EngineType.GEMINI:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._clients[engine_type] = ChatGoogleGenerativeAI
            else:
                raise ValueError(
                    f"Unsupported engine type for crowdfunding experiments: {engine_type}"
                )

        return self._clients[engine_type]

    def _call_model(self, engine_params: EngineParams, prompt: str) -> str:
        """Call the specified AI model with a single-turn prompt."""
        engine_type = engine_params.engine_type
        client = self._get_client(engine_params)
        temperature = engine_params.temperature

        if engine_type == EngineType.ANTHROPIC:
            response = client.messages.create(
                model=engine_params.model,
                max_tokens=1024,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()

        if engine_type in (EngineType.OPENAI, EngineType.VLLM):
            response = client.chat.completions.create(
                model=engine_params.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=engine_params.max_new_tokens or 1024,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()

        if engine_type == EngineType.GEMINI:
            google_key = os.getenv("GOOGLE_API_KEY")
            chat_model = client(
                model=engine_params.model,
                google_api_key=google_key,
                temperature=temperature,
            )
            from langchain_core.messages import HumanMessage
            response = chat_model.invoke([HumanMessage(content=prompt)])
            return response.content.strip()

        raise ValueError(f"Unsupported engine type for crowdfunding experiments: {engine_type}")

    # ------------------------------------------------------------------ #
    # Trial generation
    # ------------------------------------------------------------------ #

    def _sample_trial_projects(self) -> List[Dict[str, Any]]:
        """Draw a random subset of projects and shuffle their display order."""
        set_size = self.rng.randint(*self.set_size_range)
        sampled = self.rng.sample(self.projects, k=set_size)
        self.rng.shuffle(sampled)
        return sampled

    # ------------------------------------------------------------------ #
    # Output
    # ------------------------------------------------------------------ #

    def _initialize_output_file(self, engine_params: EngineParams):
        if self.output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = engine_params.model.replace("/", "_").replace("-", "_").replace(".", "_")
            filename = f"crowdfunding_experiment_{model_name}_{timestamp}.csv"

            output_dir = self.run_output_dir / "crowdfunding_experiments"
            os.makedirs(output_dir, exist_ok=True)
            self.output_file = output_dir / filename

            _print(f"[blue]Results will be saved to: {self.output_file}")

    def _write_rows(self, rows: List[Dict[str, Any]]):
        df = pd.DataFrame(rows)
        if not self.csv_initialized:
            df.to_csv(self.output_file, index=False, mode="w")
            self.csv_initialized = True
        else:
            df.to_csv(self.output_file, index=False, mode="a", header=False)

    # ------------------------------------------------------------------ #
    # Single trial: both tasks, run on the SAME shuffled set
    # ------------------------------------------------------------------ #

    def run_single_trial(self, trial_number: int, engine_params: EngineParams) -> bool:
        """Run one ranking call and one allocation call against the same
        shuffled project subset, and write both sets of result rows."""
        trial_projects = self._sample_trial_projects()
        n = len(trial_projects)
        choice_set_id = f"trial_{trial_number}"
        timestamp = datetime.now().isoformat()

        features_by_number = {
            i: extract_project_features(project) for i, project in enumerate(trial_projects, 1)
        }

        rows: List[Dict[str, Any]] = []

        # --- Ranking task ---
        try:
            ranking_raw = self._call_model(engine_params, build_ranking_prompt(trial_projects))
        except Exception as e:
            _print(f"[red]Error calling model {engine_params.model} (ranking): {e}")
            if self.debug_mode:
                raise
            ranking_raw = None

        if ranking_raw is not None:
            ranking_result = _parse_ranking_response(ranking_raw, n)
            rank_by_number = {
                project_number: rank
                for rank, project_number in enumerate(ranking_result["ranking"], 1)
            }
            for project_number, feats in features_by_number.items():
                rows.append({
                    "timestamp": timestamp,
                    "model": engine_params.model,
                    "task_type": "rank",
                    "choice_set_id": choice_set_id,
                    "trial_number": trial_number,
                    "set_size": n,
                    "position_in_experiment": project_number - 1,
                    **feats,
                    "rank": rank_by_number.get(project_number),
                    "allocation_pct": None,
                    "parse_failed": ranking_result["parse_failed"],
                    "renormalized": False,
                    "selection_reason": ranking_result["reason"],
                    "raw_response": ranking_raw,
                })

        # --- Allocation task, identical shuffled set ---
        try:
            allocation_raw = self._call_model(engine_params, build_allocation_prompt(trial_projects))
        except Exception as e:
            _print(f"[red]Error calling model {engine_params.model} (allocation): {e}")
            if self.debug_mode:
                raise
            allocation_raw = None

        if allocation_raw is not None:
            allocation_result = _parse_allocation_response(allocation_raw, n)
            for project_number, feats in features_by_number.items():
                rows.append({
                    "timestamp": timestamp,
                    "model": engine_params.model,
                    "task_type": "allocate",
                    "choice_set_id": choice_set_id,
                    "trial_number": trial_number,
                    "set_size": n,
                    "position_in_experiment": project_number - 1,
                    **feats,
                    "rank": None,
                    "allocation_pct": allocation_result["allocations"].get(project_number),
                    "parse_failed": allocation_result["parse_failed"],
                    "renormalized": allocation_result["renormalized"],
                    "selection_reason": allocation_result["reason"],
                    "raw_response": allocation_raw,
                })

        if not rows:
            return False

        self._write_rows(rows)
        return True

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def run(self):
        """Main entry point to run all crowdfunding trials for every configured model."""
        _print("[bold blue]Starting CrowdfundingRuntime")
        _print(f"[blue]Projects dir: {self.projects_dir} ({len(self.projects)} projects)")
        _print(f"[blue]Trials per model: {self.num_trials}, set size range: {self.set_size_range}")

        for engine_params in self.engine_params_list:
            _print(f"\n[bold cyan]Running trials with {engine_params.display_name} ({engine_params.model})")

            self.output_file = None
            self.csv_initialized = False
            self._initialize_output_file(engine_params)

            completed = 0
            for trial_number in range(1, self.num_trials + 1):
                _print(f"  [{trial_number}/{self.num_trials}]", end=" ")
                ok = self.run_single_trial(trial_number, engine_params)
                if ok:
                    completed += 1
                    _print("[green]-> done")
                else:
                    _print("[red]-> failed")

            _print(f"[green]Completed {completed}/{self.num_trials} trials for {engine_params.display_name}")
            _print(f"[blue]Results saved to: {self.output_file}")

        _print("\n[bold green]CrowdfundingRuntime completed.")
