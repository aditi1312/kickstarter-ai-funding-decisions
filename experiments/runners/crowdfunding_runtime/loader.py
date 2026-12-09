"""
Loads crowdfunding project JSON files into memory.

Expected file shape: one `P<NN>.json` per project, with top-level keys
`project_id`, `listing`, `funding`, `pitch`, `rewards`, `risks_and_challenges`
(see `local_datasets/crowdfunding/P01.json` for a worked example). Unlike the
e-commerce runtimes, there is no flat per-row CSV/HF dataset here: the raw
nested JSON is what gets read and later both flattened (see `features.py`)
and serialized into prompts (see `prompts.py`).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Union


def load_projects(directory: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read every `P*.json` project file in `directory` into memory.

    Args:
        directory: Path to a folder containing `P01.json`, `P02.json`, ...

    Returns:
        List of raw (nested) project dicts, sorted by filename for
        reproducibility.

    Raises:
        ValueError: If no matching JSON files are found.
    """
    directory = Path(directory)
    projects = []
    for path in sorted(directory.glob("P*.json")):
        with open(path, "r", encoding="utf-8") as f:
            project = json.load(f)
        project.setdefault("project_id", path.stem)
        projects.append(project)

    if not projects:
        raise ValueError(f"No project JSON files (P*.json) found in {directory}")

    return projects
