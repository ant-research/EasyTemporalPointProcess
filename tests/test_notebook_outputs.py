"""Check notebook outputs for local machine details."""

import json
from pathlib import Path
import re

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((REPO_ROOT / "notebooks").rglob("*.ipynb"))
PATTERNS = [
    re.compile(pattern)
    for pattern in (
        r"/Users/[A-Za-z0-9._-]+/",
        r"/home/[A-Za-z0-9._-]+/",
        r"/data/srp/",
        r"[A-Za-z0-9-]+\.local\b",
        r"(?i)macbook",
    )
]


def output_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(item for item in value if isinstance(item, str))
    return ""


@pytest.mark.parametrize(
    "path", NOTEBOOKS or [None],
    ids=[str(path.relative_to(REPO_ROOT)) for path in NOTEBOOKS] or ["no-notebooks"],
)
def test_notebook_outputs(path):
    if path is None:
        pytest.skip("No notebooks found")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    failures = []
    for cell_index, cell in enumerate(notebook.get("cells", [])):
        for output in cell.get("outputs", []):
            values = [output.get("text", "")]
            values.extend(output.get("data", {}).values())
            for value in values:
                text = output_text(value)
                for pattern in PATTERNS:
                    for match in pattern.finditer(text):
                        failures.append(
                            f"{path.relative_to(REPO_ROOT)}, cell {cell_index}: "
                            f"{match.group(0)[:120]!r}"
                        )
    assert not failures, "Local machine details in outputs:\n" + "\n".join(failures)
