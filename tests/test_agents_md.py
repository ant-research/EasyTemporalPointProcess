"""Fast, offline checks for the repository's agent guide; no model execution."""
import ast
import importlib
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "easy_tpp" / "config_factory" / "schema.py").exists():
    pytest.skip(
        "AGENTS.md checks require the repository source tree, which is absent in installed-wheel checks",
        allow_module_level=True,
    )

GUIDE = (ROOT / "AGENTS.md").read_text(encoding="utf-8")


def test_relative_paths_exist():
    # Inline code containing a path, rather than commands, URLs or API names.
    inline = re.findall(r"(?<!`)`(?!`)([^`\n]+)`(?!`)", GUIDE)
    paths = [value for value in inline if re.fullmatch(
        r"(?:[\w.-]+/)+[\w.-]*|[\w.-]+\.(?:md|rst|py|txt|yaml|yml|cfg)", value)]
    assert paths, "Expected repository paths in AGENTS.md"
    for path in paths:
        assert (ROOT / path).exists(), f"Missing AGENTS.md path: {path}"


def test_config_keys_exist():
    # Read dataclass declarations without constructing configs or importing models.
    tree = ast.parse((ROOT / "easy_tpp/config_factory/schema.py").read_text(encoding="utf-8"))
    fields = {
        node.name: {item.target.id for item in node.body
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)}
        for node in tree.body if isinstance(node, ast.ClassDef)
    }
    classes = {"trainer_config": "TrainerConfig", "data_specs": "DataSpecs",
               "model_config": "ModelConfig"}
    keys = re.findall(r"\b(trainer_config|data_specs|model_config)\.([A-Za-z_]\w*)", GUIDE)
    assert keys, "Expected config keys in AGENTS.md"
    for section, key in keys:
        assert key in fields[classes[section]], f"Unknown AGENTS.md key: {section}.{key}"


def test_public_module_imports(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    # Cover code-block imports and standalone dotted module references in prose.
    modules = set(re.findall(r"\b(?:from|import)\s+(easy_tpp(?:\.[A-Za-z_]\w*)+)", GUIDE))
    modules.update(re.findall(r"`(easy_tpp(?:\.[A-Za-z_]\w*)+)`", GUIDE))
    assert modules, "Expected public imports in AGENTS.md"
    for module in sorted(modules):
        importlib.import_module(module)
