"""Sphinx configuration for the EasyTPP documentation."""
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

project = "EasyTPP"
copyright = "2026, Machine Intelligence, Alipay"
author = "Machine Intelligence, Alipay"
# Read the version without importing easy_tpp (which would import torch).
_init_text = (REPO_ROOT / "easy_tpp" / "__init__.py").read_text(encoding="utf-8")
release = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", _init_text, re.M).group(1)
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.mathjax",
    "myst_parser",
    "sphinx_design",
    "sphinx_reredirects",
]

# Targets are relative to each legacy HTML page, preserving project-site prefixes.
redirects = {
    "get_started/introduction": "../user_manual/introduction.html",
    "get_started/install": "../user_manual/installation.html",
    "get_started/quick_start": "../user_manual/quick_start.html",
    "user_guide/dataset": "../technical/datasets.html",
    "user_guide/run_train_pipeline": "../user_manual/training.html",
    "user_guide/run_eval": "../user_manual/evaluation.html",
    "dev_guide/model_custom": "../user_manual/model_custom.html",
    "advanced/tensorboard": "../user_manual/tensorboard.html",
    "advanced/implementation": "../technical/likelihood_integration.html",
    "advanced/thinning_algo": "../technical/thinning_algo.html",
    "advanced/performance_valid": "../technical/index.html",
    "ref/config": "../api/config.html",
    "ref/hpo": "../api/hpo.html",
    "ref/models": "../api/models.html",
    "ref/preprocess": "../api/preprocess.html",
    "ref/runner": "../api/runner.html",
    "ref/utils": "../api/utils.html",
    "ref/wrapper": "../api/wrapper.html",
}

napoleon_google_docstring = True
napoleon_numpy_docstring = False
autodoc_member_order = "bysource"
autodoc_mock_imports = ["matplotlib", "optuna"]
todo_include_todos = True
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

html_theme = "pydata_sphinx_theme"
html_title = "EasyTPP"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "logo": {"text": "EasyTPP"},
    "navbar_start": ["navbar-logo", "components/site-version"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button"],
    "header_links_before_dropdown": 5,
    "show_nav_level": 1,
    "navigation_depth": 3,
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/ant-research/EasyTemporalPointProcess",
         "icon": "fa-brands fa-github"},
        {"name": "PyPI", "url": "https://pypi.org/project/easy-tpp/",
         "icon": "fa-solid fa-box"},
    ],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_sidebars = {"index": []}


def add_home_assets(app, pagename, templatename, context, doctree):
    """Load the MIT-licensed Tabulator bundle only on the leaderboard page."""
    if pagename == "index":
        cdn = "https://cdn.jsdelivr.net/npm/tabulator-tables@6.3.1/dist"
        app.add_css_file(f"{cdn}/css/tabulator.min.css", priority=200)
        app.add_js_file(f"{cdn}/js/tabulator.min.js", priority=500, defer="defer")
        app.add_js_file("leaderboard.js", priority=510, defer="defer")


def setup(app):
    app.connect("html-page-context", add_home_assets)
    app.connect("build-finished", write_llms_txt)


def write_llms_txt(app, exception):
    """Write an HTML documentation index from Sphinx's resolved toctrees."""
    if exception is not None or app.builder.format != "html":
        return
    try:
        base_url = "https://ant-research.github.io/EasyTemporalPointProcess/"
        lines = [
            "# EasyTPP", "",
            "EasyTPP is a PyTorch toolkit for temporal point processes, with shared "
            "presets, data loading, training, evaluation, forecasting, probabilistic "
            "queries and simulation. Use the user manual for workflows and the "
            "model pages for objectives and supported capabilities.", "",
        ]
        seen = set()

        def add_tree(docname):
            if docname in seen or docname not in app.env.found_docs:
                return
            seen.add(docname)
            title = app.env.titles.get(docname)
            label = title.astext() if title is not None else docname
            label = label.replace("\n", " ").replace("[", r"\[").replace("]", r"\]")
            uri = app.builder.get_target_uri(docname)
            lines.append(f"- [{label}]({base_url}{uri})")
            for child in app.env.toctree_includes.get(docname, ()):
                add_tree(child)

        for root in ("user_manual/index", "technical/models/index"):
            add_tree(root)
        (Path(app.outdir) / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as error:
        # This optional index must never prevent publishing the documentation.
        from sphinx.util import logging
        logging.getLogger(__name__).warning("Could not write llms.txt: %s", error)
