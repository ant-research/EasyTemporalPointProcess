# EasyTPP documentation

The site uses Sphinx, PyData Sphinx Theme 0.16.1, MyST, and sphinx-design.
Autodoc, autosummary, and Napoleon maintain the API reference.

The root navigation is Home (leaderboard), Technical details, User manual,
API reference, and Changelog. Source pages live in docs/source; generated
docs/build/ output is ignored. The root CHANGELOG.md is included through
MyST rather than copied.

Builds run on the cluster or in .github/workflows/docs.yaml. The workflow
publishes main/release builds to gh-pages and uploads pull-request HTML as
an easytpp-docs-pr-<number> artifact. Download and extract the artifact,
then serve the HTML over HTTP so the leaderboard can fetch its JSON.

The build uses --keep-going without -W: a warning-free baseline has not
been verified. Enable -W only after CI confirms inherited autodoc content
and the redesigned pages are clean.

The home page alone loads Tabulator 6.3.1 (MIT) from:

- https://cdn.jsdelivr.net/npm/tabulator-tables@6.3.1/dist/js/tabulator.min.js
- https://cdn.jsdelivr.net/npm/tabulator-tables@6.3.1/dist/css/tabulator.min.css

_static/leaderboard.js fetches _static/leaderboard.json. The shipped file
has the catalogs and an empty results array, with status pending. The
pending state also works when the Tabulator CDN is unavailable. See
source/technical/leaderboard_schema.rst before publishing results.

For a source-only check, compile source/conf.py with py_compile and
syntax-check source/_static/leaderboard.js with node --check. Do not run
the Sphinx build locally for this redesign.
