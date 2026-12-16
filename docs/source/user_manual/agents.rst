Using EasyTPP with coding agents and MCP
========================================

EasyTPP provides a repository guide, portable agent skills, a documentation
index and an optional MCP server. Start with the guide and the relevant skill;
use structured run reports to review training decisions.

Repository guide: AGENTS.md
---------------------------

Read `AGENTS.md
<https://github.com/ant-research/EasyTemporalPointProcess/blob/main/AGENTS.md>`_
at the repository root before changing code or running experiments. It covers
the repository layout, setup and checks, data contracts, training/evaluation
workflows, model capabilities and contribution conventions. Its correctness
pitfalls include time scaling, conditioning anchors, simultaneous events,
observation windows and checkpoint metadata.

Documentation index: llms.txt
-----------------------------

Point an agent to `llms.txt
<https://ant-research.github.io/EasyTemporalPointProcess/llms.txt>`_ to find the
user manual and model documentation. The HTML documentation build generates
this index from the resolved Sphinx toctrees.

Agent skills
------------

The repository's `skills/README.md
<https://github.com/ant-research/EasyTemporalPointProcess/blob/main/skills/README.md>`_
describes two portable skills, each with Markdown instructions and a Python
CLI helper:

* ``easytpp-train-evaluate``: inspect data, train with validation early stopping,
  review a JSON report and explicitly opt in to a final held-out test.
* ``easytpp-forecast-query``: restore a checkpoint, forecast event paths and
  estimate hitting or A-before-B probabilities with uncertainty.

With Codex or any agent, ask it to read the relevant
``skills/<skill-name>/SKILL.md`` and follow its steps; no plugin is needed.
Install EasyTPP in the Python environment used by the helpers, for example
with ``pip install -e .`` from the checkout.

For Claude Code, the plugin manifest
`.claude-plugin/marketplace.json
<https://github.com/ant-research/EasyTemporalPointProcess/blob/main/.claude-plugin/marketplace.json>`_
points to the same skill folders. From the repository root:

.. code-block:: bash

   claude plugin marketplace add .
   claude plugin install easytpp-skills@easytpp

Then request ``/easytpp-skills:easytpp-train-evaluate`` or
``/easytpp-skills:easytpp-forecast-query``. Installing the skills does not install
Python dependencies or authorize training; follow the user's execution constraints.

Optional MCP server
-------------------

Install and start the stdio server in the environment containing your models:

.. code-block:: bash

   pip install 'easy-tpp[mcp]'
   easytpp-mcp

``EASYTPP_MCP_TOOLS`` selects comma-separated tool groups. The defaults are
``data,runs,predict`` for dataset inspection, run reports/diagnostics and
checkpoint forecasts/queries. Add ``train`` explicitly to expose background
training. MCP training uses training and validation splits and never evaluates
the test split. See :doc:`mcp` for client configuration, tool limits and the
supported MCP SDK version.

Structured evidence: reports and diagnostics
--------------------------------------------

After training, agents should read ``runner.get_run_report()`` for the resolved
configuration, training/validation curves, best epoch, stop reason and checkpoint
path. Set ``trainer_config.run_report_path`` to save JSON; file output is off
by default. Apply ``diagnose()`` to the report for curve labels and supporting
evidence:

.. code-block:: python

   from easy_tpp.diagnostics import diagnose

   report = runner.get_run_report()
   diagnosis = diagnose(report)

Use validation evidence for control and model selection. Diagnostic labels are
heuristics, not proof of convergence. See :doc:`training` for report fields,
diagnostic rules and opt-in controls, including ``train(controllers=[...])``.
