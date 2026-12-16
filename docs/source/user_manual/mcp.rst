Optional MCP server
===================

Install the optional server in the environment containing your models:

.. code-block:: bash

   pip install 'easy-tpp[mcp]'
   easytpp-mcp

The extra installs a compatible MCP SDK (``mcp>=1.2,<2``). EasyTPP's MCP server
supports mcp 1.x; mcp 2.x is not supported yet.

The console script serves MCP over stdio. Normal EasyTPP installations do not
install or import the MCP SDK. Importing ``easy_tpp.mcp.server`` is also safe
without the extra; building the server requires it.

Client configuration
--------------------

For Claude Code, place this in your project's ``.mcp.json``. Other MCP clients
that accept ``mcpServers`` can use the same entry in their client configuration:

.. code-block:: json

   {
     "mcpServers": {
       "easytpp": {
         "command": "easytpp-mcp",
         "args": [],
         "env": {"EASYTPP_MCP_TOOLS": "data,runs,predict"}
       }
     }
   }

Use the absolute path to the environment's ``easytpp-mcp`` if the client does
not inherit its PATH. Resolve local data, config, report and checkpoint paths
against the server's working directory; absolute paths are easiest to share.
Tool logging goes to stderr, leaving stdout for the protocol.

Tools and limits
----------------

``EASYTPP_MCP_TOOLS`` is a comma-separated list of groups. The default
``data,runs,predict`` exposes read-only operations on datasets, reports and
checkpoints. Predictions create temporary runner config/log files which are
removed afterward. Unknown groups raise an error; an empty list exposes no tools.

* ``data``: ``inspect_dataset(path, split='train')`` summarizes sequence/event
  counts, event types, time range, inter-event gap statistics and zero gaps
  (excluding the first gap). It suggests rescaling when the mean gap exceeds
  100 and suggests ``tie_policy='error'`` when ties require a deliberate choice.
  Inspection accepts only ``train`` or ``valid``/``dev``/``validation``; test-split
  recommendations are rejected. It never changes the data.
  ``validate_records(path, split='train')`` returns
  up to 1000 problems (one per invalid sequence). Both accept local JSON arrays,
  JSON lines, split directories, or Hugging Face Hub ids. Pickle is rejected
  because it can execute code. Both tools accept ``max_records=100000`` sequences
  and ``max_bytes=524288000`` (500 MB for local files); exceeding either raises
  ``ValueError``. Hub records are streamed. Hub access may download/cache data.
  Declared ``event_fields`` embedded in records are checked; undeclared extra attributes
  have no inferred schema. Empty datasets produce zero counts and null statistics.
* ``runs``: ``list_runs(root, limit=20, model=None, dataset=None)`` recursively
  scans JSON files for reports produced by ``trainer_config.run_report_path``.
  ``max_files=10000`` bounds the scan before sorting the collected paths.
  Filters match model/dataset ids exactly. Results follow path order and contain
  summaries only. ``get_run_report(path, include_records=False, max_records=50)``
  omits ``test_during_training``, caps every remaining list, and reports the full
  record count and whether records were truncated. ``max_bytes=524288000``
  rejects larger report files before reading. List-result limits are nonnegative
  and capped at 1000. ``diagnose_run(path)`` applies ``easy_tpp.diagnostics.diagnose``
  to the full training/validation curve and returns labels and evidence.
* ``predict``: ``forecast``, ``hitting_probability`` and ``a_before_b`` share
  ``model, dataset, checkpoint, history, t0, horizon, num_paths=100, seed=0``.
  ``model`` is a resolved four-section runner config dictionary, its YAML/JSON
  path, or a run report path containing that config. Experiment collections
  must first be resolved to one runner config. ``dataset`` is null to retain
  configured data, a replacement data config dictionary, or a split directory/
  Hub id replacing the configured paths. ``checkpoint`` is the saved checkpoint
  path. A CPU eval-stage runner restores weights and preprocessing metadata.
  History can be ``{"times": [0.0, 1.0], "types": [0, 1]}``.
  All times, horizons, intensities and waits use original time units, including
  when training rescaled time. Forecasts return count/wait quantiles, event
  probabilities and at most 50 sample paths with 50 events each, with truncation
  flags. Non-finite censored waits are JSON strings such as ``"inf"``.
  Hitting queries additionally take ``types``; A-before-B takes disjoint
  ``types_a`` and ``types_b``. Queries return probability, Monte Carlo standard
  error, path count and method. Path counts must be between 1 and 1000.
  Model-specific forecast/query restrictions still apply.

Opt-in training and test policy
-------------------------------

Explicitly add ``train`` to ``EASYTPP_MCP_TOOLS`` to expose
``start_training(config_path_or_dict, run_report_path)`` and
``training_status(handle)``. Training accepts the same resolved runner config
format, starts a background Python subprocess, and returns a JSON handle with
PID, absolute report path, log path and status path. Retain that handle for
status calls. Reports must have a new path. Job config, status and logs persist
in a sibling job directory. Configured output/checkpoint locations are discarded;
``base_dir`` and output paths in ``specs`` resolve inside that directory. The
explicit ``run_report_path`` argument selects the report destination. Only one
launched training worker may be active at a time. Status returns the process/worker state and a
bounded report summary without ``test_during_training``; partial report writes
are retried on the next call.
There is no cancellation tool; launched jobs can outlive the MCP server.

MCP training **always** sets ``evaluate_test_during_training=False``, even if
it was enabled in the supplied config. It uses training and validation splits
and never loads or evaluates the test split. Test evaluation remains an explicit
core-library operation (``runner.evaluate(split='test')``), separate from these
training tools. The default server exposes no training tools.
