MCP tools
=========

These functions are usable without the optional MCP SDK. Data tools reject
pickle; inspection is restricted to training and validation splits. See
:doc:`../user_manual/mcp` for resource limits and background worker policy.

.. automodule:: easy_tpp.mcp.tools
   :members: inspect_dataset, validate_records, list_runs, get_run_report, diagnose_run, start_training, training_status
