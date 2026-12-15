# EasyTPP agent skills

These [Agent Skills](https://agentskills.io/specification) combine portable
Markdown instructions with optional Python CLI helpers:

- [easytpp-train-evaluate](easytpp-train-evaluate/SKILL.md): inspect data, train
  with validation early stopping, review a JSON report, and explicitly opt in to
  one final held-out test.
- [easytpp-forecast-query](easytpp-forecast-query/SKILL.md): restore a checkpoint,
  forecast event paths, or estimate hitting and A-before-B probabilities with uncertainty.

With any agent, ask it to read the relevant `SKILL.md` and follow its steps.
Codex and other agents can read these files directly; no plugin is needed.
Install EasyTPP (`pip install -e .` from this checkout) in the Python environment
used by the scripts. Each script has `--help`. Scripts work with an installed
EasyTPP and do not depend on their location inside this repository. Relative
documentation links refer to the source checkout.

For Claude Code, this repository includes a minimal
[plugin marketplace](https://code.claude.com/docs/en/plugins/create-marketplace).
From the repository root, register it and install its single plugin:

```sh
claude plugin marketplace add .
claude plugin install easytpp-skills@easytpp
```

Then request `/easytpp-skills:easytpp-train-evaluate` or
`/easytpp-skills:easytpp-forecast-query` in a Claude Code session. The marketplace
entry points to these same skill folders. Installing the skills does not install
Python dependencies or authorize a training run; follow the user's execution constraints.
