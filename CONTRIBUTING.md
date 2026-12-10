# Contributing to logsim

Thanks for helping. logsim aims to be a simulator whose numbers you can trust, so every change keeps three things true: the validation page passes, the benchmark reproduces, and the documented interfaces match the code.

## Set up

```bash
uv sync --extra dev          # Python 3.12, CPU-only torch
uv run pytest -q             # full suite, a few minutes
```

## Before you open a pull request

CI runs these, and so should you:

```bash
uv run ruff check .
uv run mypy app
uv run logisticsbt verify-data            # synthetic data hash
uv run python -m app.contracts --check    # API / MCP / Gradio match docs/contracts and docs/api.md
uv run python -m app.validation --check   # docs/validation.md is current and its checks pass
uv run pytest -q
```

If you change **engine behaviour**, regenerate and commit:

```bash
uv run python -m app.validation           # docs/validation.md
uv run logisticsbt benchmark              # docs/results/benchmark.{md,json}, about 10 minutes
uv run logisticsbt evaluate --bundle examples/byod_template/example \
    --out examples/byod_template/example_report --n-seeds 5
```

If you change an **API route, MCP tool or Gradio endpoint**, run `uv run python -m app.contracts` and update the table in `docs/api.md`. The contract tests fail otherwise, by design.

## Rules

- Never weaken a test, a validation tolerance or a constraint to get to green. If a check is wrong, fix the check and explain why in the PR.
- New numbers need a source: a hand derivation (see `app/validation/cases.py`), a published benchmark, or a seeded, hashed run.
- Keep synthetic data clearly labelled as synthetic.

## Licensing of contributions

logsim is dual-licensed: AGPL-3.0-or-later, plus a commercial license that funds the project ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)). To keep that possible, every outside contribution must be covered by the [Contributor License Agreement](CLA.md). Tick the CLA line in the pull-request template; a CI check enforces it. You keep your copyright.

## Good first issues

See [docs/good-first-issues.md](docs/good-first-issues.md).
