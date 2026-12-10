## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## How it was checked

- [ ] `uv run ruff check .` and `uv run mypy app`
- [ ] `uv run pytest -q`
- [ ] If engine behaviour changed: `uv run python -m app.validation` and `uv run logisticsbt benchmark` regenerated and committed
- [ ] If an API route, MCP tool or Gradio endpoint changed: `uv run python -m app.contracts` and `docs/api.md` updated

## Contributor License Agreement

- [ ] I have read and agree to the logsim Contributor License Agreement (CLA.md, version 1.0).
