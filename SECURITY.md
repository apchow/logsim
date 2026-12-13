# Security policy

## Supported versions

Only the latest release on `main` receives fixes.

## Reporting a vulnerability

**Don't open a public issue.** Use GitHub's private vulnerability reporting: the *Security* tab, then *Report a vulnerability*. Include the version or commit, the steps to reproduce, and the impact. Expect an acknowledgement within 7 days.

## Scope notes

- The FastAPI and MCP servers and the Streamlit dashboard are meant for **local or trusted-network use**. The REST API requires an `X-API-Key` header when `LOGSIM_API_KEY` is set; the MCP server and the dashboard have no authentication. Don't expose any of them to the internet without TLS and authentication in front.
- The REST API only reads datasets from and writes outputs to `data/`, `examples/` and `artifacts/` (or `LOGSIM_DATA_ROOTS`), checks names that become file paths, and caps per-request work. See [docs/api.md](docs/api.md#access-and-input-limits).
- `logisticsbt evaluate` reads local files only and makes no network calls.
- The optional Gemini analyst sends experiment summaries to Google only when `GEMINI_API_KEY` is set.
