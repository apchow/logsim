# Security policy

## Supported versions

Only the latest release on `main` receives fixes.

## Reporting a vulnerability

**Don't open a public issue.** Use GitHub's private vulnerability reporting: the *Security* tab, then *Report a vulnerability*. Include the version or commit, the steps to reproduce, and the impact. Expect an acknowledgement within 7 days.

## Scope notes

- The FastAPI, MCP and Gradio servers are meant for **local or trusted-network use**. They have no authentication. Don't expose them to the internet without a reverse proxy that adds it.
- `logisticsbt evaluate` reads local files only and makes no network calls.
- The optional Gemini analyst sends experiment summaries to Google only when `GEMINI_API_KEY` is set.
