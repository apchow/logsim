"""Input hardening for the public REST API.

The CLI and the local MCP stdio server run with the caller's own permissions, so they accept any
path. The REST API can be reached over a network, so every client-supplied path, identifier and
work size is checked here before it reaches the engine:

* identifiers that become file or directory names (scenario IDs, experiment names) must match
  ``SAFE_ID_PATTERN`` (no slashes, no ``..``, no leading dot);
* dataset paths and output directories must resolve inside an allowed root
  (``LOGSIM_DATA_ROOTS``, default ``data``, ``examples`` and ``artifacts`` under the working dir);
* error details never echo file contents back to the client;
* when ``LOGSIM_API_KEY`` is set, every endpoint except ``/health`` requires a matching
  ``X-API-Key`` header.
"""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from app.safe_ids import SAFE_ID_PATTERN, check_safe_id, is_safe_id

__all__ = ["SAFE_ID_PATTERN", "check_safe_id", "is_safe_id"]

DEFAULT_DATA_ROOTS = ("data", "examples", "artifacts")

# Upper bounds that keep one request from tying up the server for hours.
MAX_SEEDS = 50
MAX_SCENARIOS = 10
MAX_POLICIES = 12
MAX_ORDERS_PER_DAY = 5000
MAX_HORIZON_MINUTES = 30 * 24 * 60.0
MAX_SOLVER_SECONDS = 30.0
MAX_ROUTE_POINTS = 500
MAX_LIST_LIMIT = 5000
MAX_DETAIL_CHARS = 300

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def allowed_roots() -> list[Path]:
    """Directories the API may read datasets from and write outputs to."""
    raw = os.environ.get("LOGSIM_DATA_ROOTS", "")
    names = [p for p in raw.split(os.pathsep) if p.strip()] or list(DEFAULT_DATA_ROOTS)
    return [Path(os.path.realpath(os.path.expanduser(n))) for n in names]


def resolve_within_roots(path: str, field: str) -> str:
    """Resolve ``path`` (following symlinks) and require it to sit inside an allowed root."""
    if "\x00" in path:
        raise HTTPException(status_code=400, detail=f"{field} is not a valid path")
    # realpath + prefix check (not Path.resolve) so static analysers see the containment guard.
    resolved = os.path.realpath(path)
    for root in allowed_roots():
        base = os.path.realpath(str(root))
        if resolved == base or resolved.startswith(base + os.sep):
            return resolved
    raise HTTPException(
        status_code=403,
        detail=f"{field} must be inside one of the allowed data directories (LOGSIM_DATA_ROOTS)",
    )


_INPUT_VALUE_RE = re.compile(r"input_value=.*?(?=, input_type=|\]$|$)", re.DOTALL)


def safe_detail(exc: Exception) -> str:
    """Error text for a client: strips echoed input values and caps the length."""
    text = _INPUT_VALUE_RE.sub("input_value=<redacted>", str(exc))
    return text[:MAX_DETAIL_CHARS]


def require_api_key(request: Request, api_key: str | None = Security(_api_key_header)) -> None:
    """Enforce ``X-API-Key`` when ``LOGSIM_API_KEY`` is set; ``/health`` stays open for probes."""
    expected = os.environ.get("LOGSIM_API_KEY", "")
    if not expected or request.url.path == "/health":
        return
    if not api_key or not secrets.compare_digest(api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")
