"""Identifiers that become file or directory names (scenario IDs, experiment names).

Shared by the REST API, the MCP tools and the experiment runner so a client-supplied name can
never point outside its directory (no slashes, no ``..``, no leading dot).
"""

from __future__ import annotations

import re

SAFE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$"
_SAFE_ID_RE = re.compile(SAFE_ID_PATTERN)


def is_safe_id(value: str) -> bool:
    """True when ``value`` is safe to use as a single file or directory name."""
    return bool(_SAFE_ID_RE.fullmatch(value)) and ".." not in value


def check_safe_id(value: str, field: str) -> str:
    """Return ``value`` or raise ``ValueError`` if it could escape its directory."""
    if not is_safe_id(value):
        raise ValueError(
            f"{field} must be 1-80 characters of letters, digits, '_', '-' or '.', "
            "start with a letter or digit, and must not contain '..'"
        )
    return value
