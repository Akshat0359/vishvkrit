"""Stub — the speech denoising verifier does not use semantic_audit."""
from __future__ import annotations

from typing import Any


def audit_selected_failures(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"status": "skipped", "row_count": 0, "corrections": [], "usage": {}}
