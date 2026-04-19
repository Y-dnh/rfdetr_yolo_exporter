from __future__ import annotations

"""Minimal RF-DETR package surface kept only for export-related code."""

import os

if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") is None:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

__all__: list[str] = []
