from __future__ import annotations

"""Small albumentations compatibility layer for unpickling YOLO checkpoints."""

from typing import Any


class SerializableStub:
    """Pickle-friendly placeholder for training-only transform objects."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["state"] = state

    def __getattr__(self, name: str) -> Any:
        if name == "targets":
            return {}
        if name.startswith("apply") or name.startswith("get_"):
            return lambda *args, **kwargs: None
        return None


__all__ = ("SerializableStub",)
