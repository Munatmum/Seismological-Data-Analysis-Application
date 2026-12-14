"""Small shared helpers for the source-parameter module (no Streamlit imports)."""
from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = ["print_with_callback"]


def print_with_callback(msg: str, log_callback: Optional[Callable[[str], Any]] = None) -> None:
    """Emit a progress/diagnostic message to the UI log sink, or to stdout if none."""
    if log_callback:
        log_callback(msg)
    else:
        print(msg)
