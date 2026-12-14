"""
Streamlit layer for the receiver-function module.

Everything in this package draws; nothing in it computes. The science lives in
``modules.receiver_function.core``, which imports no Streamlit and can be driven from a script, a test
or another module without a browser anywhere in sight. That split is what lets the Data
Processing module call ``modules.receiver_function.core.rf_import`` directly, and it is what makes the
core testable.

The page is drawn by :mod:`modules.receiver_function.ui.studio`.
"""
from __future__ import annotations

__all__ = ["state"]
