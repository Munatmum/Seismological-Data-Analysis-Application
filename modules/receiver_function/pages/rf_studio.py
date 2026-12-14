"""
Receiver Function Studio as a standalone page:

    streamlit run modules/receiver_function/pages/rf_studio.py
"""
from __future__ import annotations

import os
import sys

import streamlit as st

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:                                        # pragma: no cover
    sys.path.insert(0, _ROOT)

from modules.receiver_function.ui.studio import render                           # noqa: E402

if __name__ == "__main__":
    st.set_page_config(page_title="Receiver Functions", page_icon="📡", layout="wide")
render()
