"""
Receiver Function page.

A shim only: the page configuration is set here and the interface lives in
``modules.receiver_function.ui.studio`` (sidebar for global parameters and five tabs).
"""
from __future__ import annotations

import os
import sys

import streamlit as st

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

st.set_page_config(page_title="Receiver Functions", page_icon="📡", layout="wide")

from modules.receiver_function.ui.studio import render                          # noqa: E402

render()
