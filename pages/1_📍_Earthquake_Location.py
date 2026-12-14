"""
Earthquake Location — Streamlit page.

This file is deliberately thin: it fixes the import path, configures the page
and hands over to ``modules.location.ui.render()``.  All of the science and all
of the interface live in ``modules/location/``, so the module can be imported
from a notebook, scripted over a whole catalogue, or unit tested without
Streamlit being involved.
"""

import os
import sys
import traceback

import streamlit as st

# ---------------------------------------------------------------- imports
_HERE = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT = os.path.abspath(os.path.join(_HERE, ".."))       # streamlit_app/
_PARENT = os.path.abspath(os.path.join(_APP_ROOT, ".."))     # its parent
for _p in (_APP_ROOT, _PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

st.set_page_config(
    page_title="Earthquake Location",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
      .stTabs [data-baseweb="tab-list"] {gap: 0.35rem;}
      .stTabs [data-baseweb="tab"] {padding: 0.35rem 0.9rem;}
      div[data-testid="stMetricValue"] {font-size: 1.35rem;}
      div[data-testid="stMetricDelta"] {font-size: 0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

from modules.location import ui as location_ui


def main() -> None:
    with st.sidebar:
        st.markdown("<div class='eq-sidebar-section'>INFO</div>", unsafe_allow_html=True)
        with st.expander("Method Summary", expanded=False):
            st.markdown(
                "- **Travel times**: exact ray theory in a layered half-space "
                "(direct + head waves), TauP, or a 3-D eikonal grid\n"
                "- **Location**: oct-tree sampling of posterior with EDT or "
                "Gaussian likelihood, then Levenberg-Marquardt refinement\n"
                "- **Uncertainty**: 68% confidence ellipsoid from posterior "
                "covariance; ERH and ERZ follow HYPOINVERSE convention\n"
                "- **Bayesian MCMC**: joint sampling of hypocentre, velocity scale "
                "and data-error scale\n"
                "- **Magnitudes**: spectral Mw, Wood–Anderson ML, duration Md, "
                "teleseismic mb"
            )

    try:
        location_ui.render()
    except Exception:
        st.error("The Earthquake Location page encountered an unexpected error.")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
