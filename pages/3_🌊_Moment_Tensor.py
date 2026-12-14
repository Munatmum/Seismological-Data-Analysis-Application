"""
Moment Tensor — Streamlit page.

A shim, like the Earthquake Location and Focal Mechanism pages: it fixes the
import path, configures the page and hands over to ``modules.mtinv.ui.render()``.
All of the science lives in ``modules/mtinv/`` and ``modules/mechanism/``, so
the inversion can be scripted over a catalogue without Streamlit.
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
    page_title="Moment Tensor",
    page_icon="🌊",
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

from modules.mtinv import ui as mt_ui


def main() -> None:
    with st.sidebar:
        st.markdown("<div class='eq-sidebar-section'>INFO</div>",
                    unsafe_allow_html=True)
        with st.expander("Method Summary", expanded=False):
            st.markdown(
                "- **Green's functions**: discrete wavenumber integration "
                "(Bouchon 1981) with Kennett reflection matrices, in the "
                "project's own velocity model, complete with surface waves "
                "and near-field terms\n"
                "- **Validation**: with one layer and no free surface the "
                "engine reproduces the exact closed-form whole-space "
                "solution (Aki & Richards eq. 4.29) to the sampling error\n"
                "- **Inversion**: linear least squares for the full or "
                "deviatoric tensor; an exact grid search for a pure double "
                "couple; one cross-correlation time shift per station\n"
                "- **Depth**: the variance-reduction curve, not a single "
                "number — a flat curve means the depth is unresolved\n"
                "- **Uncertainty**: leave-one-out jackknife and a bootstrap "
                "over stations, which is what decides whether a "
                "non-double-couple component is required by the data\n"
                "- **Output**: source type on the Tape & Tape lune, QuakeML "
                "with a GCMT-frame tensor, and a methods paragraph"
            )

    try:
        mt_ui.render()
    except Exception:
        st.error("The Moment Tensor page encountered an unexpected error.")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
