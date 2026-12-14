"""
Focal Mechanism — Streamlit page.

Deliberately thin, like the Earthquake Location page: it fixes the import
path, configures the page and hands over to ``modules.focmec.ui.render()``.
All of the science and all of the interface live in ``modules/focmec/`` and
``modules/mechanism/``, so the method can be imported from a notebook, scripted
over a whole catalogue, or unit tested without Streamlit being involved.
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
    page_title="Focal Mechanism",
    page_icon="📐",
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

from modules.focmec import ui as focmec_ui


def main() -> None:
    with st.sidebar:
        st.markdown("<div class='eq-sidebar-section'>INFO</div>",
                    unsafe_allow_html=True)
        with st.expander("Method Summary", expanded=False):
            st.markdown(
                "- **Data**: P first motions, and S/P, SH/P or SV/P amplitude "
                "ratios corrected for the free surface, the exact 1-D ray-tube "
                "spreading and the source-side elastic properties\n"
                "- **Search**: grid over orientations sampled uniformly in "
                "solid angle, with a 1° local refinement\n"
                "- **Likelihood**: probabilistic polarity model (Walsh, Arnold "
                "& Townend 2009) so near-nodal readings are uninformative "
                "rather than binding; Laplace likelihood for the ratios\n"
                "- **Uncertainty**: the search is repeated over an ensemble of "
                "perturbed velocity models and hypocentres drawn from the "
                "location posterior; the spread of the acceptable solutions "
                "*is* the uncertainty (Hardebeck & Shearer 2002)\n"
                "- **Quality**: fault-plane RMS, station distribution ratio "
                "and posterior concentration, graded A–D\n"
                "- **Stress**: Michael (1984, 1987) inversion with a bootstrap "
                "and Vavryčuk (2014) fault-plane selection"
            )

    try:
        focmec_ui.render()
    except Exception:
        st.error("The Focal Mechanism page encountered an unexpected error.")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
