import os, sys, types
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests", "focmec")); sys.path.insert(0, os.path.dirname(__file__))
import streamlit as st
from modules.focmec import ui as fm_ui
if fm_ui.STATE_KEY not in st.session_state:
    from test_fm_bulk import solved_session
    s, proj = solved_session()
    st.session_state[fm_ui.STATE_KEY] = s
    st.session_state["_proj"] = proj
ss = st.session_state[fm_ui.STATE_KEY]; proj = st.session_state["_proj"]
ctx = types.SimpleNamespace(event_id="EVT1", origin=proj.origins[0], velocity_model=proj.velocity_model,
                            project=None, magnitudes=[])
fm_ui._tab_export(ss, ctx)
