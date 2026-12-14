import os, sys, types
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
import streamlit as st
from test_mt_bulk import make_solution
from modules.mtinv import ui
ss = ui.get_state()
if ss.solution is None:
    ss.solution = make_solution()
ctx = types.SimpleNamespace(event_id="38577831", origin=None, velocity_model=None, project=None, magnitudes=[])
ui._tab_export(ss, ctx)
