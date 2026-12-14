import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
import test_fdsn_fetch as T
from modules.data_processing import fdsn_fetch as F
_fake = T.FakeClient()
F.make_client = lambda s, timeout=120.0: _fake
F._catalog_client = lambda n, timeout=60.0: T.FakeCatalog()
import streamlit as st
st.set_page_config(layout="wide")
from modules.data_processing.fetch_ui import render_download_tab
render_download_tab()
