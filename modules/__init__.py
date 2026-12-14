"""
Modules package.

The heavyweight science packages (``location``, ``mechanism``, ``focmec``,
``mtinv``) are deliberately **not** imported here.  Each pulls in ObsPy,
SciPy and Plotly and costs a second or more to import; a Streamlit page that
needs one imports it directly, so opening the Data Processing page does not
pay for the moment-tensor code.  ``from modules import mechanism`` still
works -- Python imports the sub-package on demand.
"""
from . import data_processing
from . import source_params
from . import ibspe

__all__ = [
    "data_processing", "source_params", "ibspe",
    # imported on demand, not at package import time:
    "location", "mechanism", "focmec", "mtinv",
]
