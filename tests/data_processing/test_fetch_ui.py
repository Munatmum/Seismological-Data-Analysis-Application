"""Click through the download tab with Streamlit's AppTest and fake data centres."""
import os, sys, tempfile, shutil
from streamlit.testing.v1 import AppTest
HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = []
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
try:
    from utils import gmt_maps
    GMT = gmt_maps.available()
except Exception:
    GMT = False
# With GMT installed the station map is a PyGMT image, otherwise a Plotly figure.
N_MAP_PLOTLY = 0 if GMT else 1
def n_map(at):
    # The page draws the map with PyGMT when GMT is installed and falls back to
    # Plotly if GMT is missing or the GMT figure fails, so either kind counts.
    return len(at.get("image")) + len(at.get("plotly_chart"))
def check(n, ok, d=""):
    CHECKS.append(ok); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))

at = AppTest.from_file(os.path.join(HERE, "_tab_page.py"), default_timeout=120).run()
check("tab renders without error", not at.exception, str(at.exception))
at.button(key="dl_ev_go").click().run()
check("event search fills the table", len(at.dataframe) >= 1 and not at.exception, str(at.exception))
ev = at.session_state["dl_event"]
check("largest event chosen by default", ev.magnitude == 7.8, ev.label())
at.button(key="dl_st_go").click().run()
check("station search runs", not at.exception and len(at.session_state["dl_rows"]) > 0, str(at.exception))
rows = at.session_state["dl_rows"]
check("suggested stations pre-selected", [r.code for r in rows if r.selected] == [r.code for r in rows if r.suggested]
      and any(r.selected for r in rows), ", ".join(r.code for r in rows if r.selected))
check("map and network table drawn", n_map(at) >= 1 and len(at.dataframe) >= 2,
      f"GMT available: {GMT}; {len(at.get('image'))} image(s), {len(at.get('plotly_chart'))} Plotly chart(s), "
      f"{len(at.dataframe)} table(s)")
# Plotly charts that belong to the map, so that the preview check counts only the waveforms.
N_MAP_PLOTLY = 0 if len(at.get("image")) >= 1 else 1
at.button(key="dl_use_all").click().run()
check("'Use all' selects every station", all(r.selected for r in at.session_state["dl_rows"]))
at.button(key="dl_pv_go").click().run()
got, failed = at.session_state["dl_preview"]
check("preview fetched and plotted", not at.exception and len(got) > 0 and len(at.get("plotly_chart")) >= 1 + N_MAP_PLOTLY,
      f"{len(got)} with data, {len(failed)} failed: {failed}; {len(at.get('plotly_chart'))} Plotly chart(s)")
at.button(key="dl_pv_drop").click().run()
check("stations without data unticked", not any(r.selected for r in at.session_state["dl_rows"] if r.code in failed))
tmp = tempfile.mkdtemp()
at.text_input(key="dl_dest").set_value(tmp).run()
at.button(key="dl_go").click().run()
rep = at.session_state["dl_report"]
check("download runs from the tab", not at.exception and len(rep.downloaded) > 0,
      f"{len(rep.downloaded)} downloaded, {len(rep.failed)} failed, {rep.files} files")
check("files on disk", os.path.isdir(os.path.join(rep.event_folder, "SAC")))
at.radio(key="dl_purpose").set_value("teleseismic").run()
at.button(key="dl_st_go").click().run()
sug = [r.code for r in at.session_state["dl_rows"] if r.suggested]
check("teleseismic purpose suggests the teleseismic stations", set(sug) == {"IU.TELE", "IU.TELE2"}, str(sug))
at.radio(key="dl_ev_mode").set_value("Type it in").run()
check("manual event entry works", not at.exception and at.session_state["dl_event"].catalog == "manual")
shutil.rmtree(tmp, ignore_errors=True)
print("=" * 60); print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
sys.exit(0 if all(CHECKS) else 1)
