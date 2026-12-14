import os, sys, tempfile, shutil
from streamlit.testing.v1 import AppTest
H = os.path.dirname(os.path.abspath(__file__)); C = []
def check(n, ok, d=""):
    C.append(bool(ok)); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))
at = AppTest.from_file(os.path.join(H, "_mt_export_page.py"), default_timeout=300).run()
check("export tab renders, nothing saved yet", not at.exception and "mt_bulk_last" not in at.session_state, str(at.exception)[:200])
at.button(key="mt_dc_render").click().run()
check("double-couple figures drawn and offered for download", not at.exception and "mt_dc_figs" in at.session_state
      and len([d for d in at.get("download_button") if "double couple" in d.label or "full vs DC" in d.label]) == 4,
      str(at.exception)[:200])
tmp = tempfile.mkdtemp()
at.text_input(key="mt_bulk_base_dir").set_value(tmp).run()
at.button(key="mt_bulk_go").click().run()
last = at.session_state["mt_bulk_last"]
check("Save all writes into <folder>/<event>", not at.exception and os.path.isdir(os.path.join(tmp, "38577831"))
      and len(last["written"]) >= 15, f"{len(last['written'])} files in {last['seconds']} s")
at.button(key="mt_bulk_zipbtn").click().run()
check("ZIP offered", not at.exception and at.session_state["mt_bulk_zip"][0] == "38577831")
shutil.rmtree(tmp, ignore_errors=True)
print("=" * 60); print(f"{sum(C)}/{len(C)} checks passed"); sys.exit(0 if all(C) else 1)
