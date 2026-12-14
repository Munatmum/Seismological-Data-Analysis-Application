import os, sys, tempfile, shutil
from streamlit.testing.v1 import AppTest
H = os.path.dirname(os.path.abspath(__file__)); C = []
sys.path.insert(0, os.path.abspath(os.path.join(H, "..", "..")))
def check(n, ok, d=""):
    C.append(bool(ok)); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))
at = AppTest.from_file(os.path.join(H, "_fm_export_page.py"), default_timeout=300).run()
check("FMS export tab renders", not at.exception, str(at.exception)[:300])
tmp = tempfile.mkdtemp()
at.text_input(key="fm_bulk_base_dir").set_value(tmp).run()
at.button(key="fm_bulk_go").click().run()
last = at.session_state["fm_bulk_last"]
check("Save all writes into <folder>/<event>", not at.exception and len(last["written"]) >= 12,
      f"{len(last['written'])} files in {last['seconds']} s")
shutil.rmtree(tmp, ignore_errors=True)
# ratio figure with synthetic ratios
import types, numpy as np, matplotlib; matplotlib.use("Agg")
from modules.focmec import plots as P
sol = types.SimpleNamespace(station_table=[{"kind": "SV/P", "station": f"S{i}", "observed": 0.1 * i, "predicted": 0.1 * i + 0.05} for i in range(6)])
check("ratio-fit figure builds when ratios exist", P.ratio_fit_mpl(sol) is not None)
print("=" * 60); print(f"{sum(C)}/{len(C)} checks passed"); sys.exit(0 if all(C) else 1)
