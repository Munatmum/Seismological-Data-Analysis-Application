"""Run the validation suites of the mechanism, focmec and mtinv modules.

    python tests/run_mechanism_suites.py                  # everything
    python tests/run_mechanism_suites.py greens inversion # by keyword
    python tests/run_mechanism_suites.py --fast           # skip the slow ones

Each suite is a standalone script that prints one line per check and exits
non-zero if any of them failed, so they are run as subprocesses: a suite that
crashes cannot take the runner with it, and the exit code is the answer.

Every check is a comparison against an analytic solution, an independent
derivation, a conservation law or a synthetic recovery experiment.  The
numbers printed here are the ones quoted in ``docs/FOCAL_MECHANISM.md`` and
``docs/MOMENT_TENSOR.md``.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

SUITES = [
    # (title, path, slow?)
    ("Moment-tensor algebra and source geometry", "tests/mechanism/test_tensor.py", False),
    ("Radiation patterns and free surface", "tests/mechanism/test_radiation.py", False),
    ("Ray geometry and beachballs", "tests/mechanism/test_geometry.py", False),
    ("Sensor choice, orientation and fitting window", "tests/mechanism/test_components.py", False),
    ("Focal mechanism: grid search", "tests/focmec/test_search.py", True),
    ("Focal mechanism: stress inversion", "tests/focmec/test_stress.py", False),
    ("Focal mechanism: page and data contract", "tests/focmec/test_ui_and_exchange.py", False),
    ("Whole-space Green's functions (exact)", "tests/mtinv/test_wholespace.py", False),
    ("Layered propagation: scattering matrices", "tests/mtinv/test_propagator.py", False),
    ("Layered Green's functions (wavenumber integration)", "tests/mtinv/test_greens.py", True),
    ("Moment tensor inversion", "tests/mtinv/test_inversion.py", True),
    ("Moment tensor: page, preparation and export", "tests/mtinv/test_ui_and_export.py", False),
]

_SUMMARY = re.compile(r"(\d+)\s*/\s*(\d+)\s+checks passed")


def main() -> int:
    args = [a for a in sys.argv[1:]]
    fast = "--fast" in args
    wanted = [a.lower() for a in args if not a.startswith("--")]

    total_ok = total_all = 0
    failed = []
    t_all = time.time()
    for title, path, slow in SUITES:
        if fast and slow:
            continue
        if wanted and not any(w in path.lower() or w in title.lower()
                              for w in wanted):
            continue
        print("=" * 78)
        print(f"{title}\n    {path}")
        print("=" * 78)
        t0 = time.time()
        proc = subprocess.run([sys.executable, os.path.join(_ROOT, path)],
                              cwd=_ROOT, capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        m = None
        for line in out.splitlines():
            mm = _SUMMARY.search(line)
            if mm:
                m = mm
        for line in out.splitlines():
            if line.strip().startswith("FAIL"):
                print("   " + line.strip())
        if m:
            ok, all_ = int(m.group(1)), int(m.group(2))
            total_ok += ok
            total_all += all_
            status = "PASS" if proc.returncode == 0 else "FAIL"
            print(f"  [{status}] {ok}/{all_} checks   ({time.time() - t0:.1f} s)")
        else:
            print(f"  [FAIL] the suite produced no summary "
                  f"({time.time() - t0:.1f} s)")
            print(out[-2000:])
        if proc.returncode != 0:
            failed.append(title)
        print()

    print("=" * 78)
    if failed:
        print(f"{len(failed)} SUITE(S) FAILED: " + "; ".join(failed))
    else:
        print("ALL SUITES PASSED")
    print(f"   {total_ok}/{total_all} checks, total {time.time() - t_all:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
