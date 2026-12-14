"""Run the full validation suite for the earthquake-location module.

    python tests/location/run_all.py            # everything
    python tests/location/run_all.py locator    # one suite, by keyword

Every check is a numerical comparison against an analytic solution, an
independent implementation, or a Monte-Carlo experiment -- not a smoke test.
The printed numbers are the ones quoted in the module documentation.
"""
import os
import sys
import time
import traceback

# The suites live in tests/location/ and import modules.location, so the path
# that has to be importable is the repository root, two levels up from here.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

SUITES = [
    ("Travel-time engines", "tests.location.test_traveltime"),
    ("Probabilistic locator", "tests.location.test_locator"),
    ("Bayesian (MCMC) locator", "tests.location.test_mcmc"),
    ("Phase picking", "tests.location.test_picker"),
    ("Magnitudes", "tests.location.test_magnitude"),
    ("Projects", "tests.location.test_project"),
    ("Undefined trial hypocentres", "tests.location.test_undefined_hypocentres"),
    ("SAC headers, inspector and comparison",
     "tests.location.test_sac_headers_and_screening"),
]


def main() -> int:
    wanted = [a.lower() for a in sys.argv[1:]]
    failures = 0
    ran = 0
    t_all = time.time()
    for title, mod_name in SUITES:
        if wanted and not any(w in mod_name.lower() or w in title.lower()
                              for w in wanted):
            continue
        print("=" * 78)
        print(title)
        print("=" * 78)
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"  [FAIL] could not import {mod_name}: {exc}")
            traceback.print_exc()
            print()
            continue
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            ran += 1
            t0 = time.time()
            try:
                fn()
                print(f"  [PASS] {name}  ({time.time() - t0:.1f} s)")
            except Exception as exc:                   # noqa: BLE001
                failures += 1
                print(f"  [FAIL] {name}: {exc}")
                traceback.print_exc()
        print()
    print("=" * 78)
    print(f"{'ALL SUITES PASSED' if failures == 0 else f'{failures} FAILURE(S)'}"
          f"   {ran} checks, total {time.time() - t_all:.1f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
