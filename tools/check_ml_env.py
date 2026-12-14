"""
Check that this machine can run every AI/ML feature of the application.

    cd ~/streamlit_app
    python tools/check_ml_env.py            # full check, downloads picker weights once
    python tools/check_ml_env.py --offline  # skip the weight downloads

It reports, in order:
  1. Python version and every required / optional library with its version;
  2. PyTorch device (CPU or CUDA GPU);
  3. the four SeisBench pickers: download the pretrained weights the
     application uses and run each on a test stream;
  4. the application's own wrappers: phase picker, picker ensemble, spectral CNN,
     trace QC.

Nothing is changed in the application or its projects. Exit code 0 means every
required item passed; failures are listed at the end.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for p in (APP, os.path.dirname(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

REQUIRED = ["streamlit", "numpy", "scipy", "pandas", "matplotlib", "plotly", "obspy",
            "emcee", "yaml", "sklearn", "torch", "seisbench"]
OPTIONAL = ["cartopy", "netCDF4", "openpyxl", "docx", "pytest", "pymc"]
# (model class, weight set) exactly as the application loads them
PICKERS = [("PhaseNet", "original"), ("EQTransformer", "original"),
           ("GPD", "original"), ("EQTP", "ncedc")]

failures: list[str] = []


def ok(msg):
    print(f"  [ OK ] {msg}")


def bad(msg, required=True):
    print(f"  [{'FAIL' if required else 'warn'}] {msg}")
    if required:
        failures.append(msg)


def section(title):
    print("\n" + title + "\n" + "-" * len(title))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--offline", action="store_true", help="skip downloading SeisBench weights")
    args = ap.parse_args(argv)

    section("1. Python and libraries")
    v = sys.version_info
    if v >= (3, 10):
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        bad(f"Python {v.major}.{v.minor}: SeisBench needs 3.10 or newer")
    for name in REQUIRED + OPTIONAL:
        try:
            m = importlib.import_module(name)
            ok(f"{name:<11} {getattr(m, '__version__', '?')}")
        except Exception as exc:                                  # noqa: BLE001
            bad(f"{name:<11} not importable ({exc.__class__.__name__}: {exc})",
                required=name in REQUIRED)
    try:
        importlib.import_module("tensorflow")
        print("  [info] TensorFlow is installed but the application does not use it.")
    except Exception:                                             # noqa: BLE001
        print("  [info] TensorFlow not installed - correct, the application does not use it.")

    section("2. PyTorch device")
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"CUDA GPU: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
        else:
            ok(f"CPU only (torch {torch.__version__}) - fine for picking event windows")
    except Exception as exc:                                      # noqa: BLE001
        bad(f"torch unusable: {exc}")

    section("3. SeisBench pretrained pickers")
    try:
        import numpy as np
        import seisbench
        import seisbench.models as sbm
        from obspy import Stream, Trace, UTCDateTime
        print(f"  SeisBench cache: {seisbench.cache_root}")
        rng = np.random.default_rng(1)
        st = Stream()
        for sta in ("TST1", "TST2"):
            for c in "ZNE":
                x = rng.normal(0, 1, 100 * 150)
                n = 15000 - 5000
                x[5000:] += 20 * np.sin(np.arange(n) / 4.0) * np.exp(-np.arange(n) / 1500)
                st += Trace(x, header=dict(network="XX", station=sta, channel="HH" + c,
                                           sampling_rate=100.0,
                                           starttime=UTCDateTime(2020, 1, 1)))
        for cls, w in PICKERS:
            if not hasattr(sbm, cls):
                bad(f"{cls}: not in this SeisBench version (upgrade: pip install -U seisbench)")
                continue
            if args.offline:
                print(f"  [skip] {cls} weights '{w}' (offline)")
                continue
            t0 = time.time()
            try:
                model = getattr(sbm, cls).from_pretrained(w)
                model.eval()
                kw = {} if cls == "GPD" else {"P_threshold": 0.3, "S_threshold": 0.3}
                out = model.classify(st, **kw)
                ok(f"{cls:<13} weights '{w}' loaded and ran in {time.time() - t0:5.1f} s "
                   f"({len(out.picks)} picks on the synthetic test stream)")
            except Exception as exc:                              # noqa: BLE001
                bad(f"{cls} weights '{w}': {exc.__class__.__name__}: {str(exc)[:160]}")
                if "download" in str(exc).lower() or "proxy" in str(exc).lower() \
                        or "connection" in str(exc).lower():
                    print("         -> network problem. Try:  python -c \"import seisbench; "
                          "seisbench.use_backup_repository()\"  and run this check again.")
    except Exception as exc:                                      # noqa: BLE001
        bad(f"SeisBench check could not run: {exc}")

    section("4. Application wrappers")
    try:
        from modules.ml.phase_picker.model import PhasePicker
        if args.offline:
            print("  [skip] PhasePicker (offline)")
        else:
            for name in ("phasenet", "eqtransformer", "gpd", "eqtp"):
                p = PhasePicker(name)
                (ok if p.is_available() else bad)(
                    f"PhasePicker('{name}') {'ready' if p.is_available() else p.error[:140]}")
    except Exception as exc:                                      # noqa: BLE001
        bad(f"phase picker wrapper: {exc}")
    try:
        import numpy as np
        from modules.ml.source_params.model import SourceParamsMLModel
        m = SourceParamsMLModel()
        if not m.is_available():
            bad(f"spectral CNN: {m.error[:160]}")
        else:
            f = np.logspace(-0.5, 1.5, 300)
            omega0, fc, ts = 1e-6, 4.0, 0.02
            disp = omega0 * np.exp(-np.pi * f * ts) / (1 + (f / fc) ** 2)
            r = m.predict_spectral(f, 2 * np.pi * f * disp, motion="Velocity")
            if r.get("ok"):
                ok(f"spectral CNN ({m.method}): fc {r['fc_hz']:.2f} Hz for a true 4.00 Hz, "
                   f"t* {r['tstar_s']:.3f} s for a true 0.020 s")
            else:
                bad(f"spectral CNN prediction failed: {r.get('reason')}")
    except Exception as exc:                                      # noqa: BLE001
        bad(f"spectral CNN: {exc}")
    try:
        from obspy import read
        from modules.ml.quality.model import TraceQC
        rows = TraceQC().assess(list(read()))
        ok(f"TraceQC assessed {len(rows)} example traces")
    except Exception as exc:                                      # noqa: BLE001
        bad(f"TraceQC: {exc}")

    section("Result")
    if failures:
        print(f"  {len(failures)} required item(s) failed:")
        for f_ in failures:
            print("   - " + f_)
        return 1
    print("  All required AI/ML components are working.")
    print("  Next: python -m pytest -q tests/ml   then   streamlit run main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
