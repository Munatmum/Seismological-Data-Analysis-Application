"""
Run every test file of the application and print one summary table.

    cd ~/streamlit_app
    python tools/run_all_tests.py            # everything (about 15-25 min)
    python tools/run_all_tests.py tests/ml   # one folder

The suites are of two kinds: pytest files (functions named test_*) and older
self-checking scripts that print their own checks and exit 0/1. This runner
tries pytest first and falls back to running the file as a script when the
file exits by itself. A summary of passed/failed files and test counts is
written to tests_summary.txt in the application folder.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOTS = ["tests"]


def find_files(targets):
    files = []
    for t in targets:
        t = os.path.join(APP, t)
        if os.path.isfile(t):
            files.append(t)
            continue
        for d, dirs, fs in os.walk(t):
            dirs[:] = [x for x in dirs if x not in ("__pycache__", "backup")]
            files += [os.path.join(d, f) for f in fs if f.startswith("test_") and f.endswith(".py")]
    return sorted(set(files))


def run(cmd, timeout=1800):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([APP, os.path.dirname(APP), env.get("PYTHONPATH", "")])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=APP, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr, time.time() - t0
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT", time.time() - t0


def main(argv=None):
    targets = (argv if argv is not None else sys.argv[1:]) or ROOTS
    files = find_files(targets)
    rows, n_pass, n_fail = [], 0, 0
    print(f"{len(files)} test files\n")
    for f in files:
        rel = os.path.relpath(f, APP)
        code, out, dt = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f])
        kind = "pytest"
        # A file that runs its checks at import time (a script) ends with
        # SystemExit; pytest then reports "no tests ran" (exit 5) or, when a
        # check failed, a collection error. Either way, run it as a script.
        if code == 5 or "SystemExit" in out:
            code, out, dt = run([sys.executable, f])
            kind = "script"
        m_p = re.search(r"(\d+) passed", out)
        m_f = re.search(r"(\d+) failed", out)
        m_c = re.search(r"(\d+)/(\d+) checks passed", out)
        if kind == "pytest":
            passed = int(m_p.group(1)) if m_p else 0
            failed = int(m_f.group(1)) if m_f else (0 if code == 0 else 1)
        elif m_c:
            passed, total = int(m_c.group(1)), int(m_c.group(2))
            failed = total - passed
        else:
            passed, failed = (1, 0) if code == 0 else (0, 1)
        status = "PASS" if code == 0 else ("TIMEOUT" if code == -9 else "FAIL")
        n_pass += passed
        n_fail += failed
        tail = "\n".join(out.strip().splitlines()[-12:]) if code != 0 else ""
        rows.append((rel, kind, status, passed, failed, dt, tail))
        print(f"{status:<7} {kind:<6} {passed:>4} ok {failed:>3} bad {dt:6.1f}s  {rel}")
        if status != "PASS":
            print("        " + tail.replace("\n", "\n        "))
    bad_files = [r for r in rows if r[2] != "PASS"]
    summary = (f"\n{len(rows)} files: {len(rows) - len(bad_files)} passed, {len(bad_files)} failed. "
               f"Individual tests/checks: {n_pass} passed, {n_fail} failed.\n")
    print(summary)
    with open(os.path.join(APP, "tests_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Run {time.strftime('%Y-%m-%d %H:%M')}  Python {sys.version.split()[0]}\n")
        for r in rows:
            fh.write(f"{r[2]:<7} {r[1]:<6} {r[3]:>4} ok {r[4]:>3} bad {r[5]:6.1f}s  {r[0]}\n")
        fh.write(summary)
        for r in bad_files:
            fh.write(f"\n--- {r[0]} (last lines of its output) ---\n{r[6]}\n")
    return 0 if not bad_files else 1


if __name__ == "__main__":
    sys.exit(main())
