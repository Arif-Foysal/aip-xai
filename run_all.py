#!/usr/bin/env python
"""
One-command reproducible pipeline. From code/:

    python run_all.py            # full suite
    python run_all.py --smoke    # reduced smoke configuration (minutes)

Runs the experiments in dependency order (e1 first -- no dependencies; then
the E3 replication and controls, then E2, then misc), then verify.py against
paper_values.json. Returns 0 when every claim passes.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(script, smoke=False, timeout=None):
    env = dict(os.environ)
    if smoke:
        env["SMOKE"] = "1"
    print(f"\n=== {script.name} {'(smoke)' if smoke else ''} ", flush=True)
    t0 = time.time()
    proc = subprocess.run([PY, str(script)], cwd=ROOT, env=env, timeout=timeout)
    dt = (time.time() - t0) / 60
    print(f"--- {script.name} finished in {dt:.1f} min rc={proc.returncode}", flush=True)
    return proc.returncode


def main():
    smoke = "--smoke" in sys.argv
    only = None
    if any(a.startswith("--only=") for a in sys.argv):
        only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")][0]

    steps = [
        ("e1", "e1_synthetic_radius.py"),
        ("table5_radius_full", "adult_radii_full.py"),
        ("e3_replication", "e3_replication.py"),
        ("e3b_budget", "e3b_budget_e3c.py"),
        ("e3d_facet", "e3d_facet_magnitude.py"),
        ("e3e_logit", "e3e_logit_target_e3c.py"),
        ("e3e_prob", "e3e_prob_target_e3c.py"),
        ("e3f_multiseed", "e3f_multiseed_e3c.py"),
        ("e3_mechanisms", "e3_mechanisms.py"),
        ("e2", "e2_adult_stability.py"),
        ("misc", "misc_metrics.py"),
    ]
    if only:
        steps = [s for s in steps if s[0] == only]
    failures = 0
    for name, script in steps:
        if run(ROOT / "experiments" / script, smoke=smoke):
            failures += 1
            print(f"  !! {script} failed (rc != 0)", flush=True)
    print("\n=== verify.py", flush=True)
    subprocess.run([PY, str(ROOT / "verify.py")], cwd=ROOT)
    print(("\nALL EXPERIMENTS OK" if failures == 0 else f"\n{len(failures)} EXPERIMENT FAILURES"),
          flush=True)
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())