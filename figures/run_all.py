#!/usr/bin/env python
"""
Regenerate all manuscript figure outputs. From code/:

    python figures/run_all.py            # all eight figures
    python figures/run_all.py --only=fig04   # just one (any figNN name)

Runs the figure scripts in manuscript order and drops the results into
../manuscript/figs/. All scripts need matplotlib (Agg; no display) and
results/*.json produced by run_all.py; the TikZ schematics (fig02, fig03)
additionally need `tectonic` and poppler's `pdftoppm` to compile the
standalone vector PDF and its 300-dpi PNG preview. Exits 0 when every figure
was produced.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# In manuscript (compiled-PDF) order:
#   Fig 1 = fig01, Fig 2 = fig14, Fig 3 = fig12, Fig 4 = fig02,
#   Fig 5 = fig09, Fig 6 = fig03, Fig 7 = fig13, Fig 8 = fig11.
STEPS = [
    ("fig01", "fig01_method.py"),
    ("fig02", "fig14_audit_flow.py"),
    ("fig03", "fig12_streaming_jacobian.py"),
    ("fig04", "fig02_e1.py"),
    ("fig05", "fig09_ci_stability.py"),
    ("fig06", "fig03_e2.py"),
    ("fig07", "fig13_aip_histograms.py"),
    ("fig08", "fig11_cohort_design.py"),
]


def main():
    only = None
    if any(a.startswith("--only=") for a in sys.argv):
        only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")][0]
    steps = STEPS if only is None else [s for s in STEPS if s[0] == only]
    if not steps:
        print(f"unknown figure id {only!r}; choose from {[s[0] for s in STEPS]}")
        return 2
    failures = 0
    for fid, script in steps:
        print(f"=== {fid} ({script})", flush=True)
        rc = subprocess.call([PY, str(ROOT / "figures" / script)], cwd=ROOT)
        if rc:
            failures += 1
            print(f"  !! {script} failed (rc={rc})", flush=True)
    print(("\nALL FIGURES OK" if failures == 0
           else f"\n{len(failures)} FIGURE FAILURES"), flush=True)
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())