#!/usr/bin/env python3
"""Run the five-loop model scripts and the analysis pipeline."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
ANALYSIS = ROOT / "analysis"
DATA_OUT = ROOT / "data" / "model_outputs"
DATA_OUT.mkdir(parents=True, exist_ok=True)

def run(cmd, cwd):
    print("\n$", " ".join(str(x) for x in cmd), "(cwd=%s)" % cwd, flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)

for script in ["proteostasis_link.py", "mtqc_clock.py", "epi_clock.py",
               "asr_ros_link.py", "telomere_clock.py", "proteostasis_mtqc_coupled.py"]:
    run([sys.executable, CODE / script], cwd=CODE)

for pattern in ("*_output.json", "*_calibration*.json"):
    for f in CODE.glob(pattern):
        shutil.move(str(f), DATA_OUT / f.name)

run([sys.executable, ANALYSIS / "joint_sensitivity.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "threshold_and_matching_checks.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "ros_lookup_control.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "threshold_resolution_audit.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "dense_and_upstream_controls.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "single_parameter_scan.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "build_fig5_sensitivity.py"], cwd=ANALYSIS)
run([sys.executable, ANALYSIS / "build_figures_microline.py"], cwd=ANALYSIS)
print("\nDone.")
