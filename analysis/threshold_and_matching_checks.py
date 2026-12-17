#!/usr/bin/env python3
"""Refined threshold scans, Euler dt convergence, and dual-arm matching-point sensitivity."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SC = ROOT / "code"
sys.path.insert(0, str(SC))

import mtqc_clock as mtqc
import asr_ros_link as asr
import proteostasis_mtqc_coupled as pm
import epi_clock as epi
import telomere_clock as tel

out = {}

# 1. Refined k_mi scan (M-loop; nominal 0.28, dt = 0.05)
k_mi_grid = np.round(np.arange(0.260, 0.3001, 0.002), 3)
scan = []
for kmi in k_mi_grid:
    tr = mtqc.simulate(k={"k_mi": float(kmi)})
    scan.append({"k_mi": float(kmi), "collapse_age": mtqc.collapse_age(tr["M"])})
out["k_mi_scan"] = scan

# 2. dt convergence for M-loop at k_mi = 0.26, 0.28, 0.30
conv = {}
for kmi in (0.26, 0.28, 0.30):
    row = {}
    for dt in (0.05, 0.025, 0.0125, 0.005):
        tr = mtqc.simulate(k={"k_mi": kmi}, dt=dt)
        row[str(dt)] = mtqc.collapse_age(tr["M"])
    conv[str(kmi)] = row
out["dt_convergence_M"] = conv

# 3. Refined k_ros_asr scan (ASR loop)
ros_nat = {int(t): float(v) for t, v in zip(mtqc.YEARS, mtqc.simulate()["ROS"])}
asr_scan = []
for kr in np.round(np.arange(0.020, 0.0401, 0.002), 3):
    tr = asr.sim_ros_asr(ros_nat, k_ros_asr=float(kr))
    asr_scan.append({"k_ros_asr": float(kr), "collapse_age": asr.collapse_ratio(tr)})
out["k_ros_asr_scan"] = asr_scan
asr_conv = {}
for dt in (0.25, 0.125, 0.0625):
    tr = asr.sim_ros_asr(ros_nat, k_ros_asr=0.03, dt=dt)
    asr_conv[str(dt)] = asr.collapse_ratio(tr)
out["dt_convergence_ASR"] = asr_conv

# 4. Dual-arm matching-point sensitivity (P loop; coupled arm vs linear-age control)
ros_map = pm.ros_profile()
coupled_collapse = pm.collapse_L(pm.lipofuscin_sim(ros_map, coupled=True))
match_rows = []
for match_age in (40, 50, 60, 70, 80, 90):
    ros_m = ros_map[int(match_age)]
    k_age_lin = 1.5 * ros_m / match_age
    lin_by_year = pm.lipofuscin_sim(ros_map, coupled=False, k_age_lin=k_age_lin)
    lin_collapse = pm.collapse_L(lin_by_year)
    match_rows.append({
        "match_age": match_age,
        "ros_at_match": round(float(ros_m), 4),
        "k_age_lin": round(float(k_age_lin), 5),
        "linear_collapse": lin_collapse,
        "coupled_collapse": coupled_collapse,
        "difference_years": (None if lin_collapse is None or coupled_collapse is None
                             else round(float(lin_collapse - coupled_collapse), 2)),
    })
out["matching_point_sensitivity"] = match_rows

# 5. Euler time-step convergence for all five loops (nominal natural arm)
# Production steps: P-coupled 0.05; M/E/T 0.05; ASR 0.25.
conv_rows = []

def _add_conv(loop, prod_dt, refined_dt, prod_age, refined_age, unit="y"):
    conv_rows.append({
        "loop": loop,
        "production_dt_y": prod_dt,
        "refined_dt_y": refined_dt,
        "collapse_age_production_y": prod_age,
        "collapse_age_refined_y": refined_age,
        "difference_y": (None if prod_age is None or refined_age is None
                         else round(float(refined_age - prod_age), 3)),
    })

# P (ROS-coupled natural arm)
p_prod = pm.collapse_L(pm.lipofuscin_sim(ros_map, coupled=True, dt=0.05))
p_ref = pm.collapse_L(pm.lipofuscin_sim(ros_map, coupled=True, dt=0.0125))
_add_conv("P (ROS-coupled natural arm)", 0.05, 0.0125, p_prod, p_ref)

# M loop
m_prod = mtqc.collapse_age(mtqc.simulate(dt=0.05)["M"])
m_ref = mtqc.collapse_age(mtqc.simulate(dt=0.005)["M"])
_add_conv("M", 0.05, 0.005, m_prod, m_ref)

# E loop
tr_e_prod = epi.simulate(ros_nat, dt=0.05)
tr_e_ref = epi.simulate(ros_nat, dt=0.005)
eval_prod = epi.collapse(tr_e_prod["E"], tr_e_prod["idx"])
e_ref = epi.collapse(tr_e_ref["E"], tr_e_ref["idx"])
_add_conv("E", 0.05, 0.005, eval_prod, e_ref)

# ASR loop
asr_prod = asr.collapse_ratio(asr.sim_ros_asr(ros_nat, k_ros_asr=0.03, dt=0.25))
asr_ref = asr.collapse_ratio(asr.sim_ros_asr(ros_nat, k_ros_asr=0.03, dt=0.0625))
_add_conv("ASR", 0.25, 0.0625, asr_prod, asr_ref)

# T loop
tr_t_prod = tel.simulate(ros_nat, dt=0.05)
tr_t_ref = tel.simulate(ros_nat, dt=0.005)
t_prod = tel.crisis_age(tr_t_prod["T"])
t_ref = tel.crisis_age(tr_t_ref["T"])
_add_conv("T", 0.05, 0.005, t_prod, t_ref)

out["dt_convergence_all_loops"] = conv_rows
# Also record the standalone uncoupled P-loop calibration used for the 73.75 y value.
import proteostasis_link as pl
unc_prod = next((i * 0.25 for i, v in enumerate(pl.neural_model(dt=0.25)[0]) if v >= 1.0), None)
unc_ref = next((i * 0.0125 for i, v in enumerate(pl.neural_model(dt=0.0125)[0]) if v >= 1.0), None)
out["dt_convergence_P_uncoupled_neural"] = {
    "production_dt_y": 0.25, "refined_dt_y": 0.0125,
    "collapse_age_production_y": None if unc_prod is None else round(float(unc_prod), 3),
    "collapse_age_refined_y": None if unc_ref is None else round(float(unc_ref), 3),
}

OUT = ROOT / "data"
csv_path = OUT / "Supplementary_Table_S3_convergence.csv"
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("loop,production_dt_y,refined_dt_y,collapse_age_production_y,collapse_age_refined_y,difference_y\n")
    for r in conv_rows:
        f.write(",".join(str(r[k]) for k in (
            "loop", "production_dt_y", "refined_dt_y",
            "collapse_age_production_y", "collapse_age_refined_y", "difference_y")) + "\n")

outpath = OUT / "threshold_and_matching_checks.json"
outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
print("written", outpath)
