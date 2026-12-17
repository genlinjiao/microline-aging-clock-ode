#!/usr/bin/env python3
"""Dense perturbation scan (0.2%-1%) and upstream-ROS-only control."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data"
SC = ROOT / "code"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SC))

import mtqc_clock as mtqc
import epi_clock as epi
import asr_ros_link as asr
import telomere_clock as tel
import proteostasis_mtqc_coupled as pm
import joint_sensitivity as js


def dense_scan():
    seed = 20261217
    deltas = [0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010]
    rows = []
    for delta in deltas:
        rng = np.random.default_rng(seed)
        names, samples = js.lhs_design(1000, rng, delta)
        res = js.analyze(samples, names, delta, seed)
        rows.append({
            "delta": delta,
            "n_samples": res["n_samples"],
            "order_preserved_n": res["order_preserved_n"],
            "order_preserved_fraction": res["order_preserved_fraction"],
            "order_preserved_ci95_low": res["order_preserved_ci95"][0],
            "order_preserved_ci95_high": res["order_preserved_ci95"][1],
            "all_five_defined_n": res["all_five_defined_n"],
            "all_five_defined_fraction": res["all_five_defined_fraction"],
            "conditional_order_fraction": res["conditional_order_fraction"],
        })
        print(f"delta {delta:.3f}: order {res['order_preserved_n']}/1000 "
              f"({res['order_preserved_fraction']*100:.1f}%), "
              f"all5 {res['all_five_defined_n']}, "
              f"conditional {res['conditional_order_fraction']:.4f}")
    return rows


def upstream_ros_only():
    # Natural and upstream-only ROS maps
    r_nat = mtqc.simulate()
    r_iv_me = mtqc.simulate(nmn=True, exercise=True)   # P/ASR/T upstream
    r_iv_nmn = mtqc.simulate(nmn=True)                 # E upstream (NMN-only)
    ros_nat_q = {int(t): float(v) for t, v in zip(mtqc.YEARS, r_nat["ROS"])}
    ros_ivme_q = {int(t): float(v) for t, v in zip(mtqc.YEARS, r_iv_me["ROS"])}
    ros_ivnmn_q = {int(t): float(v) for t, v in zip(mtqc.YEARS, r_iv_nmn["ROS"])}
    ros_nat_int = pm.ros_profile()
    ros_ivme_int = pm.ros_profile(nmn=True, exercise=True)

    rows = []

    # M loop: natural vs intervention (NMN + exercise; no separate local terms)
    m_nat = mtqc.simulate()
    m_iv = mtqc.simulate(nmn=True, exercise=True)
    i80 = np.searchsorted(mtqc.YEARS, 80)
    rows.append({
        "loop": "M",
        "natural_metric": "M_80 / collapse_y",
        "natural_value": f"{m_nat['M'][i80]:.4f} / {mtqc.collapse_age(m_nat['M'])}",
        "upstream_ros_only_value": f"{m_iv['M'][i80]:.4f} / {mtqc.collapse_age(m_iv['M'])}",
        "full_loop_specific_value": f"{m_iv['M'][i80]:.4f} / {mtqc.collapse_age(m_iv['M'])}",
        "upstream_flag": "NMN+exercise",
    })

    # P loop
    p_nat = pm.lipofuscin_sim(ros_nat_int, coupled=True)
    p_up = pm.lipofuscin_sim(ros_ivme_int, coupled=True, rapa=False)
    p_full = pm.lipofuscin_sim(ros_ivme_int, coupled=True, rapa=True)
    rows.append({
        "loop": "P",
        "natural_metric": "L_80 / collapse_y",
        "natural_value": f"{p_nat.get(80):.3f} / {pm.collapse_L(p_nat)}",
        "upstream_ros_only_value": f"{p_up.get(80):.3f} / {pm.collapse_L(p_up)}",
        "full_loop_specific_value": f"{p_full.get(80):.3f} / {pm.collapse_L(p_full)}",
        "upstream_flag": "NMN+exercise ROS; no rapamycin multipliers",
    })

    # E loop
    e_nat = epi.simulate(ros_nat_q)
    e_up = epi.simulate(ros_ivnmn_q, nmn=False, antagomir=False)
    e_full = epi.simulate(ros_ivnmn_q, nmn=True, antagomir=True)

    def e_val(tr):
        i = tr["idx"].get(80)
        return f"{tr['E'][i]:.4f} / {epi.collapse(tr['E'], tr['idx'])}"
    rows.append({
        "loop": "E",
        "natural_metric": "E_80 / collapse_y",
        "natural_value": e_val(e_nat),
        "upstream_ros_only_value": e_val(e_up),
        "full_loop_specific_value": e_val(e_full),
        "upstream_flag": "NMN-only M-loop ROS; no local k_ros_mi or antagomir",
    })

    # ASR loop
    a_nat = asr.sim_ros_asr(ros_nat_q, k_ros_asr=0.03)
    a_up = asr.sim_ros_asr(ros_ivme_q, k_ros_asr=0.03)

    def a_val(tr):
        return f"{asr.at_age(tr, 80)} / {asr.collapse_ratio(tr)}"
    rows.append({
        "loop": "ASR",
        "natural_metric": "ASR_80 / collapse_y",
        "natural_value": a_val(a_nat),
        "upstream_ros_only_value": a_val(a_up),
        "full_loop_specific_value": a_val(a_up),
        "upstream_flag": "NMN+exercise ROS only; no local terms",
    })

    # T loop
    t_nat = tel.simulate(ros_nat_q)
    t_up = tel.simulate(ros_ivme_q, telomerase_boost=False)
    t_full = tel.simulate(ros_ivme_q, telomerase_boost=True)

    def t_val(tr):
        i = np.searchsorted(tel.YEARS_T, 90)
        return f"{tr['T'][i]:.4f} / {tel.crisis_age(tr['T'])}"
    rows.append({
        "loop": "T",
        "natural_metric": "T_90 / crisis_y",
        "natural_value": t_val(t_nat),
        "upstream_ros_only_value": t_val(t_up),
        "full_loop_specific_value": t_val(t_full),
        "upstream_flag": "NMN+exercise ROS; no telomerase boost",
    })
    return rows


def main():
    dense = dense_scan()
    upstream = upstream_ros_only()
    out = {"dense_scan": dense, "upstream_ros_only": upstream}
    (OUT / "dense_and_upstream_controls.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "Supplementary_Table_S9_dense_perturbation_scan.csv", "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dense[0].keys()))
        w.writeheader(); w.writerows(dense)
    with open(OUT / "Supplementary_Table_S10_upstream_ros_only_control.csv", "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(upstream[0].keys()))
        w.writeheader(); w.writerows(upstream)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
