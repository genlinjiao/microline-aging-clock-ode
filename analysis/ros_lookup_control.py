#!/usr/bin/env python3
"""ROS lookup audit and unified-resampling control for the five-loop model.

Audits the per-loop ROS lookup conventions documented in the manuscript and
re-runs (i) the nominal natural-arm threshold crossings and (ii) the joint
multi-parameter sensitivity analysis under one common integer-age ROS lookup:
ROS(A) at exact integer ages A = 0..99, piecewise constant within each year,
indexed by int(t) for P, E, ASR and T (ASR floor indexing changed from its
native int(round(t_age)) convention).
"""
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

import joint_sensitivity as js
import mtqc_clock as mtqc
import epi_clock as epi
import asr_ros_link as asr
import telomere_clock as tel
import proteostasis_mtqc_coupled as pm

ORDER = ["P", "E", "ASR", "M", "T"]
DELTAS = [0.002, 0.01, 0.05, 0.25]
SEED = 20261217
N = 1000


def maps_for(tr_m):
    raw = np.asarray(tr_m["ROS"], dtype=float)
    ros_exact = {int(t): float(v) for t, v in zip(mtqc.YEARS, raw) if t == int(t)}
    ros_last = {int(t): float(v) for t, v in zip(mtqc.YEARS, raw)}
    return raw, ros_exact, ros_last


def sim_asr_unified(ros_by_year, k_ros_asr=0.03, d_in_base=0.010,
                    years=80.0, dt=0.25):
    """ASR integrator with unified int(t_age) indexing of the annual ROS map."""
    p = dict(asr.DEFAULTS)
    A, S = 0.90, 0.18
    out = [(25.0, A, S, A / max(S, 1e-6))]
    t_age = 25.0
    for _ in range(int(years / dt)):
        yr = int(t_age)
        ros = ros_by_year.get(yr, ros_by_year.get(max(ros_by_year), 0.35))
        d_in = d_in_base + k_ros_asr * ros
        dA = p["k0"] * (1.0 - A) - p["d_age"] * A - p["k_decline"] * S * A
        dS = p["k_sen"] * S * (1.0 + p["kappa"] * S) + d_in - p["k_clear"] * A * S
        A = max(A + dA * dt, p["A_floor"])
        S = max(S + dS * dt, 0.01)
        t_age += dt
        out.append((round(t_age, 2), A, S, A / max(S, 1e-6)))
    return out


def first_asr_crossing(traj, thresh=1.0):
    for age, A, S, r in traj:
        if r < thresh:
            return round(float(age), 2)
    return None


def first_t_crossing(T_traj, thresh=0.30):
    for t, v in zip(tel.YEARS_T, T_traj):
        if v < thresh:
            return round(float(t), 2)
    return None


def simulate_unified_from_params(p):
    """Evaluate one parameter set with one common integer-age ROS lookup."""
    mparams = {
        "k_ros_base": p["M_k_ros_base"], "k_ros": p["M_k_ros"],
        "k_mi": p["M_k_mi"], "d_mi": p["M_d_mi"],
        "k_nad": p["M_k_nad"], "d_n": p["M_d_n"],
        "k_rep": p["M_k_rep"], "k_dmg": p["M_k_dmg"],
    }
    tr_m = mtqc.simulate(k=mparams)
    _, ros_exact, _ = maps_for(tr_m)
    m_age = mtqc.collapse_age(tr_m["M"])

    old_epi = dict(epi.K)
    try:
        epi.K.update({
            "k_ros_mi": p["E_k_ros_mi"], "mi_base": p["E_mi_base"],
            "K_mi": p["E_K_mi"], "k_maint": p["E_k_maint"],
            "k_drift": p["E_k_drift"],
        })
        e_tr = epi.simulate(ros_exact)
        e_age = epi.collapse(e_tr["E"], e_tr["idx"])
    finally:
        epi.K.clear(); epi.K.update(old_epi)

    old_asr = dict(asr.DEFAULTS)
    try:
        asr.DEFAULTS.update({
            "k_sen": p["ASR_k_sen"], "kappa": p["ASR_kappa"],
            "k_clear": p["ASR_k_clear"], "d_age": p["ASR_d_age"],
            "k_decline": p["ASR_k_decline"], "k0": p["ASR_k0"],
            "A_floor": p["ASR_A_floor"],
        })
        asr_tr = sim_asr_unified(ros_exact, k_ros_asr=p["ASR_k_ros_asr"],
                                 d_in_base=p["ASR_d_in_base"])
        asr_age = asr.collapse_ratio(asr_tr)
    finally:
        asr.DEFAULTS.clear(); asr.DEFAULTS.update(old_asr)

    old_tel = dict(tel.K)
    try:
        tel.K.update({
            "k_tel": p["T_k_tel"], "alpha": p["T_alpha"],
            "k_rec": p["T_k_rec"], "kappa": p["T_kappa"],
        })
        t_tr = tel.simulate(ros_exact)
        t_age = tel.crisis_age(t_tr["T"])
    finally:
        tel.K.clear(); tel.K.update(old_tel)

    l_by_year = pm.lipofuscin_sim(
        ros_exact, coupled=True,
        k_form0=p["P_k_form0"], k_couple=p["P_k_couple"],
        L_cap=p["P_L_cap"], phi=p["P_phi"], phi_ox=p["P_phi_ox"],
        k_deg=p["P_k_deg"],
    )
    p_age = pm.collapse_L(l_by_year)

    return {
        "P": None if p_age is None else float(p_age),
        "E": None if e_age is None else float(e_age),
        "ASR": None if asr_age is None else float(asr_age),
        "M": None if m_age is None else float(m_age),
        "T": None if t_age is None else float(t_age),
    }


def audit_table():
    tr_m = mtqc.simulate()
    raw, ros_exact, ros_last = maps_for(tr_m)
    years = np.asarray(mtqc.YEARS, dtype=float)

    def received_native(loop, t):
        if loop == "P":
            return ros_exact.get(int(t), ros_exact[max(ros_exact)])
        if loop in ("E", "T"):
            return ros_last.get(int(t), ros_last[max(ros_last)])
        if loop == "ASR":
            return ros_last.get(int(round(t)), ros_last[max(ros_last)])
        raise KeyError(loop)

    def received_unified(loop, t):
        # all loops use exact integer-age samples and int(t) indexing
        return ros_exact.get(int(t), ros_exact[max(ros_exact)])

    def raw_at(t):
        idx = int(round(t / 0.25))
        idx = min(max(idx, 0), len(raw) - 1)
        return float(raw[idx])

    rows = []
    rules = {
        "P": ("exact integer-age samples ROS(A), A=0..99",
              "int(t); piecewise constant within each year"),
        "E": ("integer-keyed dict from 0.25-y grid; last point in year ROS(A+0.75)",
              "int(t); piecewise constant within each year"),
        "ASR": ("integer-keyed dict from 0.25-y grid; last point in year ROS(A+0.75)",
                "int(round(t_age)); piecewise constant within each year"),
        "T": ("integer-keyed dict from 0.25-y grid; last point in year ROS(A+0.75)",
              "int(t); piecewise constant within each year"),
    }
    # native collapse ages at grid level
    native_ages = {
        "P": float(pm.collapse_L(pm.lipofuscin_sim(pm.ros_profile(), coupled=True))),
        "E": float(epi.collapse(epi.simulate(ros_last)["E"],
                                epi.simulate(ros_last)["idx"])),
        "ASR": first_asr_crossing(asr.sim_ros_asr(ros_last, k_ros_asr=0.03)),
        "T": first_t_crossing(tel.simulate(ros_last)["T"]),
    }
    unified_ages = {
        "P": float(pm.collapse_L(pm.lipofuscin_sim(ros_exact, coupled=True))),
        "E": float(epi.collapse(epi.simulate(ros_exact)["E"],
                                epi.simulate(ros_exact)["idx"])),
        "ASR": first_asr_crossing(sim_asr_unified(ros_exact, k_ros_asr=0.03)),
        "T": first_t_crossing(tel.simulate(ros_exact)["T"]),
    }
    sample_ages = [30.0, 50.0, 80.0]
    for loop in ["P", "E", "ASR", "T"]:
        # max abs deviation from raw 0.25-y ROS trajectory on the loop's age domain
        if loop == "ASR":
            grid = np.arange(25.0, 100.0, 0.25)
        else:
            grid = np.arange(0.0, 100.0, 0.25)
        diffs_native = np.array([abs(received_native(loop, float(t)) - raw_at(float(t)))
                                 for t in grid])
        diffs_unified = np.array([abs(received_unified(loop, float(t)) - raw_at(float(t)))
                                  for t in grid])
        row = {
            "receiver_loop": loop,
            "native_sampling_rule": rules[loop][0],
            "native_index_rule": rules[loop][1],
            "unified_sampling_rule": "exact integer-age samples ROS(A); int(t) for all loops",
            "max_abs_ROS_difference_native_vs_raw": round(float(diffs_native.max()), 6),
            "max_abs_ROS_difference_unified_vs_raw": round(float(diffs_unified.max()), 6),
            "collapse_age_native_y": native_ages[loop],
            "collapse_age_unified_y": unified_ages[loop],
            "collapse_age_change_y": round(unified_ages[loop] - native_ages[loop], 2),
        }
        for age in sample_ages:
            row[f"raw_ROS_age_{int(age)}"] = round(raw_at(age), 6)
            row[f"received_ROS_native_age_{int(age)}"] = round(received_native(loop, age), 6)
            row[f"received_ROS_unified_age_{int(age)}"] = round(received_unified(loop, age), 6)
        rows.append(row)
    # record M loop source unchanged
    rows.append({
        "receiver_loop": "M (ROS source)",
        "native_sampling_rule": "generates ROS(t)=k_ros_base+k_ros(1-M)",
        "native_index_rule": "not a receiver of external ROS",
        "unified_sampling_rule": "not a receiver; unchanged",
        "max_abs_ROS_difference_native_vs_raw": 0.0,
        "max_abs_ROS_difference_unified_vs_raw": 0.0,
        "collapse_age_native_y": float(mtqc.collapse_age(tr_m["M"])),
        "collapse_age_unified_y": float(mtqc.collapse_age(tr_m["M"])),
        "collapse_age_change_y": 0.0,
        **{f"raw_ROS_age_{int(age)}": round(raw_at(age), 6) for age in sample_ages},
        **{f"received_ROS_native_age_{int(age)}": "" for age in sample_ages},
        **{f"received_ROS_unified_age_{int(age)}": "" for age in sample_ages},
    })
    return rows, native_ages, unified_ages


def joint_control():
    native_path = OUT / "joint_sensitivity_result.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else {}
    old_fn = js.simulate_from_params
    js.simulate_from_params = simulate_unified_from_params
    try:
        unified = {"nominal": simulate_unified_from_params(js.NOMINAL),
                   "nominal_parameters": js.NOMINAL}
        comparison = []
        for delta in DELTAS:
            rng = np.random.default_rng(SEED)
            names, samples = js.lhs_design(N, rng, delta)
            res = js.analyze(samples, names, delta, SEED)
            key = f"delta_{delta:.3f}"
            unified[key] = res
            native_res = native.get(key, {})
            comp = {
                "delta": delta,
                "native_order_preserved_fraction": native_res.get("order_preserved_fraction"),
                "unified_order_preserved_fraction": res["order_preserved_fraction"],
                "native_order_preserved_n": native_res.get("order_preserved_n"),
                "unified_order_preserved_n": res["order_preserved_n"],
                "native_all_five_defined_fraction": native_res.get("all_five_defined_fraction"),
                "unified_all_five_defined_fraction": res["all_five_defined_fraction"],
                "native_all_five_defined_n": native_res.get("all_five_defined_n"),
                "unified_all_five_defined_n": res["all_five_defined_n"],
                "native_conditional_order_fraction": native_res.get("conditional_order_fraction"),
                "unified_conditional_order_fraction": res.get("conditional_order_fraction"),
            }
            comparison.append(comp)
            print(f"delta {delta}: order preserved native {comp['native_order_preserved_fraction']} "
                  f"-> unified {comp['unified_order_preserved_fraction']}")
        return unified, comparison
    finally:
        js.simulate_from_params = old_fn


def main():
    rows, native_ages, unified_ages = audit_table()
    fieldnames = list(rows[0].keys())
    out_csv = OUT / "Supplementary_Table_S7_ros_lookup_audit.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)
    unified, comparison = joint_control()
    result = {
        "nominal_ros_native_ages": {k: (None if v is None else round(float(v), 2))
                                     for k, v in native_ages.items()},
        "nominal_ros_unified_ages": {k: (None if v is None else round(float(v), 2))
                                      for k, v in unified_ages.items()},
        "audit_rows": rows,
        "joint_sensitivity_comparison": comparison,
        "joint_sensitivity_unified": unified,
    }
    out_json = OUT / "ros_lookup_control_result.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("nominal native", native_ages)
    print("nominal unified", unified_ages)
    print(json.dumps(comparison, indent=2))
    print("written", out_csv, out_json)


if __name__ == "__main__":
    main()
