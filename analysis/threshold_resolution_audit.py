#!/usr/bin/env python3
"""Threshold-crossing resolution audit for the five-loop microline model.

The main analysis reports threshold ages on each loop's native output grid
(1 y for P and E; 0.25 y for M, ASR and T).  This script integrates the same
equations at a common 0.05-y step and locates threshold crossings by linear
interpolation inside the bracketing interval.  It reports (i) nominal-arm
crossings, (ii) P-E and ASR-M ordering, and (iii) joint-sensitivity order
preservation across the same four standardized Latin-hypercube designs.
"""
import json
import sys
import warnings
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
import joint_sensitivity as js


def crossing_below(ts, vals, threshold):
    for i in range(1, len(ts)):
        if vals[i] < threshold <= vals[i - 1]:
            f = (vals[i - 1] - threshold) / (vals[i - 1] - vals[i])
            return ts[i - 1] + f * (ts[i] - ts[i - 1])
    return None


def crossing_above(ts, vals, threshold):
    for i in range(1, len(ts)):
        if vals[i] >= threshold > vals[i - 1]:
            f = (threshold - vals[i - 1]) / (vals[i] - vals[i - 1])
            return ts[i - 1] + f * (ts[i] - ts[i - 1])
    return None


def sim_m_highres(p, dt=0.05, years=100.0):
    mi, N, M = 0.05, 1.0, 0.90
    ts, Ms = [0.0], [M]
    for i in range(int(years / dt)):
        ros = p["k_ros_base"] + p["k_ros"] * (1.0 - M)
        dmi = p["k_mi"] * ros - p["d_mi"] * mi
        dN = p["k_nad"] * (1.0 - mi) - p["d_n"] * N
        dM = p["k_rep"] * N * (1.0 - M) - p["k_dmg"] * ros * M
        mi = max(0.0, mi + dmi * dt)
        N = max(0.05, min(N + dN * dt, 1.2))
        M = max(0.0, min(M + dM * dt, 1.0))
        ts.append((i + 1) * dt)
        Ms.append(M)
    return np.array(ts), np.array(Ms)


def sim_p_highres(ros_by_year, p, dt=0.05, years=100.0):
    D, L = 0.05, 0.05
    ts, Ls = [0.0], [L]
    for i in range(int(years / dt)):
        t = i * dt
        yr = int(t)
        ros = ros_by_year.get(yr, ros_by_year.get(int(years) - 1, 0.2))
        k_dmg = p["k_form0"] + p["k_couple"] * ros
        b_eff = max(0.05, 1.0 - L / p["L_cap"])
        dD = k_dmg - b_eff * D
        dL = p["phi"] * b_eff * D + p["phi_ox"] * D + 0.001 - p["k_deg"] * L
        D = max(0.0, min(D + dD * dt, 5.0))
        L = max(0.0, min(L + dL * dt, 3.0))
        ts.append((i + 1) * dt)
        Ls.append(L)
    return np.array(ts), np.array(Ls)


def sim_e_highres(ros_by_year, p, dt=0.05, years=100.0):
    mi29, E = 0.08, 0.95
    ts, Es = [0.0], [E]
    for i in range(int(years / dt)):
        t = i * dt
        yr = int(t)
        ros = ros_by_year.get(yr, ros_by_year.get(max(ros_by_year), 0.3))
        dmi = p["k_ros_mi"] * ros + p["mi_base"] * (1.0 + t / 100.0) - 0.30 * mi29
        mi29 = max(0.0, mi29 + dmi * dt)
        d_eff = 1.0 / (1.0 + mi29 / p["K_mi"])
        drift = p["k_drift"] * ros * mi29
        dE = p["k_maint"] * d_eff * (1.0 - E) - drift * E
        E = max(0.0, min(E + dE * dt, 1.0))
        ts.append((i + 1) * dt)
        Es.append(E)
    return np.array(ts), np.array(Es)


def sim_asr_highres(ros_by_year, p, k_ros_asr, d_in_base, dt=0.05, years=75.0):
    A, S = 0.90, 0.18
    ts, ratios = [25.0], [A / S]
    t_age = 25.0
    for i in range(int(years / dt)):
        yr = int(round(t_age))
        ros = ros_by_year.get(yr, ros_by_year.get(max(ros_by_year), 0.35))
        d_in = d_in_base + k_ros_asr * ros
        dA = p["k0"] * (1.0 - A) - p["d_age"] * A - p["k_decline"] * S * A
        dS = p["k_sen"] * S * (1.0 + p["kappa"] * S) + d_in - p["k_clear"] * A * S
        A = max(A + dA * dt, p["A_floor"])
        S = max(S + dS * dt, 0.01)
        t_age += dt
        ts.append(t_age)
        ratios.append(A / max(S, 1e-6))
    return np.array(ts), np.array(ratios)


def sim_t_highres(ros_by_year, p, dt=0.05, years=100.0):
    T = 1.0
    ts, Ts = [0.0], [T]
    for i in range(int(years / dt)):
        t = i * dt
        yr = int(t)
        ros = ros_by_year.get(yr, ros_by_year.get(max(ros_by_year), 0.35))
        dT = -p["k_tel"] * (1.0 + p["alpha"] * ros) * T + p["k_rec"] * (1.0 - T) * p["kappa"]
        T = max(0.0, min(T + dT * dt, 1.0))
        ts.append((i + 1) * dt)
        Ts.append(T)
    return np.array(ts), np.array(Ts)


def native_maps(tr_m):
    ros_map = {int(t): float(v) for t, v in zip(mtqc.YEARS, tr_m["ROS"])}
    ros_map_int = {int(t): float(v) for t, v in zip(mtqc.YEARS, tr_m["ROS"])
                   if t == int(t)}
    return ros_map, ros_map_int


def crossing_from_nominal():
    # M loop nominal
    mparams = {k: js.NOMINAL["M_" + k] for k in
               ("k_ros_base", "k_ros", "k_mi", "d_mi", "k_nad", "d_n", "k_rep", "k_dmg")}
    ts_m, Ms = sim_m_highres(mparams)
    m_age = crossing_below(ts_m, Ms, 0.50)
    tr_m = mtqc.simulate(k=mparams)
    ros_map, ros_map_int = native_maps(tr_m)

    ts_p, Ls = sim_p_highres(ros_map_int, dict(
        k_form0=js.NOMINAL["P_k_form0"], k_couple=js.NOMINAL["P_k_couple"],
        L_cap=js.NOMINAL["P_L_cap"], phi=js.NOMINAL["P_phi"],
        phi_ox=js.NOMINAL["P_phi_ox"], k_deg=js.NOMINAL["P_k_deg"]))
    p_age = crossing_above(ts_p, Ls, 1.0)

    ts_e, Es = sim_e_highres(ros_map, dict(
        k_ros_mi=js.NOMINAL["E_k_ros_mi"], mi_base=js.NOMINAL["E_mi_base"],
        K_mi=js.NOMINAL["E_K_mi"], k_maint=js.NOMINAL["E_k_maint"],
        k_drift=js.NOMINAL["E_k_drift"]))
    e_age = crossing_below(ts_e, Es, 0.55)

    ts_asr, ratios = sim_asr_highres(ros_map, dict(
        k_sen=js.NOMINAL["ASR_k_sen"], kappa=js.NOMINAL["ASR_kappa"],
        k_clear=js.NOMINAL["ASR_k_clear"], d_age=js.NOMINAL["ASR_d_age"],
        k_decline=js.NOMINAL["ASR_k_decline"], k0=js.NOMINAL["ASR_k0"],
        A_floor=js.NOMINAL["ASR_A_floor"]),
        js.NOMINAL["ASR_k_ros_asr"], js.NOMINAL["ASR_d_in_base"])
    asr_age = crossing_below(ts_asr, ratios, 1.0)

    ts_t, Ts = sim_t_highres(ros_map, dict(
        k_tel=js.NOMINAL["T_k_tel"], alpha=js.NOMINAL["T_alpha"],
        k_rec=js.NOMINAL["T_k_rec"], kappa=js.NOMINAL["T_kappa"]))
    t_age = crossing_below(ts_t, Ts, 0.30)
    return {
        "P": None if p_age is None else round(float(p_age), 3),
        "E": None if e_age is None else round(float(e_age), 3),
        "M": None if m_age is None else round(float(m_age), 3),
        "ASR": None if asr_age is None else round(float(asr_age), 3),
        "T": None if t_age is None else round(float(t_age), 3),
    }


def simulate_from_params_hires(p):
    """Same parameters/ROS maps as joint_sensitivity.simulate_from_params,
    but threshold events are interpolated on the common 0.05-y step."""
    mparams = {
        "k_ros_base": p["M_k_ros_base"], "k_ros": p["M_k_ros"],
        "k_mi": p["M_k_mi"], "d_mi": p["M_d_mi"],
        "k_nad": p["M_k_nad"], "d_n": p["M_d_n"],
        "k_rep": p["M_k_rep"], "k_dmg": p["M_k_dmg"],
    }
    tr_m = mtqc.simulate(k=mparams)
    ros_map, ros_map_int = native_maps(tr_m)
    ts_m, Ms = sim_m_highres(mparams)
    m_age = crossing_below(ts_m, Ms, 0.50)

    ts_p, Ls = sim_p_highres(ros_map_int, dict(
        k_form0=p["P_k_form0"], k_couple=p["P_k_couple"],
        L_cap=p["P_L_cap"], phi=p["P_phi"], phi_ox=p["P_phi_ox"],
        k_deg=p["P_k_deg"]))
    p_age = crossing_above(ts_p, Ls, 1.0)

    ts_e, Es = sim_e_highres(ros_map, dict(
        k_ros_mi=p["E_k_ros_mi"], mi_base=p["E_mi_base"], K_mi=p["E_K_mi"],
        k_maint=p["E_k_maint"], k_drift=p["E_k_drift"]))
    e_age = crossing_below(ts_e, Es, 0.55)

    old_asr = dict(asr.DEFAULTS)
    try:
        asr.DEFAULTS.update({
            "k_sen": p["ASR_k_sen"], "kappa": p["ASR_kappa"],
            "k_clear": p["ASR_k_clear"], "d_age": p["ASR_d_age"],
            "k_decline": p["ASR_k_decline"], "k0": p["ASR_k0"],
            "A_floor": p["ASR_A_floor"],
        })
        ts_asr, ratios = sim_asr_highres(
            ros_map, dict(asr.DEFAULTS), p["ASR_k_ros_asr"], p["ASR_d_in_base"])
    finally:
        asr.DEFAULTS.clear(); asr.DEFAULTS.update(old_asr)
    asr_age = crossing_below(ts_asr, ratios, 1.0)

    ts_t, Ts = sim_t_highres(ros_map, dict(
        k_tel=p["T_k_tel"], alpha=p["T_alpha"], k_rec=p["T_k_rec"],
        kappa=p["T_kappa"]))
    t_age = crossing_below(ts_t, Ts, 0.30)
    out = {
        "P": p_age, "E": e_age, "ASR": asr_age, "M": m_age, "T": t_age,
    }
    return {k: (None if v is None else float(v)) for k, v in out.items()}


def joint_comparison():
    seed = 20261217
    deltas = [0.002, 0.01, 0.05, 0.25]
    rows = []
    old = js.simulate_from_params
    try:
        js.simulate_from_params = simulate_from_params_hires
        for delta in deltas:
            rng = np.random.default_rng(seed)
            names, samples = js.lhs_design(1000, rng, delta)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = js.analyze(samples, names, delta, seed)
            rows.append({
                "delta": delta,
                "highres_order_preserved_n": res["order_preserved_n"],
                "highres_order_preserved_fraction": res["order_preserved_fraction"],
                "highres_all_five_defined_n": res["all_five_defined_n"],
                "highres_all_five_defined_fraction": res["all_five_defined_fraction"],
                "highres_conditional_order_fraction": res["conditional_order_fraction"],
            })
    finally:
        js.simulate_from_params = old
    return rows


def main():
    nominal_highres = crossing_from_nominal()
    native = {"P": 56.0, "E": 61.0, "ASR": 74.25, "M": 79.0, "T": 91.75}
    joint = joint_comparison()
    native_joint = json.loads((OUT / "joint_sensitivity_result.json").read_text())
    for row in joint:
        key = f"delta_{row['delta']:.3f}"
        native_res = native_joint[key]
        row.update({
            "native_order_preserved_n": native_res["order_preserved_n"],
            "native_order_preserved_fraction": native_res["order_preserved_fraction"],
            "native_all_five_defined_n": native_res["all_five_defined_n"],
            "native_all_five_defined_fraction": native_res["all_five_defined_fraction"],
            "native_conditional_order_fraction": native_res["conditional_order_fraction"],
        })
    out = {
        "native_reported_grid_crossings_y": native,
        "highres_interpolated_crossings_y": nominal_highres,
        "order_P_before_E_native": native["P"] < native["E"],
        "order_P_before_E_highres": nominal_highres["P"] < nominal_highres["E"],
        "order_ASR_before_M_native": native["ASR"] < native["M"],
        "order_ASR_before_M_highres": nominal_highres["ASR"] < nominal_highres["M"],
        "highres_order": sorted(["P", "E", "ASR", "M", "T"],
                                 key=lambda k: nominal_highres[k]),
        "joint_sensitivity": joint,
    }
    (OUT / "threshold_resolution_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # CSV table S8
    rows = []
    for loop in ["P", "E", "M", "ASR", "T"]:
        rows.append({
            "loop": loop,
            "native_reported_age_y": native[loop],
            "highres_interpolated_age_y": nominal_highres[loop],
            "highres_minus_native_y": round(nominal_highres[loop] - native[loop], 3),
            "native_output_grid_y": 1.0 if loop in ("P", "E") else 0.25,
            "highres_event_step_y": 0.05,
        })
    import csv
    with open(OUT / "Supplementary_Table_S8_threshold_resolution.csv", "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
