#!/usr/bin/env python3
"""Joint multi-parameter sensitivity analysis for the five-loop microline model.

Writes deterministic Latin-hypercube samples of all 32 active nominal parameters
of the five-loop model (separate loop models coupled through the M-loop ROS
trajectory), evaluates natural-arm collapse ages and cascade order, and writes
rank-correlation and regression diagnostics.  Parameters are nominal values with
pre-specified multiplicative ranges; this is a robustness/sensitivity analysis,
not a Bayesian or confidence-interval calibration.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SC = ROOT / "code"
sys.path.insert(0, str(SC))

import mtqc_clock as mtqc
import epi_clock as epi
import asr_ros_link as asr
import telomere_clock as tel
import proteostasis_mtqc_coupled as pm

# Active parameters and their nominal values (derived from the model modules).
NOMINAL = {
    "P_k_form0": 0.05,
    "P_k_couple": 1.5,
    "P_L_cap": 0.35,
    "P_phi": 0.02,
    "P_phi_ox": 0.004,
    "P_k_deg": 0.005,
    "M_k_ros_base": 0.10,
    "M_k_ros": 1.0,
    "M_k_mi": 0.28,
    "M_d_mi": 0.25,
    "M_k_nad": 0.30,
    "M_d_n": 0.30,
    "M_k_rep": 0.77,
    "M_k_dmg": 0.50,
    "E_k_ros_mi": 0.55,
    "E_mi_base": 0.06,
    "E_K_mi": 0.55,
    "E_k_maint": 2.0,
    "E_k_drift": 0.85,
    "ASR_k_ros_asr": 0.03,
    "ASR_k_sen": 0.050,
    "ASR_kappa": 0.30,
    "ASR_k_clear": 0.167,
    "ASR_d_in_base": 0.010,
    "ASR_d_age": 0.015,
    "ASR_k_decline": 0.15,
    "ASR_k0": 0.100,
    "ASR_A_floor": 0.05,
    "T_k_tel": 0.011,
    "T_alpha": 0.9,
    "T_k_rec": 0.008,
    "T_kappa": 0.30,
}
ORDER = ["P", "E", "ASR", "M", "T"]


def simulate_from_params(p):
    """Evaluate one parameter set; returns five collapse ages (years or None)."""
    # --- M loop (ROS source) ---
    mparams = {
        "k_ros_base": p["M_k_ros_base"], "k_ros": p["M_k_ros"],
        "k_mi": p["M_k_mi"], "d_mi": p["M_d_mi"],
        "k_nad": p["M_k_nad"], "d_n": p["M_d_n"],
        "k_rep": p["M_k_rep"], "k_dmg": p["M_k_dmg"],
    }
    tr_m = mtqc.simulate(k=mparams)
    # Preserve each consumer loop's native ROS lookup convention:
    # P uses exact integer-age samples (ros_profile); E/ASR/T use the
    # int-keyed map used in their original main() functions.
    ros_map = {int(t): float(v) for t, v in zip(mtqc.YEARS, tr_m["ROS"])}
    ros_map_int = {int(t): float(v) for t, v in zip(mtqc.YEARS, tr_m["ROS"])
                   if t == int(t)}
    m_age = mtqc.collapse_age(tr_m["M"])

    # --- E loop (patch module K for this call, restore afterwards) ---
    old_epi = dict(epi.K)
    try:
        epi.K.update({
            "k_ros_mi": p["E_k_ros_mi"], "mi_base": p["E_mi_base"],
            "K_mi": p["E_K_mi"], "k_maint": p["E_k_maint"],
            "k_drift": p["E_k_drift"],
        })
        e_tr = epi.simulate(ros_map)
        e_age = epi.collapse(e_tr["E"], e_tr["idx"])
    finally:
        epi.K.clear(); epi.K.update(old_epi)

    # --- ASR loop ---
    old_asr = dict(asr.DEFAULTS)
    try:
        asr.DEFAULTS.update({
            "k_sen": p["ASR_k_sen"], "kappa": p["ASR_kappa"],
            "k_clear": p["ASR_k_clear"], "d_age": p["ASR_d_age"],
            "k_decline": p["ASR_k_decline"], "k0": p["ASR_k0"],
            "A_floor": p["ASR_A_floor"],
        })
        asr_tr = asr.sim_ros_asr(ros_map, k_ros_asr=p["ASR_k_ros_asr"],
                                 d_in_base=p["ASR_d_in_base"])
        asr_age = asr.collapse_ratio(asr_tr)
    finally:
        asr.DEFAULTS.clear(); asr.DEFAULTS.update(old_asr)

    # --- T loop ---
    old_tel = dict(tel.K)
    try:
        tel.K.update({
            "k_tel": p["T_k_tel"], "alpha": p["T_alpha"],
            "k_rec": p["T_k_rec"], "kappa": p["T_kappa"],
        })
        t_tr = tel.simulate(ros_map)
        t_age = tel.crisis_age(t_tr["T"])
    finally:
        tel.K.clear(); tel.K.update(old_tel)

    # --- P loop (neural, coupled to ROS) ---
    l_by_year = pm.lipofuscin_sim(
        ros_map_int, coupled=True,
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


def lhs_design(n, rng, delta):
    """Latin hypercube in [nominal*(1-delta), nominal*(1+delta)]."""
    names = list(NOMINAL)
    lo = np.array([NOMINAL[k] * (1.0 - delta) for k in names])
    hi = np.array([NOMINAL[k] * (1.0 + delta) for k in names])
    # stratified quantile design, one random point per stratum per parameter
    u = np.empty((n, len(names)))
    for j in range(len(names)):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    vals = lo + u * (hi - lo)
    return names, vals


def rankdata(x):
    """Average ranks, pure numpy."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def wilson_ci(k, n, z=1.959963984540054):
    """Wilson score 95% interval for a binomial proportion."""
    if n <= 0:
        return [None, None]
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(float(max(0.0, centre - half)), 4),
            round(float(min(1.0, centre + half)), 4)]


def corrcoef_rank(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze(samples, names, delta, rng_seed):
    ages = []
    invalid = 0
    for vals in samples:
        p = dict(zip(names, vals))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = simulate_from_params(p)
            ages.append(out)
        except Exception:
            invalid += 1
            ages.append({k: None for k in ORDER})
    arr = {k: np.array([np.nan if a[k] is None else a[k] for a in ages], dtype=float) for k in ORDER}
    valid_all = np.array([all(a[k] is not None for k in ORDER) for a in ages])
    order_ok = np.array([
        valid_all[i] and all(arr[ORDER[j]][i] < arr[ORDER[j + 1]][i] for j in range(len(ORDER) - 1))
        for i in range(len(ages))
    ])
    summary = {}
    for k in ORDER:
        x = arr[k]
        finite = x[np.isfinite(x)]
        def q(prob):
            return None if finite.size == 0 else round(float(np.quantile(finite, prob)), 2)
        q25, q75 = q(0.25), q(0.75)
        summary[k] = {
            "finite_n": int(finite.size),
            "undefined_n": int((~np.isfinite(x)).sum()),
            "undefined_fraction": round(float((~np.isfinite(x)).mean()), 4),
            "median": q(0.50),
            "q25": q25,
            "q75": q75,
            "iqr": None if q25 is None else round(q75 - q25, 2),
            "p05": q(0.05),
            "p95": q(0.95),
        }
    # adjacent-pair ordering reversals and gaps (pairwise complete)
    adjacent = {}
    for a, b in [("P", "E"), ("E", "ASR"), ("ASR", "M"), ("M", "T")]:
        xa, xb = arr[a], arr[b]
        ok = np.isfinite(xa) & np.isfinite(xb)
        if ok.sum() > 0:
            d = xb[ok] - xa[ok]
            q25, q50, q75 = [round(float(np.quantile(d, p)), 2) for p in (0.25, 0.50, 0.75)]
            adjacent[f"{a}_{b}"] = {
                "n_pairs": int(ok.sum()),
                "reversed_n": int((d < 0).sum()),
                "reversed_fraction": round(float((d < 0).mean()), 4),
                "gap_median": q50,
                "gap_q25": q25,
                "gap_q75": q75,
                "gap_iqr": round(q75 - q25, 2),
            }
        else:
            adjacent[f"{a}_{b}"] = {"n_pairs": 0, "reversed_n": 0,
                                      "reversed_fraction": None, "gap_median": None,
                                      "gap_q25": None, "gap_q75": None, "gap_iqr": None}

    # rank correlations with each finite output (pairwise complete)
    rank_corr = {}
    for k in ORDER:
        y = arr[k]
        rows = []
        for j, name in enumerate(names):
            x = samples[:, j]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() >= 10:
                rows.append((name, round(corrcoef_rank(x[ok], y[ok]), 3)))
        rows.sort(key=lambda z: abs(z[1]), reverse=True)
        rank_corr[k] = rows[:12]
    # joint rank linear model R^2 for complete cases (all five finite)
    joint_r2 = {}
    if valid_all.sum() >= 20:
        Y = np.column_stack([arr[k][valid_all] for k in ORDER])
        X = np.column_stack([rankdata(samples[valid_all, j]) for j in range(len(names))])
        # standardized rank regression, ordinary least squares with intercept
        Xa = np.column_stack([np.ones(X.shape[0]), X])
        for idx, k in enumerate(ORDER):
            beta, *_ = np.linalg.lstsq(Xa, rankdata(Y[:, idx]), rcond=None)
            pred = Xa @ beta
            ss_res = np.sum((rankdata(Y[:, idx]) - pred) ** 2)
            ss_tot = np.sum((rankdata(Y[:, idx]) - rankdata(Y[:, idx]).mean()) ** 2)
            joint_r2[k] = round(float(1 - ss_res / ss_tot), 3) if ss_tot > 0 else 0.0
    return {
        "delta": delta,
        "n_samples": int(len(samples)),
        "invalid_simulations": invalid,
        "all_five_defined_n": int(valid_all.sum()),
        "order_preserved_n": int(order_ok.sum()),
        "order_preserved_fraction": round(float(order_ok.mean()), 4),
        "order_preserved_ci95": wilson_ci(int(order_ok.sum()), len(samples)),
        "all_five_defined_fraction": round(float(valid_all.mean()), 4),
        "all_five_defined_ci95": wilson_ci(int(valid_all.sum()), len(samples)),
        "conditional_order_fraction": (round(float(order_ok.sum() / valid_all.sum()), 4)
                                       if valid_all.sum() > 0 else None),
        "conditional_order_ci95": (wilson_ci(int(order_ok.sum()), int(valid_all.sum()))
                                   if valid_all.sum() > 0 else [None, None]),
        "summary": summary,
        "adjacent_pairs": adjacent,
        "top_rank_correlations": rank_corr,
        "joint_rank_regression_r2": joint_r2,
        "random_seed": rng_seed,
        "raw_ages": {k: [None if not np.isfinite(v) else round(float(v), 2) for v in arr[k]]
                     for k in ORDER},
    }


def main():
    rng_seed = 20261217
    n = int(os.environ.get("MICROLINE_N", "1000"))
    results = {"nominal": simulate_from_params(NOMINAL), "nominal_parameters": NOMINAL}
    deltas = [float(x) for x in os.environ.get("MICROLINE_DELTAS", "0.002,0.01,0.05,0.25").split(",")]
    rows = []
    for delta in deltas:
        rng = np.random.default_rng(rng_seed)
        names, samples = lhs_design(n, rng, delta)
        res = analyze(samples, names, delta, rng_seed)
        results[f"delta_{delta:.3f}"] = res
        print(f"delta {delta}: order_preserved {res['order_preserved_n']}/{res['n_samples']} "
              f"({res['order_preserved_fraction']*100:.1f}%), all5={res['all_five_defined_n']}, invalid={res['invalid_simulations']}")
        row = {"delta": delta, "n_samples": res["n_samples"],
               "all_five_defined_n": res["all_five_defined_n"],
               "order_preserved_n": res["order_preserved_n"],
               "order_preserved_fraction": res["order_preserved_fraction"]}
        for k in ORDER:
            sm = res["summary"][k]
            row[f"{k}_median"] = sm["median"]; row[f"{k}_p05"] = sm["p05"]; row[f"{k}_p95"] = sm["p95"]
            row[f"{k}_undefined_n"] = sm["undefined_n"]
        rows.append(row)
    OUT = ROOT / "data"
    out = OUT / "joint_sensitivity_result.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # flat CSV summary
    import csv
    csv_path = OUT / "joint_sensitivity_summary.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print("written", out, csv_path)


if __name__ == "__main__":
    main()
