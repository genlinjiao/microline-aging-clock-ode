#!/usr/bin/env python3
"""Build Figure 5 and Supplementary Table S1 for the joint parameter sensitivity analysis."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data"
import sys
sys.path.insert(0, str(HERE))
import joint_sensitivity as js

DELTAS = [0.002, 0.01, 0.05, 0.25]
KEYS = ["delta_0.002", "delta_0.010", "delta_0.050", "delta_0.250"]
LOOPS = ["P", "E", "ASR", "M", "T"]
COLORS = {"P": "#4C6EA8", "E": "#5B9B7B", "ASR": "#B08B4C",
          "M": "#7B5EA0", "T": "#4C8F9B"}


def load():
    res = json.loads((OUT / "joint_sensitivity_result.json").read_text())
    # Reconstruct the same LHS designs to compute full parameter correlations.
    names = list(js.NOMINAL)
    corr_rows = []
    corr_maps = {}
    for delta, key in zip(DELTAS, KEYS):
        rng = np.random.default_rng(20261217)
        _, samples = js.lhs_design(1000, rng, delta)
        cmap = {}
        for loop in LOOPS:
            y = np.array([np.nan if v is None else v for v in res[key]["raw_ages"][loop]])
            for j, name in enumerate(names):
                ok = np.isfinite(y)
                if ok.sum() >= 10:
                    rho = spearmanr(samples[ok, j], y[ok]).statistic
                    if not np.isfinite(rho):
                        rho = 0.0
                    rho = round(float(rho), 4)
                else:
                    rho = 0.0
                cmap[(name, loop)] = rho
                corr_rows.append([delta, loop, name, rho])
        corr_maps[delta] = cmap
    return res, names, corr_rows, corr_maps


def make_figure(res, corr_maps):
    fig = plt.figure(figsize=(10.0, 6.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.46, wspace=0.32)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # A: order preservation fractions
    x = np.arange(len(DELTAS))
    frac = [res[k]["order_preserved_fraction"] * 100 for k in KEYS]
    cond = [res[k]["conditional_order_fraction"] * 100 for k in KEYS]
    frac_lo = [(res[k]["order_preserved_ci95"][0] or 0) * 100 for k in KEYS]
    frac_hi = [(res[k]["order_preserved_ci95"][1] or 0) * 100 for k in KEYS]
    cond_lo = [(res[k]["conditional_order_ci95"][0] or 0) * 100 for k in KEYS]
    cond_hi = [(res[k]["conditional_order_ci95"][1] or 100) * 100 for k in KEYS]
    axA.errorbar(x, frac, yerr=[np.array(frac) - frac_lo, np.array(frac_hi) - np.array(frac)],
                 fmt="o-", color="#4C6EA8", lw=1.6, ms=5, capsize=2,
                 label="All 1,000 samples")
    axA.errorbar(x, cond, yerr=[np.array(cond) - cond_lo, np.array(cond_hi) - np.array(cond)],
                 fmt="s--", color="#B08B4C", lw=1.4, ms=4.5, capsize=2,
                 label="All five defined only")
    for xi, v in zip(x, frac):
        axA.text(xi, v + 3.5, f"{v:.1f}", ha="center", fontsize=7, color="#4C6EA8")
    for xi, v in zip(x, cond):
        axA.text(xi, v - 8.0, f"{v:.1f}", ha="center", fontsize=6.6, color="#8a6a30")
    axA.set_xticks(x)
    axA.set_xticklabels(["±0.2%", "±1%", "±5%", "±25%"], fontsize=8)
    axA.set_ylim(-3, 108)
    axA.set_ylabel("Cascade order preserved (%)", fontsize=8.5)
    axA.set_xlabel("Joint parameter perturbation", fontsize=8.5)
    axA.set_title("A  Order preservation", loc="left", fontsize=9, fontweight="bold")
    axA.legend(fontsize=6.7, frameon=False, loc="upper right")
    axA.spines[["top", "right"]].set_visible(False)
    axA.tick_params(labelsize=7.5)

    # B: boxplots at ±5% and ±25%
    data = []
    positions = []
    for di, (delta, key) in enumerate(zip(DELTAS, KEYS)):
        if delta not in (0.05, 0.25):
            continue
        for li, loop in enumerate(LOOPS):
            vals = [v for v in res[key]["raw_ages"][loop] if v is not None]
            data.append(vals)
            positions.append(di * 5.9 + li)
    bp = axB.boxplot(data, positions=positions, widths=0.62, patch_artist=True,
                     showfliers=False, medianprops=dict(color="black", lw=1.0))
    for patch, (di, li) in zip(bp["boxes"], [(0, i) for i in range(5)] + [(1, i) for i in range(5)]):
        patch.set_facecolor(COLORS[LOOPS[li]])
        patch.set_alpha(0.68)
        patch.set_edgecolor("#333333")
    axB.set_xticks([0 * 5.9 + i for i in range(5)] + [1 * 5.9 + i for i in range(5)])
    axB.set_xticklabels(LOOPS * 2, fontsize=7.5)
    axB.set_ylabel("Collapse age (years)", fontsize=8.5)
    axB.set_ylim(0, 102)
    axB.set_title("B  Collapse-age distributions (±5%, ±25%)", loc="left", fontsize=9, fontweight="bold")
    axB.text(2, 97, "±5%", ha="center", fontsize=8, color="#444444")
    axB.text(8, 97, "±25%", ha="center", fontsize=8, color="#444444")
    axB.tick_params(labelsize=7.5)
    axB.spines[["top", "right"]].set_visible(False)

    # C: top parameter correlations at ±1%
    cmap = corr_maps[0.01]
    maxabs = {}
    for name in js.NOMINAL:
        maxabs[name] = max(abs(cmap[(name, l)]) for l in LOOPS)
    top = sorted(maxabs, key=lambda n: maxabs[n], reverse=True)[:12]
    M = np.array([[cmap[(p, l)] for l in LOOPS] for p in top])
    im = axC.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    axC.set_yticks(range(len(top)))
    axC.set_yticklabels(top, fontsize=7.2)
    axC.set_xticks(range(len(LOOPS)))
    axC.set_xticklabels(LOOPS, fontsize=8.5)
    for i in range(len(top)):
        for j in range(len(LOOPS)):
            axC.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center",
                     fontsize=6.1, color="white" if abs(M[i, j]) > 0.42 else "#222222")
    axC.set_title("C  Spearman rank correlations at ±1% (top 12 parameters by max |ρ|)",
                  loc="left", fontsize=9, fontweight="bold")
    cb = fig.colorbar(im, ax=axC, fraction=0.024, pad=0.015)
    cb.set_label("Spearman ρ", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.8)
    axC.tick_params(length=0)

    outdir = ROOT / "figures"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / "Figure_5.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / "Figure_5.pdf", bbox_inches="tight")
    plt.close(fig)
    return top


def write_tables(res, corr_rows, top):
    # CSV of full rank correlations
    corr_path = OUT / "joint_sensitivity_correlations.csv"
    with open(corr_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["delta", "loop", "parameter", "spearman_rho"])
        w.writerows(corr_rows)

    # XLSX Supplementary Table S1
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active; ws.title = "Summary_by_delta"
    ws.append(["delta", "n_samples", "all_five_defined_n", "all_five_defined_ci_low",
               "all_five_defined_ci_high", "order_preserved_n", "order_preserved_fraction",
               "order_preserved_ci_low", "order_preserved_ci_high",
               "conditional_order_fraction", "conditional_order_ci_low",
               "conditional_order_ci_high"])
    for d, key in zip(DELTAS, KEYS):
        r = res[key]
        ws.append([d, r["n_samples"], r["all_five_defined_n"],
                   r["all_five_defined_ci95"][0], r["all_five_defined_ci95"][1],
                   r["order_preserved_n"], r["order_preserved_fraction"],
                   r["order_preserved_ci95"][0], r["order_preserved_ci95"][1],
                   r["conditional_order_fraction"],
                   r["conditional_order_ci95"][0], r["conditional_order_ci95"][1]])
    ws = wb.create_sheet("Collapse_ages")
    ws.append(["delta", "loop", "finite_n", "undefined_n", "median", "q25", "q75", "iqr", "p05", "p95"])
    for d, key in zip(DELTAS, KEYS):
        for loop in LOOPS:
            s = res[key]["summary"][loop]
            ws.append([d, loop, s["finite_n"], s["undefined_n"], s["median"],
                       s["q25"], s["q75"], s["iqr"], s["p05"], s["p95"]])
    ws = wb.create_sheet("Adjacent_pair_reversals")
    ws.append(["delta", "pair", "n_pairs", "reversed_n", "reversed_fraction",
               "gap_median", "gap_q25", "gap_q75", "gap_iqr"])
    adj_rows = []
    for d, key in zip(DELTAS, KEYS):
        for pair, st in res[key]["adjacent_pairs"].items():
            ws.append([d, pair, st["n_pairs"], st["reversed_n"], st["reversed_fraction"],
                       st["gap_median"], st["gap_q25"], st["gap_q75"], st["gap_iqr"]])
            adj_rows.append([d, pair, st["n_pairs"], st["reversed_n"], st["reversed_fraction"],
                             st["gap_median"], st["gap_q25"], st["gap_q75"], st["gap_iqr"]])
    with open(OUT / "joint_sensitivity_adjacent_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["delta", "pair", "n_pairs", "reversed_n", "reversed_fraction",
                    "gap_median", "gap_q25", "gap_q75", "gap_iqr"])
        w.writerows(adj_rows)
    ws = wb.create_sheet("Top_correlations")
    ws.append(["delta", "loop", "rank", "parameter", "spearman_rho"])
    for d, key in zip(DELTAS, KEYS):
        for loop in LOOPS:
            for rank, (param, rho) in enumerate(res[key]["top_rank_correlations"][loop][:10], 1):
                ws.append([d, loop, rank, param, rho])
    ws = wb.create_sheet("Parameter_metadata")
    ws.append(["parameter", "nominal_value"])
    for k, v in js.NOMINAL.items():
        ws.append([k, v])
    xlsx_path = OUT / "Supplementary_Table_S1.xlsx"
    wb.save(xlsx_path)
    print("wrote", corr_path, xlsx_path)


def main():
    res, names, corr_rows, corr_maps = load()
    top = make_figure(res, corr_maps)
    write_tables(res, corr_rows, top)
    print("top parameters", top)


if __name__ == "__main__":
    main()
