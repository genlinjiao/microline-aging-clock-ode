#!/usr/bin/env python3
"""Single-parameter scans of M-loop parameters (others fixed at nominal)."""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import joint_sensitivity as js

warnings.filterwarnings("ignore")

PARAMS = ["M_k_ros", "M_k_ros_base", "M_k_mi", "M_k_dmg", "M_k_rep", "M_k_nad"]


def order_ok(out):
    vals = [out[k] for k in js.ORDER]
    return (all(v is not None for v in vals)
            and all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)))


def main():
    mults = np.round(np.arange(0.80, 1.2001, 0.001), 4)
    base = dict(js.NOMINAL)
    rows = []
    for name in PARAMS:
        ok = []
        for m in mults:
            p = dict(base)
            p[name] = base[name] * float(m)
            out = js.simulate_from_params(p)
            ok.append(order_ok(out))
        ok = np.array(ok)
        # nearest failure around multiplier 1.0 on the grid
        center = int(np.argmin(np.abs(mults - 1.0)))
        lo = center
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        hi = center
        while hi < len(mults) - 1 and ok[hi + 1]:
            hi += 1
        rows.append({
            "parameter": name,
            "nominal_value": base[name],
            "grid_step_fraction": 0.001,
            "order_preserving_multiplier_min": float(mults[lo]),
            "order_preserving_multiplier_max": float(mults[hi]),
            "order_preserving_percent_min": round((mults[lo] - 1) * 100, 2),
            "order_preserving_percent_max": round((mults[hi] - 1) * 100, 2),
            "order_preserved_at_factor_minus_1pct": bool(ok[center - 10]),
            "order_preserved_at_factor_plus_1pct": bool(ok[center + 10]),
            "all_grid_points_preserved": bool(ok.all()),
        })
        print(name, rows[-1])
    (OUT / "single_parameter_scan.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "Supplementary_Table_S11_single_M_parameter_scan.csv", "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
