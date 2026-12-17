# microline-aging-clock-ode

Code, analysis scripts, and deposited artifacts for the manuscript:

**Shared-ROS aging-clock ODE models: threshold-crossing dynamics and parameter-dependent cascade ordering**

Author: Genlin Jiao (Independent Researcher)

- GitHub: https://github.com/genlinjiao/microline-aging-clock-ode
- Archived version (Zenodo): https://doi.org/10.5281/zenodo.25323353

## Layout

- `code/` — deterministic ODE implementations of the five mechanistic loops (P, M, E, ASR, T) and the coupled P-M model.
- `analysis/` — joint multi-parameter sensitivity analysis (32 parameters, standardized Latin hypercube sampling), adjacent-pair reversal analysis, threshold/dt convergence checks, ROS lookup audit and unified-resampling control, threshold-resolution audit, dense perturbation scan, upstream-ROS-only control, single-parameter scans, and figure/table generation.
- `data/model_outputs/` — per-loop simulation outputs.
- `data/` — parameter registry (Supplementary Table S2), sensitivity summaries (Supplementary Table S1), convergence table (Supplementary Table S3), and Supplementary Tables S4–S11 plus script outputs.
- `review_logs/` — adversarial review logs retained for audit transparency.
- `figures/` — Figures 1–5 (PNG and PDF).
- `notes/` — Supplementary Note S3 (legacy standalone retrospective protocol).

## Environment

Python 3.9+ with `numpy`, `scipy`, `matplotlib`, `openpyxl`.

```bash
pip install -r requirements.txt
```

## Reproducing the analyses

```bash
python run_all.py
```

`run_all.py` runs the five-loop implementations and all analysis scripts. All integrations are deterministic (no stochastic components; the joint sensitivity analysis uses a fixed seed, 20261217).

Key nominal natural-arm output-grid threshold-crossing ages are P = 56.0, E = 61.0, ASR = 74.25, M = 79.0, and T = 91.75 years; a common 0.05-y interpolated event-resolution audit gives P 55.21, E 59.97, ASR 74.23, M 78.92, and T 91.57 years, preserving the order P < E < ASR < M < T. The model nominal order reverses the literature-synthesized ASR–M pair. Joint perturbation of the 32 nominal parameters preserves the model nominal order in 100% of 1,000 samples at ±0.2%, 60.6% at ±1%, 10.1% at ±5%, and 3 of 1,000 samples at ±25%. The ASR loop is initialized at chronological age 25 y and integrated to 100 y; a dense ±0.2%–±1.0% scan is included in Supplementary Table S9.

## Scope and limitations

All loop parameters are nominal (level-4, literature-direction anchors). Band membership is a construction check, not independent validation, and the reported order is a nominal-configuration result rather than a robust prediction. The legacy standalone two-population `proteostasis` condition is separate from the five-loop model and is documented in `notes/Supplementary_Note_S3_legacy_retrospective_protocol.docx`.

## License

MIT License (code and data). See `LICENSE`.
