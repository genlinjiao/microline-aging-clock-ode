# microline-aging-clock-ode

Code, analysis scripts, and deposited artifacts for the manuscript:

**Mechanistic aging-clock ODE loops: tissue-typed dynamics, threshold-crossing sensitivity, and a nominal-configuration robustness boundary**

Author: Genlin Jiao (Independent Researcher)

- GitHub: https://github.com/genlinjiao/microline-aging-clock-ode
- Archived version (Zenodo): https://doi.org/10.5281/zenodo.25323354

## Layout

- `code/` — deterministic ODE implementations of the five mechanistic loops (P, M, E, ASR, T) and the coupled P-M model.
- `analysis/` — joint multi-parameter sensitivity analysis (32 parameters, Latin hypercube sampling), adjacent-pair reversal analysis, threshold/dt convergence checks, and figure/table generation.
- `data/model_outputs/` — per-loop simulation outputs.
- `data/` — parameter registry (Supplementary Table S2), sensitivity summaries (Supplementary Table S1), convergence table (Supplementary Table S3), and script outputs.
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

`run_all.py` runs the five-loop implementations and the analysis scripts. All integrations are deterministic (no stochastic components; the joint sensitivity analysis uses a fixed seed, 20261217).

Key nominal natural-arm threshold-crossing ages are P = 56.0, E = 61.0, ASR = 74.2, M = 79.0, and T = 91.8 years; the model nominal order reverses the literature-synthesized ASR–M pair. Joint perturbation of 32 nominal parameters preserves the model nominal order in 100% of 1,000 samples at ±0.2%, 60.6% at ±1%, 10.1% at ±5%, and 0.3% at ±25%.

## Scope and limitations

All loop parameters are nominal (level-4, literature-direction anchors). Band membership is a construction check, not independent validation, and the reported order is a nominal-configuration result rather than a robust prediction. The legacy standalone two-population `proteostasis` condition is separate from the five-loop model and is documented in `notes/Supplementary_Note_S3_legacy_retrospective_protocol.docx`.

## License

MIT License (code and data). See `LICENSE`.
