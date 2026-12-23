# Revision Sprint — BSPC Manuscript (EEG Brainprint Privacy Audit)

**Branch:** `journal-extension`  
**Goal:** Targeted revision sprint (no full rewrite) addressing statistical uncertainty, Noise Control / Checkpoint provenance, and Riemannian/privacy literature framing.

## Roadmap
- **Phase 1 (Days 1–2, no new runs):** Map every reported metric to its exact protocol, noise target, and checkpoint set.
- **Phase 2 (Days 3–6):** Re-analyze existing outputs, run additional seeds if feasible (`n_seeds = 10`, keeping `42, 123, 456`), and separate seed vs. subject uncertainty.
- **Phase 3 (Days 7–9):** Build comparison table and revise `Discussion` around threat model, evaluation protocol, and Riemannian/privacy baselines.
- **Phase 4 (Days 10–12):** Align `Abstract`, `Methods`, `Results`, `Discussion`, `Limitations`, and `Conclusion`.

## Statistical & Uncertainty Notes
- Current 3-seed baseline: `S = {42, 123, 456}` (`Mean ± SD`, `ddof=1`).
- Separate **seed variability** (`Mean ± SD` across seeds) from **subject variability** (subject-level bootstrap, `B = 10,000`, 2.5th–97.5th percentiles, plus macro-averaged accuracy and paired bootstrap `Δ` CIs).
- Compute worst-case ID per run before averaging: `W_j = max_k A_{j,k}`.
- Add per-subject distributions (box/violin) and worst-case attacker dominance per seed.

## Noise Control & Checkpoint Provenance
- Clarify `5.69 ± 3.95%` (post-hoc trial-level audit, `nMSE ≈ 4.04 ± 1.07`) vs. `8.11 ± 2.53%` (covariance-geometry audit on retrained/cached checkpoints, `nMSE ≈ 3.33 ± 0.73`).
- Add an Original vs. Retrained/Cached checkpoint comparison table (`Seed`, `Split`, `Epoch`, `λ`, `μ`, `nMSE`, `Cov-LDA`).
- Explicitly document in `Methods`: train/test noise independence, dataset vs. per-trial `nMSE` matching, noise seed independence, and attacker retraining.
- Fix `Conclusion` wording on `Noise Control`: `76.76 ± 12.02%` refers to `BP-LDA`, not `Cov-LDA`; noise is not a complete privacy defense.

## Literature & Supplementary Experiments
- Compare against Meng et al. (2023), Chen et al. (2025), Wu et al. (2024), Shi et al. (2025), and verify 2026 works (SAFE, Manifold-SimCLR) before citing.
- Add comparison table in `Related Work` / `Discussion`.
- Optional high-value supplementary test: **Riemannian MDM** and **Tangent Space Classifier** across `Raw`, `EA`, `EA + GRL`, and `Matched Noise`.

## Action Checklist (0 / 13)
- [ ] Run at least 10 seeds with fixed split (`Statistical analysis`)
- [ ] Subject-level bootstrap with 95% CI (`Statistical analysis`)
- [ ] Separate seed vs. subject uncertainty (`Statistical analysis`)
- [ ] Report Macro Accuracy and Worst-case ID (`Statistical analysis`)
- [x] Disambiguate `5.69%` and `8.11%` by protocol (`Noise control`)
- [x] Add Original vs. Retrained checkpoint table (`Noise control`)
- [x] Record Noise Seed and `nMSE` target (`Noise control`)
- [ ] Revise `Abstract` and `Conclusion` (`Noise control`)
- [ ] Compare with Meng et al. and Chen et al. (`Literature`)
- [ ] Compare with Riemannian EEG literature (`Literature`)
- [ ] Add Riemannian MDM and Tangent Space classifiers if feasible (`Literature`)
- [ ] Rewrite `Discussion` and `Limitations` (`Writing`)
- [ ] Verify number consistency across `Abstract`, tables, and `Conclusion` (`Writing`)
