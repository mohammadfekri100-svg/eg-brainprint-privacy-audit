# Journal Extension — Invariants & Do-Not-Forget Notes

1. **Branch Hygiene:**
   - `main` (`35ea864`) is the frozen ICB14 conference snapshot. Do not modify it.
   - All journal code, scripts, and drafts live on `journal-extension`.

2. **Strict Cohort Invariant (106 Subjects / 4748 Trials):**
   - `eegmmidb_mi.npz` contains 109 subjects (4917 trials).
   - Every journal experiment and figure MUST exclude PhysioNet subjects `{88, 92, 100}` and assert `N == 106` and `trials == 4748` (matching the paper tables; avoiding the old `N=109` mismatch).

3. **Step 2 (`step2_cov_geometry`) Must Include `EA + Multi-Adv`:**
   - Pretrained sanitizer checkpoints were not saved from earlier runs.
   - Before finalizing `fig5_cov_geometry.png`, train and atomically save per-seed sanitizer checkpoints (`seeds 42, 123, 456`) under `shared_data/pretrained_sanitizers/`, then evaluate `Raw`, `EA Only`, `EA + Multi-Adv`, and matched-noise controls together.

4. **Multi-Seed Reporting:**
   - Always compute and report `mean ± SD (ddof=1)` across seeds `42, 123, 456` for both tables and figures (no single-seed figures).

5. **Text Consistency in Journal Draft:**
   - Keep the unified `nMSE` definition (fixed in `35ea864`).
   - Fix the wording contradiction between "no defense below 98%" and the matched-noise control row when drafting the journal manuscript.

6. **Trial-Level Split & Leak-Free EA Invariants:**
   - Exact trial-level split: `2769 / 396 / 1583` (1/3 test, 12.5% of remainder val) with fixed `split_seed=42` decoupled from `train_seed`, verified by `test_idx_hash`.
   - Fit EA whitening matrices strictly on `train_idx` with `eps=1e-5` relative to `lambda_max`.
   - Checkpoint naming includes split type: `sanitizer_trial_ea_multiadv_lam2_seed<S>.pt`.
   - Document validation selection rule (`v_mi - 0.5 * max(v_eeg, v_shl)` from epoch 15) in the journal Methods section.
   - Report primary Step 2 Log-Euclidean covariance geometry on the `test` split (1583 trials) with `C_i = XX^T/T + 1e-5 * (tr/C) * I` and a scale-invariant kNN/LDA companion metric; keep full-4748 analysis as appendix.
