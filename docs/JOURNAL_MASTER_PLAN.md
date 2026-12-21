# Journal Extension Master Plan (`journal-extension`)

## Canonical Source (Verified from `Untitled0.ipynb` Cell 0 + `run_noise_control.py`)
- Dataset: `/content/drive/MyDrive/eegmmidb_cache/runlevel_cache.npz` (1–40 Hz, NO per-trial z-score, 106 subjects, 4,748 trials, `2769/396/1583` split, `split_seed=42`).
- Reference audit: `/content/drive/MyDrive/eegmmidb_cache/trial_level_matched_3seed_audit.json`.
- Sanitizer: `ResidualSanitizer` (two depthwise-separable Conv1d blocks, k=15, zero-init last layer).
- Training: `LAM_ADV=2.0, MU_FID=0.1, epochs=60, ramp=10, lr=1e-3, bs=64` — **final epoch 60** (no val selection on sanitizer; `eval_posthoc_nn` uses val selection over 45 epochs).
- Noise control: directly imports canonical `match_noise_nmse` from `scripts/noise_control_ea.py` (mode=`band`, `[1, 40]` Hz). Logs both `nmse_global` and `nmse_per_trial`, plus `pearson_r_trial`.
- Cov-LDA / BP-LDA: `StandardScaler` fit on `tr` only -> `LDA(solver='lsqr', shrinkage='auto')`; `extract_log_cov(eps=1e-5)` with `sqrt(2)` off-diagonal weighting; `extract_bp` bands `[(1,4), (4,8), (8,13), (13,30), (30,45)]`, `nperseg=256`.
- Persistent Drive output: `/content/drive/MyDrive/eeg_privacy_workspace (1)/journal_ext/`.

## Strict Execution Queue
- [x] **Step 0 (Gate):** Local `scripts/test_parity.py` + Colab gate on `runlevel_cache.npz` (`Raw BP-LDA ≈ 99.56%`, `EA Cov-LDA ≈ 96.59%`, seed 42 full post-hoc audit check).
- [x] **Step 1 (Track 1 - Cov Geometry):** Canonical 3-seed `ResidualSanitizer` checkpoints on Drive + Log-Euclidean intra/inter distances & `Cov-LDA` on `test` -> `cov_geometry_canonical.json` & `fig5_cov_geometry.(png|pdf)`.
- [ ] **Step 2 (Track 2 - Adaptive/Denoising Attackers):** Denoising/filtering attackers on matched noise + sanitizer + EA (3 seeds).
- [ ] **Step 3 (Track 3 - Loss Ablation):** Sweep `lambda` and `mu` using the same `ResidualSanitizer` trainer and audit pipeline.
- [x] **Step 4a (Track 4 - Auditing Checklist):** Inserted `\subsection{Recommended Auditing Checklist}` (`2820e3a`).
- [ ] **Step 4b (Track 4 & 5 - Manuscript Sync & Polish):** Fix sanitizer epoch-60 wording (replace `dcb5e73` val-selection note), clarify global vs per-trial nMSE, merge Pearson `r` with `nMSE`, insert Step 1–3 tables/figures & checklist `\ref`s, final XeLaTeX compile.
