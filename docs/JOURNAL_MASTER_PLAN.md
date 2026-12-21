# Journal Extension Master Plan (`journal-extension`)

## Locked Invariants & Known Root Causes
- Draft file: `paper/journal_draft.tex` (branched from frozen `main:ICB14_MohammadRezaFekri.tex`).
- Canonical dataset: 106 subjects (exclude `{88, 92, 100}`), 1–40 Hz bandpass, NO per-trial z-score (`4,748` trials, `2769/396/1583` split, `split_seed=42`).
- Current Drive issue: `eegmmidb_mi.npz` is z-scored (`4,767` trials); `eegmmidb_mi_106_1_40hz.npz` is missing on Drive.
- Code issue: `scripts/run_cov_geometry.py` needs `StandardScaler()` before `LinearDiscriminantAnalysis` to match paper `eval_lda`.
- Existing 3-seed checkpoints on Drive: `eeg_privacy_workspace (1)/shared_data/pretrained_sanitizers/` (trained on z-scored cache).

## Execution Queue (Strict Order)
- [ ] **Step 0 (Gate):** Confirm `eval_lda` (`StandardScaler`) + rebuild/locate canonical 4,748-trial non-z-scored cache so `EA Only Cov-LDA ≈ 96.59%`.
- [ ] **Step 1 (Track 1 - Cov Geometry):** Patch `scripts/run_cov_geometry.py`, run 3 seeds on test split, generate `results/cov_geometry_trial_test.json` & `figures/fig5_cov_geometry.(png|pdf)`, update `paper/journal_draft.tex`.
- [ ] **Step 2 (Track 2 - Adaptive/Denoising Attackers):** Implement & run `scripts/run_adaptive_attackers.py` (3 seeds), update `paper/journal_draft.tex`.
- [ ] **Step 3 (Track 3 - Loss Ablation λ, μ):** Run λ and μ sweeps + unified post-hoc audit, add table/figure to `paper/journal_draft.tex`.
- [x] **Step 4a (Track 4 - Auditing Checklist):** Added `\subsection{Recommended Auditing Checklist}` (`2820e3a`).
- [ ] **Step 4b (Track 4 & 5 - Final Polish):** Merge Pearson `r` with `nMSE` table, resolve Step 2/3 `\ref` TODOs in checklist, final XeLaTeX compile.
