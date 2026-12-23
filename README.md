# Auditing Adversarial and Spatial Whitening Defenses Against EEG Brainprint Identification in Motor Imagery

**Authors:** Mohammad Reza Fekri (University of Tehran), Monire SadrBazaz (Tarbiat Modares University)

This repository contains the experimental audit, multi-seed results, and publication figures investigating the **cross-architecture evaluation gap** in EEG privacy defenses on the PhysioNet EEGMMIDB dataset (64 channels, 160 Hz, 1–40 Hz bandpass, `N = 106` subjects after excluding 128 Hz subjects `[88, 92, 100]`; chance level: `0.94%`).

All primary results below use **identical preprocessing**, **identical subject cohort (`N = 106`)**, and **three training seeds (`[42, 123, 456]`)**, reported as **mean ± sample std (`ddof=1`)**. Deterministic classical attackers (`BP-LDA`, `Cov-LDA`) have `0.00` std on `Raw Baseline` and `EA Only`.

---

## 1. Run-Level Split Audit (Train/Val: Runs 4, 8 | Test: Run 12)

Within-session run-level split (`2769` train, `396` val, `1583` test trials):

| Condition | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) | Cov-LDA ID (%) | Worst-Case ID (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** | 80.94 ± 0.63 | 64.45 ± 5.22 | 86.73 ± 1.10 | 97.98 ± 0.00 | 100.00 ± 0.00 | **100.00 ± 0.00** |
| **EA Only** | 79.07 ± 1.11 | 31.52 ± 6.35 | 71.74 ± 3.89 | 98.99 ± 0.00 | 98.42 ± 0.00 | **98.99 ± 0.00** |
| **EA + Multi-Adv (λ=2.0)** | 79.32 ± 0.58 | 12.95 ± 6.20 | 28.72 ± 4.03 | 89.89 ± 2.34 | 98.67 ± 0.26 | **98.67 ± 0.26** |

*Signal distortion (`EA + Multi-Adv, λ=2.0`):* `nMSE = 4.72 ± 1.21`.

---

## 2. Matched Trial-Level Split Audit (Random Stratified Split, Identical Preprocessing)

Within-session random trial-level split (`2769` train, `396` val, `1583` test trials) using the exact same `1–40 Hz` cache and `N = 106` subjects as the run-level split:

| Condition | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) | Cov-LDA ID (%) | Worst-Case ID (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** | 81.68 ± 0.35 | 70.29 ± 4.74 | 91.96 ± 1.33 | 99.56 ± 0.00 | 100.00 ± 0.00 | **100.00 ± 0.00** |
| **EA Only** | 79.77 ± 0.29 | 33.15 ± 8.67 | 75.83 ± 12.95 | 100.00 ± 0.00 | 96.59 ± 0.00 | **100.00 ± 0.00** |
| **EA + Multi-Adv (λ=2.0)** | 78.84 ± 0.83 | 13.96 ± 4.35 | 40.35 ± 7.17 | 97.64 ± 1.83 | 99.77 ± 0.13 | **99.79 ± 0.10** |

*Signal distortion (`EA + Multi-Adv, λ=2.0`):* `nMSE = 4.04 ± 1.07`.

---

## Visual Summary

### 1. Cross-Architecture Evaluation Gap (Run-Level, 3 Seeds)
![Cross-Architecture Evaluation Gap](figures/fig1_runlevel_evaluation_gap.png)

### 2. Matched Trial-Level vs. Run-Level Comparison (N = 106)
![Split Comparison](figures/fig2_split_dependence_mi_privacy.png)

### 3. Spatial Covariance Audit (Legacy Trial-Level Split, N = 109, seed = 42)
![Covariance Audit](figures/fig3_covariance_audit.png)

---

## Key Findings & Scope

* **Cross-Architecture Evaluation Gap:** Multi-adversarial GRL (`λ=2.0`) substantially suppresses the neural attackers it was trained against (`EEGNet` down to `12.95 ± 6.20%` and `ShallowConvNet` to `28.72 ± 4.03%` at run level), but this protection does **not** transfer to unseen classical second-order attackers (`Cov-LDA`: `98.67 ± 0.26%` run-level, `99.77 ± 0.13%` matched trial-level).
* **Worst-Case Privacy Remains ≥98%:** Under both within-session protocols, no audited defense reduced worst-case subject identification below `98%`, while introducing substantial waveform distortion (`nMSE > 4.0`) and modest MI utility drops (`-1.62 pp` run-level; `-2.84 pp` matched trial-level).
* **Spatial Covariance Audit Note:** The single-seed (`seed=42`) covariance geometry audit in Figure 3 was conducted on the earlier `4–40 Hz` per-trial z-scored `N = 109` split; while off-diagonal covariance energy increased (~4.2× from `0.27` to `1.14`), the log-Euclidean between/within dispersion ratio remained unchanged (`0.45` vs. `0.44`).
* **Limitations:** Both audited protocols are **within-session** on a single dataset (PhysioNet EEGMMIDB). Cross-session generalization (e.g., separate recording days) remains untested and is left for future work.

---

## Repository Structure

* `results/run_level_3seed_audit.json` — 3-seed run-level audit (`N=106`, `ddof=1`).
* `results/trial_level_matched_3seed_audit.json` — 3-seed matched trial-level audit (`N=106`, `ddof=1`).
* `figures/` — 300 DPI `.png` and vector `.pdf` figures for publication.

<!-- AUDIT_TABLES:START -->
## 3-Seed Audit Summary (Auto-Generated from JSON)

### Run-Level Split (3 seeds, N=106)
Source: `results/run_level_3seed_audit.json`

| Condition | MI Utility (%) | EEGNet (%) | ShallowConvNet (%) | BP-LDA (%) | Cov-LDA (%) | Worst-Case (%) |
|---|---:|---:|---:|---:|---:|---:|
| Raw Baseline | 80.94 ± 0.63 | 64.45 ± 5.22 | 86.73 ± 1.10 | 97.98 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| EA Only | 79.07 ± 1.11 | 31.52 ± 6.35 | 71.74 ± 3.89 | 98.99 ± 0.00 | 98.42 ± 0.00 | 98.99 ± 0.00 |
| EA + Multi-Adv (λ=2.0) | 79.32 ± 0.58 | 12.95 ± 6.20 | 28.72 ± 4.03 | 89.89 ± 2.34 | 98.67 ± 0.26 | 98.67 ± 0.26 |

### Matched Trial-Level Split (3 seeds, N=106)
Source: `results/trial_level_matched_3seed_audit.json`

| Condition | MI Utility (%) | EEGNet (%) | ShallowConvNet (%) | BP-LDA (%) | Cov-LDA (%) | Worst-Case (%) |
|---|---:|---:|---:|---:|---:|---:|
| Raw Baseline | 81.68 ± 0.35 | 70.29 ± 4.74 | 91.96 ± 1.33 | 99.56 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| EA Only | 79.77 ± 0.29 | 33.15 ± 8.67 | 75.83 ± 12.95 | 100.00 ± 0.00 | 96.59 ± 0.00 | 100.00 ± 0.00 |
| EA + Multi-Adv (λ=2.0) | 78.84 ± 0.83 | 13.96 ± 4.35 | 40.35 ± 7.17 | 97.64 ± 1.83 | 99.77 ± 0.13 | 99.79 ± 0.10 |
<!-- AUDIT_TABLES:END -->

## Matched Band-Limited Noise Control (3-Seed Audit, 1–40 Hz)

Verified on the exact canonical dataset (`N=106`, 4,748 trials, split `2769/396/1583`, sanity gate: `BP-LDA Raw = 99.56%`, `Cov-LDA EA = 96.59%`). Band-limited (1–40 Hz) Gaussian noise is injected onto EA-aligned signals matched per-trial to the exact `nMSE` budget of `EA + Multi-Adv (λ=2.0)`:

| Condition | Realized `nMSE` | MI Utility (%) | EEGNet ID (%) | ShallowConv ID (%) | BP-LDA ID (%) | Cov-LDA ID (%) | Worst-Case ID (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EA + Multi-Adv (λ=2.0)** | 4.04 ± 1.07 | 78.84 ± 0.83 | 13.96 ± 4.35 | 40.35 ± 7.17 | 97.64 ± 1.83 | 99.77 ± 0.13 | **99.79 ± 0.10** |
| **EA + Band-Limited Noise (Matched nMSE)** | 4.04 ± 1.07 | **79.41 ± 0.70** | **3.35 ± 1.16** | **3.20 ± 1.17** | **76.76 ± 12.02** | **5.69 ± 3.95** | **76.76 ± 12.02** |

* **Key Finding:** At the matched `nMSE` distortion budget, unstructured band-limited Gaussian noise outperforms `EA + Multi-Adv (λ=2.0)` against all four standard single-trial attackers at comparable MI utility, supporting the conclusion that the neural sanitizer's `Cov-LDA` persistence (`99.77%` vs `5.69%`) stems from structured spatial distortion. (As shown in Step 2 below, oracle-linked multi-trial fusion still recovers `≥99.9%` `BP-LDA` under matched noise.) Even under this noise, spectral `BP-LDA` still recovers **76.76 ± 12.02%** subject identity.


---

## Log-Euclidean Covariance Geometry & Distortion Controls (3 Seeds, Held-Out Test Split)

Audited on the exact canonical matched trial-level split (`N=106`, `2769/396/1583`, `test_idx_hash=de3f2769769548a4`, `11,032` intra-subject and `1,241,121` inter-subject test pairs; `scripts/journal_core.py`, `results/cov_geometry_canonical.json`):

| Condition | Global `nMSE` | Trial Pearson `r` | Log-E Ratio | LDA Ratio | LDA Silhouette | 1-NN (%) | Cov-LDA (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** (det.) | 0.00 | 1.000 | 2.406 | 8.636 | +0.629 | 100.00 | 100.00 |
| **EA Only** (det.) | 0.00 | 1.000 | 1.125 | 2.005 | +0.198 | 68.48 | 96.59 |
| **EA + Multi-Adv (λ=2.0, μ=0.1)** | 3.33 ± 0.73 | **0.392 ± 0.018** | 1.085 ± 0.004 | **1.983 ± 0.071** | **+0.198 ± 0.016** | 62.12 ± 0.61 | **99.66 ± 0.15** |
| **Gain Control (matched nMSE)** | 3.33 ± 0.73 | 1.000 ± 0.000 | 1.125 ± 0.000 | 2.005 ± 0.000 | +0.198 ± 0.000 | 68.54 ± 0.45 | 96.61 ± 0.03 |
| **Matched Noise (global target)** | 3.33 ± 0.73 | 0.484 ± 0.038 | 1.011 ± 0.002 | 1.016 ± 0.006 | -0.052 ± 0.002 | 7.75 ± 1.96 | **8.11 ± 2.53** |
| **Matched Noise (per-trial vec.)** | 3.33 ± 0.73 | 0.486 ± 0.040 | 1.016 ± 0.001 | 1.024 ± 0.003 | -0.074 ± 0.019 | 7.08 ± 2.58 | **7.67 ± 2.76** |
| **Band Noise (`nMSE = 4`)** | 4.00 | 0.447* | 1.009 ± 0.000 | 1.010 ± 0.001 | -0.052 ± 0.001 | 5.12 ± 0.26 | 4.97 ± 0.55 |
| **Band Noise (`nMSE = 16`)** | 16.00 | 0.243* | 1.006 ± 0.000 | 1.002 ± 0.000 | -0.050 ± 0.001 | 1.62 ± 0.41 | 1.18 ± 0.19 |

*\*Theoretical independent-noise reference `r = (1 + nMSE)^(-1/2)`; all other `r` values are empirical test-split per-trial means.*

- **3-Seed Post-Hoc Verification of Cached Checkpoints:** `MI = 79.11 ± 0.40%`, `EEGNet = 12.45 ± 4.02%`, `ShallowConvNet = 34.60 ± 9.02%`, `BP-LDA = 98.27 ± 2.17%`, `Cov-LDA = 99.66 ± 0.15%`, `Worst-Case = 99.71 ± 0.08%` (`nmse_global = 3.33 ± 0.73`, `nmse_per_trial = 3.36 ± 0.77`).
- **Mechanism Supported:** Despite lower linear waveform correlation (`r = 0.392`) than matched noise (`r = 0.484`), the learned sanitizer preserves `EA Only` shrinkage-LDA cluster separation (`+0.198` silhouette) and pushes `Cov-LDA` to `99.66%`, whereas both global- and per-trial-matched noise collapse silhouette below zero (`-0.052` / `-0.074`) and `Cov-LDA` to `7.7–8.1%`. Meanwhile, the equal-`nMSE` gain control (`r = 1.000`, `Cov-LDA = 96.61%`) demonstrates that large `nMSE` does not imply information loss.
- **Reproduce:** `python scripts/journal_core.py --seeds 42 123 456 --posthoc-seeds 42 123 456`

![Log-Euclidean Covariance Geometry Audit](figures/fig5_cov_geometry.png)

## Audit Notes: nMSE & Reproducibility
- **nMSE & Correlation:** Primary reported `nMSE` is global `mean((X_san - X_in)^2) / Var(X_in)` on the test split (matching `run_audit`); `scripts/journal_core.py` also logs per-trial `nMSE_i` and empirical per-trial Pearson correlation `r` alongside a matched-`nMSE` scalar gain control.
- **GRL & Checkpoints:** Canonical `ResidualSanitizer` trains for 60 epochs (`lam=2.0`, `mu=0.1`, ramp=10) and uses the final epoch (epoch 60) with no validation-based checkpoint selection on the sanitizer; fresh post-hoc neural attackers select best validation accuracy over 45 epochs. See `scripts/journal_core.py` and `scripts/test_parity.py`.
- **Pearson fidelity reference (`results/pearson_fidelity.json`):** Theoretical r = 1/sqrt(1+nMSE) for {0.25, 1, 4, 16} -> {0.8944, 0.7071, 0.4472, 0.2425} (labeled theoretical, not empirical X_san).

### Step 3: Loss Ablation Study ($\lambda$-sweep and $\mu$-sweep, 3 Seeds)

27 runs across 9 $(\lambda, \mu)$ pairs on the canonical 106-subject split (`hash=de3f2769769548a4`), aggregated in `results/loss_ablation_summary.json` and plotted in `figures/fig7_loss_ablation.pdf`.

| $(\lambda, \mu)$ | MI (%) | EEGNet (%) | Shallow (%) | BP-LDA (%) | Cov-LDA (%) | nMSE | $r$ | $\mathrm{LDA}_r$ | Sil. | 1-NN (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(0.0, 0.1)` | 79.30 | 30.78 | 69.65 | 99.98 | 97.75 | 0.075 | 0.964 | 1.965 | 0.217 | 65.95 |
| `(0.5, 0.1)` | 77.57 | 17.31 | 38.91 | 99.81 | 99.94 | 1.298 | 0.545 | 2.049 | 0.243 | 63.59 |
| `(1.0, 0.1)` | 79.41 | 15.18 | 37.80 | 99.64 | 99.79 | 2.036 | 0.458 | 2.007 | 0.215 | 62.16 |
| `(5.0, 0.1)` | 78.65 | 12.15 | 30.11 | 86.06 | 99.33 | 11.476 | 0.222 | 1.802 | 0.142 | 58.94 |
| `(10.0, 0.1)` | 78.33 | 11.14 | 26.51 | 77.26 | 99.20 | 25.288 | 0.159 | 1.823 | 0.128 | 56.06 |
| `(2.0, 0.0)` | 78.67 | 6.97 | 5.50 | 94.08 | 98.29 | 9372.529 | -0.002 | 1.831 | 0.105 | 48.54 |
| `(2.0, 0.01)` | 78.48 | 13.62 | 24.62 | 81.39 | 99.35 | 32.632 | 0.130 | 1.906 | 0.146 | 59.51 |
| `(2.0, 1.0)` | 79.39 | 19.83 | 52.85 | 99.81 | 99.62 | 0.695 | 0.698 | 2.086 | 0.272 | 70.04 |
| `(2.0, 5.0)` | 80.50 | 30.66 | 70.12 | 99.92 | 99.28 | 0.207 | 0.891 | 2.124 | 0.283 | 73.34 |

**Key takeaway:** Even under complete waveform collapse ($\mu=0$, $\mathrm{nMSE}=9372.5$, $r=-0.002$) where neural attackers drop to $5.50\text{--}6.97\%$, `Cov-LDA` remains at $98.29\%$ (and $\ge 97.75\%$ across the entire grid).

### Step 2: Adaptive & Multi-Trial Attackers (3 Seeds)

3-seed audit on the canonical 106-subject split (`hash=de3f2769769548a4`), aggregated in `results/adaptive_attackers_canonical.json` (with per-seed records in `results/adaptive_units/`) and plotted in `figures/fig6_adaptive_attackers.pdf`. Preprocessing (`bp_8_30`, `pca32`) and filter-bank (`FB-Cov-LDA`) are fit on `tr` only. Multi-trial fusion ($K=10$) and `CovAvg-LDA` represent **oracle-linked session upper bounds** (assuming the adversary knows which test trials belong to the same session/subject). Values are `mean ± SD` across seeds `{42, 123, 456}`.

| Condition | Std EEGNet | `bp_8_30` EEGNet | $K=10$ EEGNet | $K=10$ Shallow | Std BP-LDA | $K=10$ BP-LDA | Std Cov-LDA | FB-Cov-LDA ($K=1$) | $K=10$ FB-Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EA Only** | 33.04 ± 8.65 | 74.04 ± 4.30 | 81.89 ± 7.57 | 99.40 ± 0.60 | 100.00 ± 0.00 | 100.00 ± 0.00 | 96.59 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| **EA + Multi-Adv** | 12.64 ± 4.05 | 37.88 ± 3.92 | 50.33 ± 10.14 | 88.44 ± 6.64 | 98.27 ± 2.17 | 100.00 ± 0.00 | 99.66 ± 0.15 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| **Matched Noise** | 3.35 ± 1.20 | 1.05 ± 0.42 | 12.75 ± 3.30 | 15.54 ± 1.52 | 85.43 ± 8.28 | 99.94 ± 0.11 | 7.75 ± 2.08 | 38.13 ± 15.08 | 93.57 ± 7.63 |
| **Noise (nMSE=4)** | — | — | — | — | 77.41 ± 0.58 | 99.95 ± 0.07 | 5.18 ± 0.32 | 22.36 ± 1.13 | 86.18 ± 1.43 |
| **Noise (nMSE=16)** | — | — | — | — | 8.48 ± 0.59 | 49.78 ± 0.76 | 1.35 ± 0.19 | 2.02 ± 0.55 | 5.02 ± 0.56 |

<!-- LEE2019_RESULTS_START -->
## Cross-Session Audit Results (`Lee2019_MI`, N = 54)

Two-session motor imagery dataset (`Lee2019_MI`, 54 subjects, 62 channels, 200 trials/subject; MI chance = 50.0%, ID chance = 1.85%). Mean ± SD across 3 seeds (each averaged over both transfer directions `S1→S2` and `S2→S1`).

### Summary (MI Utility vs. Worst-Case Identity Leakage)
| Condition | MI Within (%) | MI Cross (%) | Worst-Case ID Within (%) | Worst-Case ID Cross (%) |
| :--- | :---: | :---: | :---: | :---: |
| `raw` | 76.14 ± 0.84 | 74.42 ± 0.81 | 100.00 ± 0.00 | 72.20 ± 0.61 |
| `ea` | 78.04 ± 1.95 | 69.76 ± 1.41 | 99.82 ± 0.02 | 98.48 ± 0.18 |
| `ea_san` | 77.55 ± 0.45 | 66.73 ± 1.28 | 99.31 ± 0.11 | 71.90 ± 0.74 |
| `ea_noise` | 61.94 ± 1.42 | 58.93 ± 0.93 | 92.49 ± 0.67 | 30.62 ± 0.97 |

### Full Per-Attacker Breakdown (Within / Cross %)
| Condition | `mi_eegnet` | `id_eegnet` | `id_shallow` | `id_bp_lda` | `id_cov_lda` | `id_eegnet_8_30` | `id_cov_lda_8_30` | **Worst-Case ID** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` | 76.14 / 74.42 | 94.30 / 52.81 | 98.24 / 72.20 | 99.66 / 67.05 | 100.00 / 58.48 | 96.46 / 54.25 | 100.00 / 70.23 | **100.00 / 72.20** |
| `ea` | 78.04 / 69.76 | 73.72 / 22.40 | 95.65 / 31.06 | 99.81 / 94.68 | 90.07 / 92.68 | 85.08 / 20.93 | 99.80 / 98.48 | **99.82 / 98.48** |
| `ea_san` | 77.55 / 66.73 | 33.30 / 7.89 | 68.34 / 14.36 | 95.06 / 29.50 | 99.12 / 63.83 | 41.59 / 12.59 | 99.28 / 71.90 | **99.31 / 71.90** |
| `ea_noise` | 61.94 / 58.93 | 14.06 / 6.34 | 14.39 / 4.93 | 92.49 / 30.62 | 12.30 / 7.35 | 5.41 / 3.32 | 25.31 / 8.98 | **92.49 / 30.62** |
<!-- LEE2019_RESULTS_END -->

## Follow-up Work (Paper #2 — In Preparation)
An independent follow-up study moving from empirical auditing to **geometry-aware SPD manifold defenses** for EEG brainprint privacy is currently under development in a separate repository:
- **Repository:** [`eeg-riemannian-privacy`](https://github.com/mohammadfekri100-svg/eeg-riemannian-privacy)
