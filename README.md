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

* **Key Finding:** At the exact same `nMSE` distortion budget, unstructured band-limited Gaussian noise strictly dominates `EA + Multi-Adv (λ=2.0)` on both MI utility and all four attackers, confirming that the neural sanitizer's `Cov-LDA` rebound (`99.77%` vs `5.69%`) is consistent with structured spatial distortion. Even under this noise, spectral `BP-LDA` still recovers **76.76 ± 12.02%** subject identity.

## Audit Notes: nMSE & Reproducibility
- **nMSE:** Per-trial $\|\tilde{x}_i - x_i\|_F^2 / \|x_i\|_F^2$; values $>1$ reflect high distortion budgets and should be read alongside $R^2$/PSD checks and `Cov-LDA`.
- **GRL & Attackers:** See `scripts/run_noise_control.py` and the reference notebook for GRL placement, EA fitting, and post-hoc attacker training.
- **Pearson fidelity reference (`results/pearson_fidelity.json`):** Theoretical r = 1/sqrt(1+nMSE) for {0.25, 1, 4, 16} -> {0.8944, 0.7071, 0.4472, 0.2425} (labeled theoretical, not empirical X_san).
