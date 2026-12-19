# Auditing Adversarial and Spatial Whitening Defenses Against EEG Brainprint Identification in Motor Imagery

**Status:** Phase 5 v2 unified 3-seed audit completed (`seeds = [42, 100, 2024]`, fixed stratified split `3,441 / 492 / 984`). Full JSON logs and summary tables are available in `results/`.

## Overview
Raw Motor Imagery (MI) EEG signals carry strong subject-specific biometric signatures (*brainprints*). This repository audits privacy-preserving EEG sanitization on **PhysioNet EEGMMIDB** (109 subjects, 64 channels, 160 Hz, 4,917 trials; chance identification level = 0.92%) across:

- **Spatial Whitening:** Per-subject Euclidean Alignment (EA), strictly fitted on training trials only to prevent test-set data leakage.
- **Adversarial Sanitization:** Residual spatio-temporal sanitizer (zero-initialized output layer, fidelity regularization $\mu = 0.1$, 10-epoch GRL ramp-up) trained with Gradient Reversal Layers (GRL) under a multi-adversary objective (**EEGNet + ShallowConvNet**).
- **Unified Cross-Architecture Post-hoc Auditing:** Fresh attackers trained from scratch on sanitized outputs across four attacker families:
  1. **EEGNet** (compact spatio-temporal CNN)
  2. **ShallowConvNet** (band-power-inspired CNN)
  3. **BP-LDA** (handcrafted log-band-power Shrinkage LDA across $\delta, \theta, \alpha, \beta, \gamma$)
  4. **Cov-LDA** (Riemannian log-Euclidean spatial covariance Shrinkage LDA)

## Unified 3-Seed Results — Phase 5 v2 (Test Set, Mean ± Std)

| Condition | $\lambda$ | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) | Cov-LDA ID (%) | Worst-Case ID (%) | nMSE | Output Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** | 0.0 | 74.22 ± 0.60 | 91.77 ± 1.30 | 92.92 ± 1.61 | 97.15 ± 0.00 | 100.00 ± 0.00 | **100.00 ± 0.00** | 0.000 ± 0.000 | 1.000 ± 0.000 |
| **EA Only** | 0.0 | 71.51 ± 2.62 | 64.84 ± 5.26 | 69.72 ± 6.30 | 99.70 ± 0.00 | 80.18 ± 0.00 | **99.70 ± 0.00** | 0.000 ± 0.000 | 1.001 ± 0.000 |
| **Multi-Adv (Raw)** | 2.0 | 66.36 ± 1.70 | 50.64 ± 1.61 | 74.36 ± 1.35 | 95.93 ± 0.33 | 100.00 ± 0.00 | **100.00 ± 0.00** | 4.104 ± 0.308 | 1.930 ± 0.054 |
| **EA + Multi-Adv** | 1.0 | 65.55 ± 2.03 | 18.22 ± 2.73 | 35.50 ± 6.15 | 95.97 ± 0.50 | 99.19 ± 0.22 | **99.19 ± 0.22** | 2.007 ± 0.069 | 1.625 ± 0.024 |
| **EA + Multi-Adv** | 2.0 | 58.91 ± 1.45 | 13.48 ± 1.37 | 28.39 ± 2.33 | 82.62 ± 2.96 | 98.14 ± 0.46 | **98.14 ± 0.46** | 4.882 ± 0.380 | 2.324 ± 0.089 |

## Run-Level Split Audit (Train/Val: Runs 4, 8 | Test: Run 12)

Run-level (within-session; cross-session generalization remains untested) split: `2769` train, `396` val (runs 4 & 8), `1583` test (run 12), `106` subjects (excluded 128 Hz subjects `[88, 92, 100]`; chance: `0.94%`). Reported as mean ± sample std (`ddof=1`) across 3 seeds (`[42, 123, 456]`; deterministic classical attackers have 0.00 std on Raw/EA):

| Condition | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) | Cov-LDA ID (%) | Worst-Case ID (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** | 80.94 ± 0.63 | 64.45 ± 5.22 | 86.73 ± 1.10 | 97.98 ± 0.00 | 100.00 ± 0.00 | **100.00 ± 0.00** |
| **EA Only** | 79.07 ± 1.11 | 31.52 ± 6.35 | 71.74 ± 3.89 | 98.99 ± 0.00 | 98.42 ± 0.00 | **98.99 ± 0.00** |
| **EA + Multi-Adv (λ=2.0)** | 79.32 ± 0.58 | 12.95 ± 6.20 | 28.72 ± 4.03 | 89.89 ± 2.34 | 98.67 ± 0.26 | **98.67 ± 0.26** |
## Covariance Rebound Audit (Log-Euclidean Dispersion)

To quantitatively verify why Cov-LDA rebounds after neural adversarial sanitization, we measure per-subject mean covariance deviation from identity ($\|R_s - I\|_F / \sqrt{C}$), scale-normalized deviation, off-diagonal energy, and the Log-Euclidean between/within-subject dispersion ratio:

| Condition (Split) | $\|R_s - I\|_F / \sqrt{C}$ | Scale-Norm $\|\tilde{R}_s - I\|_F / \sqrt{C}$ | Off-Diag | Between | Within | Between/Within |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw [train]** | 4.839 ± 0.558 | 4.839 ± 0.558 | 4.839 | 1.270 | 0.651 | **1.949** |
| **Raw [test]** | 4.842 ± 0.545 | 4.842 ± 0.545 | 4.842 | 1.281 | 0.623 | **2.057** |
| **EA only [train]** | 0.004 ± 0.003 | 0.003 ± 0.003 | 0.002 | 0.174 | 0.746 | **0.234** |
| **EA only [test]** | 0.328 ± 0.230 | 0.307 ± 0.189 | 0.270 | 0.323 | 0.712 | **0.453** |
| **EA+Multi-Adv l=2 [train]** | 4.527 ± 0.973 | 1.089 ± 0.206 | 1.068 | 0.164 | 0.596 | **0.275** |
| **EA+Multi-Adv l=2 [test]** | 5.146 ± 2.799 | 1.161 ± 0.357 | 1.138 | 0.251 | 0.571 | **0.439** |

## Visual Summary

### 1. Cross-Architecture Evaluation Gap (Run-Level, 3 Seeds)
![Cross-Architecture Evaluation Gap](figures/fig1_runlevel_evaluation_gap.png)

### 2. Split-Dependent MI Cost vs. Split-Invariant Worst-Case ID
![Split Dependence](figures/fig2_split_dependence_mi_privacy.png)

### 3. Spatial Covariance Audit (Single Seed, seed=42)
![Covariance Audit](figures/fig3_covariance_audit.png)

## Key Findings & Limitations
- **Near-Ceiling Biometric Leakage in Raw EEG:** Unsanitized signals yield 100.00% subject identification under Cov-LDA and 97.15% under BP-LDA (~108× above the 0.92% chance level), alongside 74.22% MI utility.
- **EA's Covariance Reduction Is Split-Dependent:** Standalone EA lowers Cov-LDA from 100.00% to 80.18% under the trial-level split, yet slightly increases BP-LDA leakage to 99.70%. Under the stricter run-level (within-session) split (Train: runs 4, 8; Test: run 12), this covariance reduction disappears (EA Cov-LDA: 98.74%, BP-LDA: 99.05%), showing that per-subject whitening fitted on training runs does not fully generalize across inter-run covariance shifts.
- **Covariance Rebound Under Neural Adversarial Sanitization:** Combining EA with multi-adversarial GRL ($\lambda = 2.0$) strongly suppresses neural attackers (EEGNet: 13.48%, ShallowConvNet: 28.39%), yet Cov-LDA rebounds from 80.18% back to **99.19%** ($\lambda = 1.0$) and **98.14%** ($\lambda = 2.0$). A single-seed (`seed=42`) covariance audit shows that the sanitizer degrades EA's spatial whitening (test off-diagonal energy rises ~4.2×, from 0.270 to 1.138), while isotropic Log-Euclidean between/within dispersion remains unchanged (0.453 vs. 0.439)—leaving the exact discriminative mechanism exploited by Cov-LDA an open question.
- **Severe Utility–Fidelity Cost Without Worst-Case Privacy:** At $\lambda = 2.0$, worst-case identification remains at 98.14% despite a 15.31 percentage-point drop in MI accuracy (74.22% → 58.91%) and substantial waveform distortion ($\text{nMSE} = 4.882$, $\text{std} = 2.324$).
- **Scope & Limitations:** Results use a fixed stratified trial-level split across training seeds; evaluating run-level / cross-session splits and incorporating differentiable covariance-level adversaries remain key directions for future work.

## Repository Structure

> **Note on Result Files:** Only **Phase 5 v2** (`phase5_v2_multiseed_unified.json` / `phase5_v2_summary.txt`) and the supplementary **Run-Level Split Audit** (`run_level_split_audit.json`) form the basis of the paper. Earlier files in `results/` (`phase1`–`phase4`, including `phase3p5_ea.json` and `phase4_multi_adv.json`) are exploratory runs generated under earlier splits and configurations.

- `notebooks/`: Google Colab experimental pipeline.
- `results/`: JSON logs (`phase5_v2_multiseed_unified.json`), summary tables (`phase5_v2_summary.txt`), and evaluation plots (raw `.npz` cache and `.pt` checkpoints are excluded via `.gitignore`).
- `requirements.txt`: Python dependencies.

## Authors
- **Mohammad Reza Fekri** — Department of Sports Engineering, Faculty of Engineering Sciences, University of Tehran.
- **Monire SadrBazaz** — Department of Computer Engineering (Artificial Intelligence), Tarbiat Modares University.