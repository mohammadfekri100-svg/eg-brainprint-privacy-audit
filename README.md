# Auditing Adversarial and Spatial Whitening Defenses Against EEG Brainprint Identification

> **Status:** Preliminary results (single-seed, `seed=42`). Multi-seed evaluation (3+ seeds), unified baseline re-evaluation, and additional spectral/covariance attackers are currently in progress.

## Overview
Raw EEG signals contain strong subject-specific biometric signatures (*brainprints*). This repository audits privacy-preserving EEG sanitization for Motor Imagery (MI) Brain-Computer Interfaces (BCIs) on **PhysioNet EEGMMIDB** (109 subjects, 64 channels, 160 Hz) across:
- **Spatial Whitening:** Per-subject Euclidean Alignment (EA).
- **Adversarial Sanitization:** Residual spatio-temporal sanitizer trained with Gradient Reversal Layers (GRL) under single- and multi-adversary (`EEGNet` + `ShallowConvNet`) objectives.
- **Cross-Architecture Post-hoc Auditing:** Fresh attackers trained from scratch: `EEGNet`, `ShallowConvNet`, and handcrafted log-band-power Shrinkage `LDA` (`BP-LDA`).

## Preliminary Results — Phase 4 (Test Set, Single Seed)

| Condition | $\lambda$ | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) | Worst-Case ID (%) | Fidelity MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Baseline** | — | 78.18 | 97.43 | 96.88 | 97.15 | 97.43 | — |
| **EA Only** | — | 73.71 | 76.96 | 93.22 | **99.86** | 99.86 | — |
| **Multi-Adv (Raw)** | 0.5 | 76.96 | 79.00 | 96.48 | 98.51 | 98.51 | 1.3813 |
| **Multi-Adv (Raw)** | 1.0 | 74.66 | 68.16 | 94.58 | 96.88 | 96.88 | 2.4516 |
| **Multi-Adv (Raw)** | 2.0 | 66.80 | 59.89 | 88.89 | 94.58 | 94.58 | 4.4283 |
| **EA + Multi-Adv** | 0.5 | 68.43 | 17.21 | 77.10 | 97.02 | 97.02 | 1.7186 |
| **EA + Multi-Adv** | 1.0 | 65.45 | 18.97 | 63.55 | 87.53 | 87.53 | 3.5933 |
| **EA + Multi-Adv** | 2.0 | 63.96 | 12.47 | 46.61 | 67.34 | 67.34 | 6.8498 |

### Key Preliminary Observations & Limitations
- **Substantial Utility–Privacy Trade-off:** Under the strongest setting (`EA + Multi-Adv`, $\lambda=2.0$), worst-case attacker accuracy drops from 97.43% to 67.34% (still ~73× above the 0.92% chance level), at the cost of a ~14.2 percentage-point drop in MI accuracy relative to Raw (78.18% → 63.96%) and severe signal distortion (`MSE = 6.85` on unit-variance EA signals).
- **EA Amplifies Linear Spectral Leakage:** Applying EA alone *increased* `BP-LDA` identification accuracy from 97.15% to 99.86%, indicating that spatial whitening can make relative band-power identity cues more salient to linear spectral classifiers.
- **Ongoing Methodological Fixes:**
  1. Multi-seed runs (≥ 3 seeds) to quantify variance.
  2. Unified baseline re-evaluation using the exact same `eval_posthoc_nn` protocol.
  3. Adding a covariance-based attacker (e.g., Riemannian Tangent Space / Covariance LDA).
  4. Addressing potential temporal/recording-session leakage from random trial-level splitting (evaluating run-level splits).

## Repository Structure
- `notebooks/`: Google Colab experimental pipeline.
- `results/`: JSON logs and evaluation plots (raw `.npz` cache and `.pt` checkpoints are excluded via `.gitignore`).
- `requirements.txt`: Python dependencies.

## Author
**Mohammad Reza Fekri** — Department of Sports Engineering, University of Tehran.
