# Auditing Adversarial and Spatial Whitening Defenses Against EEG Brainprint Identification

Official repository for the empirical evaluation of privacy-preserving Electroencephalography (EEG) sanitization in Motor Imagery (MI) Brain-Computer Interfaces (BCIs), submitted to the **14th Iranian Conference on Bioinformatics (ICB14)**.

## Overview
Raw EEG signals contain strong subject-specific biometric signatures (*brainprints*). This project systematically audits:
- **Spatial Whitening:** Per-subject Euclidean Alignment (EA).
- **Adversarial Sanitization:** Lightweight residual spatio-temporal sanitizer trained with Gradient Reversal Layers (GRL) under single- and multi-adversary objectives.
- **Post-hoc Cross-Architecture Auditing:** Fresh attackers trained from scratch across three distinct model families: `EEGNet`, `ShallowConvNet`, and handcrafted log-band-power Shrinkage `LDA` (`BP-LDA`).

## Dataset
- **PhysioNet EEGMMIDB** (109 subjects, 64 channels, 160 Hz, Motor Imagery tasks).
- Raw `.npz` cache and `.pt` model checkpoints are excluded from Git tracking via `.gitignore`.

## Key Results (Test Set)

| Condition | MI Utility (%) | EEGNet ID (%) | ShallowConvNet ID (%) | BP-LDA ID (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Baseline** | 78.18 | 97.43 | 96.88 | 97.15 |
| **EA Only** | 73.71 | 76.96 | 93.22 | 99.86 |
| **Multi-Adv GRL (Raw, $\lambda=2.0$)** | 66.80 | 59.89 | 88.89 | 94.58 |
| **EA + Multi-Adv GRL ($\lambda=1.0$)** | **65.45** | **18.97** | **63.55** | **87.53** |

## Repository Structure
- `notebooks/`: Full Google Colab experimental pipeline (Phases 0–4).
- `results/`: JSON logs and evaluation figures.
- `requirements.txt`: Python dependencies.

## Author
**Mohammad Reza Fekri** — Department of Sports Engineering, University of Tehran.
