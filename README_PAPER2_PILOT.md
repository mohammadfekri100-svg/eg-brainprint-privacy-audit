# Paper #2 Pilot — SPD Tangent-Space Defense (Angle A, Go/No-Go)

## Boundary with Paper #1 (BSPC)
- Tag `v1.0-bspc-submission` is untouched.
- This pilot tests whether non-neural low-rank identity-subspace removal in the Log-Euclidean tangent space lowers second-order leakage (`Cov-LDA`, `FB-Cov-LDA`) while preserving MI (`Log-Cov LDA`).

## Pilot Results (`runlevel_cache.npz`, `split_seed=42`, `pca_dim=256`)

| Method | MI (Log-Cov LDA) | Cov-LDA (ID) | FB-Cov-LDA (ID) |
| :--- | :---: | :---: | :---: |
| **Raw** | 61.34% | 100.00% | 100.00% |
| **EA** | 66.52% | 96.59% | 100.00% |
| TanProj-Plain-r16 | 56.79% | 100.00% | 100.00% |
| TanProj-Plain-r32 | 56.85% | 100.00% | 100.00% |
| TanProj-Plain-r64 | 56.41% | 100.00% | 100.00% |
| TanProj-Plain-r96 | 57.11% | 100.00% | 100.00% |
| TanProj-MIprot-r16 | 54.39% | 100.00% | 100.00% |
| TanProj-MIprot-r32 | 54.58% | 100.00% | 100.00% |
| TanProj-MIprot-r64 | 55.09% | 100.00% | 100.00% |

*(Note: Colab runtime disconnected before `TanProj-MIprot-r96`; verdict is unaffected.)*

## Verdict: No-Go for Low-Rank Removal on Raw
1. Removing `r <= 96` directions from a `d = 2080` tangent space leaves >1980 dimensions intact, so `Cov-LDA` and `FB-Cov-LDA` stay saturated at `100.00%`.
2. MI degrades (`61.34% -> ~54.4–57.1%`), whereas `EA` improves MI to `66.52%` and slightly reduces `Cov-LDA` to `96.59%`.
3. **Next Direction:** Invert the formulation—keep a small task-informative subspace and shrink the complementary subspace toward the Fréchet mean across frequency bands (Task-Preserving Geodesic Shrinkage).
