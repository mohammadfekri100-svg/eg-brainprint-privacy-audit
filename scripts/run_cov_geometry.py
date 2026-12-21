#!/usr/bin/env python3
"""Step 2 (journal-extension): Log-Euclidean covariance geometry audit."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def resolve_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path, Path]:
    data_cache = Path(
        args.data_cache
        or os.environ.get("EEG_DATA_CACHE", "/content/drive/MyDrive/eeg_privacy_workspace/shared_data/eegmmidb_106_1-40Hz_v1")
    )
    ckpt_dir = Path(
        args.ckpt_dir
        or os.environ.get("PRETRAINED_CKPT_DIR", "/content/drive/MyDrive/eeg_privacy_workspace/shared_data/pretrained_sanitizers")
    )
    results_dir = Path(
        args.results_dir
        or os.environ.get("EXP_RESULTS_DIR", "results/cov_geometry")
    )
    figures_dir = Path(
        args.figures_dir
        or os.environ.get("EXP_FIGURES_DIR", "figures/cov_geometry")
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return data_cache, ckpt_dir, results_dir, figures_dir


def find_npz_dataset(data_cache: Path) -> Path:
    if data_cache.is_file() and data_cache.suffix == ".npz":
        return data_cache
    candidates = sorted(data_cache.rglob("*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No .npz dataset found under EEG_DATA_CACHE={data_cache}")
    for c in candidates:
        if "mi" in c.name.lower() or "eegmmidb" in c.name.lower():
            return c
    return candidates[0]


def load_dataset(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    x_key = next((k for k in ["X", "x", "signals", "epochs", "data"] if k in data), None)
    if x_key is None:
        raise KeyError(f"Could not infer X key in {npz_path}. Keys: {list(data.keys())}")
    X = np.asarray(data[x_key], dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D X, got {X.shape}")

    n_trials = X.shape[0]
    subj_candidates = ["y_id", "s", "subj", "y_subj", "subject_ids", "subj_ids", "groups", "subjects"]
    s_key = next(
        (k for k in subj_candidates if k in data and np.asarray(data[k]).reshape(-1).shape[0] == n_trials),
        None,
    )
    if s_key is None:
        shapes = {k: np.asarray(data[k]).shape for k in data.keys()}
        raise KeyError(f"No per-trial subject array of length {n_trials} found. Shapes: {shapes}")

    subjects = np.asarray(data[s_key]).reshape(-1)
    if "subjects" in data and np.asarray(data["subjects"]).ndim == 1:
        uniq_map = np.asarray(data["subjects"]).reshape(-1)
        if subjects.min() == 0 and subjects.max() < len(uniq_map) and uniq_map.min() == 1:
            subjects = uniq_map[subjects]

    excluded = np.array([88, 92, 100], dtype=subjects.dtype)
    keep_mask = ~np.isin(subjects, excluded)
    X, subjects = X[keep_mask], subjects[keep_mask]

    n_subj = len(np.unique(subjects))
    assert n_subj == 106, f"Expected 106 subjects after excluding {{88,92,100}}, got {n_subj}"
    assert X.shape[0] in (4748, 4767), f"Unexpected trial count after excluding {{88,92,100}}: {X.shape[0]}"
    return X, subjects


def apply_ea(X: np.ndarray, subjects: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    out = np.empty_like(X, dtype=np.float64)
    for s in np.unique(subjects):
        idx = np.where(subjects == s)[0]
        Xs = X[idx]
        covs = np.einsum("nct,ndt->ncd", Xs, Xs) / max(Xs.shape[-1], 1)
        eigvals, eigvecs = np.linalg.eigh(covs.mean(axis=0))
        eigvals = np.clip(eigvals, reg, None)
        inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
        out[idx] = np.einsum("cd,ndt->nct", inv_sqrt, Xs)
    return out


def band_limited_noise_matched(
    X_ref: np.ndarray,
    target_nmse: float,
    fs: float,
    f_low: float,
    f_high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_trials, n_ch, n_samples = X_ref.shape
    noise = rng.standard_normal((n_trials, n_ch, n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    spec = np.fft.rfft(noise, axis=-1)
    spec[:, :, ~mask] = 0.0
    noise = np.fft.irfft(spec, n=n_samples, axis=-1)
    ref_pow = np.sum(X_ref ** 2, axis=(1, 2), keepdims=True) + 1e-12
    noi_pow = np.sum(noise ** 2, axis=(1, 2), keepdims=True) + 1e-12
    return noise * np.sqrt(target_nmse * ref_pow / noi_pow)


def trial_covariances(X: np.ndarray, shrink: float = 1e-2) -> np.ndarray:
    n_trials, n_ch, n_samples = X.shape
    Xc = X - X.mean(axis=-1, keepdims=True)
    cov = np.einsum("nct,ndt->ncd", Xc, Xc) / max(n_samples - 1, 1)
    trace = np.trace(cov, axis1=1, axis2=2)[:, None, None] / n_ch
    eye = np.eye(n_ch, dtype=np.float64)[None, :, :]
    return (1.0 - shrink) * cov + shrink * np.maximum(trace, 1e-8) * eye


def matrix_log_spd(mats: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(mats)
    eigvals = np.clip(eigvals, floor, None)
    return np.einsum("mci,mi,mdi->mcd", eigvecs, np.log(eigvals), eigvecs)


def log_euclidean_distances(
    X: np.ndarray,
    subjects: np.ndarray,
    max_pairs_per_subject: int = 200,
    max_inter_pairs: int = 4000,
    rng: np.random.Generator | None = None,
) -> Dict[str, float]:
    if rng is None:
        rng = np.random.default_rng(0)
    logs = matrix_log_spd(trial_covariances(X))
    uniq_subjs = np.unique(subjects)
    subj_means, intra_dists = [], []
    for s in uniq_subjs:
        idx = np.where(subjects == s)[0]
        Ls = logs[idx]
        subj_means.append(Ls.mean(axis=0))
        m = len(idx)
        if m >= 2:
            pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
            if len(pairs) > max_pairs_per_subject:
                sel = rng.choice(len(pairs), size=max_pairs_per_subject, replace=False)
                pairs = [pairs[k] for k in sel]
            for i, j in pairs:
                intra_dists.append(float(np.linalg.norm(Ls[i] - Ls[j], ord="fro")))
    subj_means_arr = np.stack(subj_means, axis=0)
    n_subj = subj_means_arr.shape[0]
    all_pairs = [(i, j) for i in range(n_subj) for j in range(i + 1, n_subj)]
    if len(all_pairs) > max_inter_pairs:
        sel = rng.choice(len(all_pairs), size=max_inter_pairs, replace=False)
        all_pairs = [all_pairs[k] for k in sel]
    inter_dists = [float(np.linalg.norm(subj_means_arr[i] - subj_means_arr[j], ord="fro")) for i, j in all_pairs]
    intra_mean = float(np.mean(intra_dists)) if intra_dists else float("nan")
    inter_mean = float(np.mean(inter_dists)) if inter_dists else float("nan")
    return {
        "intra_mean": intra_mean,
        "intra_std": float(np.std(intra_dists, ddof=1)) if len(intra_dists) > 1 else 0.0,
        "inter_mean": inter_mean,
        "inter_std": float(np.std(inter_dists, ddof=1)) if len(inter_dists) > 1 else 0.0,
        "inter_intra_ratio": float(inter_mean / (intra_mean + 1e-12)) if intra_dists else float("nan"),
        "n_subjects": int(n_subj),
    }


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def plot_summary(records: List[dict], out_path: Path) -> None:
    conditions = ["raw", "ea_only", "ea_noise_nmse4", "ea_noise_nmse16"]
    labels = ["Raw", "EA Only", "EA + Noise\n(nMSE=4)", "EA + Noise\n(nMSE=16)"]
    intra_m, intra_s, inter_m, inter_s = [], [], [], []
    for c in conditions:
        vi = [r["conditions"][c]["intra_mean"] for r in records if c in r["conditions"]]
        vj = [r["conditions"][c]["inter_mean"] for r in records if c in r["conditions"]]
        intra_m.append(float(np.mean(vi)) if vi else 0.0)
        intra_s.append(float(np.std(vi, ddof=1)) if len(vi) > 1 else 0.0)
        inter_m.append(float(np.mean(vj)) if vj else 0.0)
        inter_s.append(float(np.std(vj, ddof=1)) if len(vj) > 1 else 0.0)
    x = np.arange(len(conditions))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=300)
    ax.bar(x - w / 2, intra_m, yerr=intra_s, width=w, capsize=3, label="Intra-subject Log-Euclidean dist")
    ax.bar(x + w / 2, inter_m, yerr=inter_s, width=w, capsize=3, label="Inter-subject Log-Euclidean dist")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Frobenius Log-Euclidean Distance")
    ax.set_title("Covariance Geometry Across Conditions (Multi-Seed Mean ± SD)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Log-Euclidean covariance geometry audit.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--fs", type=float, default=160.0)
    parser.add_argument("--f-low", type=float, default=1.0)
    parser.add_argument("--f-high", type=float, default=40.0)
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--data-cache", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, default="")
    parser.add_argument("--results-dir", type=str, default="")
    parser.add_argument("--figures-dir", type=str, default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_cache, ckpt_dir, results_dir, figures_dir = resolve_paths(args)
    npz_path = find_npz_dataset(data_cache)
    X, subjects = load_dataset(npz_path)
    if args.max_subjects > 0:
        keep = np.unique(subjects)[: args.max_subjects]
        mask = np.isin(subjects, keep)
        X, subjects = X[mask], subjects[mask]

    ckpt_files = sorted(list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.pth"))) if ckpt_dir.exists() else []
    X_ea = apply_ea(X, subjects)
    all_records: List[dict] = []

    for seed in args.seeds:
        out_json = results_dir / f"cov_geometry_seed{seed}.json"
        if out_json.exists() and not args.force:
            print(f"[SKIP] Seed {seed}: {out_json} already exists.")
            all_records.append(json.loads(out_json.read_text(encoding="utf-8")))
            continue
        t0 = time.time()
        rng = np.random.default_rng(seed)
        conds: Dict[str, dict] = {
            "raw": log_euclidean_distances(X, subjects, rng=rng),
            "ea_only": log_euclidean_distances(X_ea, subjects, rng=rng),
        }
        for nmse_target in (4.0, 16.0):
            noise = band_limited_noise_matched(X_ea, nmse_target, args.fs, args.f_low, args.f_high, rng)
            conds[f"ea_noise_nmse{int(nmse_target)}"] = log_euclidean_distances(X_ea + noise, subjects, rng=rng)
        payload = {
            "seed": int(seed),
            "dataset_file": str(npz_path),
            "pretrained_checkpoints_found": [p.name for p in ckpt_files],
            "elapsed_sec": round(time.time() - t0, 2),
            "conditions": conds,
        }
        write_json_atomic(out_json, payload)
        all_records.append(payload)
        print(f"[OK] Seed {seed} ({payload['elapsed_sec']}s) | ratio ea={conds['ea_only']['inter_intra_ratio']:.3f}")

    fig_path = figures_dir / "fig5_cov_geometry.png"
    plot_summary(all_records, fig_path)
    print(f"[OK] Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
