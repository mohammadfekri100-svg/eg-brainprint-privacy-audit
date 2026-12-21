#!/usr/bin/env python3
"""Step 2: Log-Euclidean Covariance Geometry & Cov-LDA Sanity Audit on held-out test split."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit


def load_sanitizer_class(nb_path: Path) -> None:
    nb = json.load(open(nb_path, encoding="utf-8"))
    target_src = None
    for cell in nb["cells"]:
        csrc = "".join(cell.get("source", []))
        if "class SignalSanitizer" in csrc and "def grad_reverse" in csrc:
            target_src = csrc
            break
    if target_src is None:
        raise RuntimeError(f"Could not find SignalSanitizer in {nb_path}")
    tree = ast.parse(target_src)
    snippets = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SignalSanitizer":
            seg = ast.get_source_segment(target_src, node)
            if seg:
                snippets.append(seg)
    ns = {"nn": nn, "F": F, "torch": torch}
    exec("\n\n".join(snippets), ns)
    globals()["SignalSanitizer"] = ns["SignalSanitizer"]


def load_cohort_106(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float32)
    y_mi = np.asarray(d["y_mi"], dtype=np.int64).reshape(-1)
    y_id = np.asarray(d["y_id"], dtype=np.int64).reshape(-1)
    if "subjects" in d and np.asarray(d["subjects"]).ndim == 1:
        uniq_map = np.asarray(d["subjects"]).reshape(-1)
        subj_1based = uniq_map[y_id] if (y_id.min() == 0 and y_id.max() < len(uniq_map) and uniq_map.min() == 1) else y_id
    else:
        subj_1based = y_id
    keep = ~np.isin(subj_1based, [88, 92, 100])
    X, y_mi, subj_1based = X[keep], y_mi[keep], subj_1based[keep]
    _, y_id_remap = np.unique(subj_1based, return_inverse=True)
    assert len(np.unique(y_id_remap)) == 106
    assert X.shape[0] in (4748, 4767)
    return X, y_mi, y_id_remap.astype(np.int64)


def make_paper_trial_split(y_id: np.ndarray, split_seed: int = 42):
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 / 3.0, random_state=split_seed)
    trval_idx, te_idx = next(s1.split(np.zeros(len(y_id)), y_id))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=split_seed)
    tr_rel, val_rel = next(s2.split(np.zeros(len(trval_idx)), y_id[trval_idx]))
    tr_idx, val_idx = trval_idx[tr_rel], trval_idx[val_rel]
    test_hash = hashlib.sha256(np.sort(te_idx).tobytes()).hexdigest()[:16]
    return tr_idx, val_idx, te_idx, test_hash


def compute_ea_matrices(X: np.ndarray, y_id: np.ndarray, train_idx: np.ndarray, eps: float = 1e-5) -> Dict[int, np.ndarray]:
    mats = {}
    X_tr = X[train_idx].astype(np.float64)
    y_tr = y_id[train_idx]
    for s in np.unique(y_id):
        Xs = X_tr[y_tr == s]
        R_bar = (np.einsum("nct,ndt->ncd", Xs, Xs) / max(Xs.shape[-1], 1)).mean(axis=0)
        eigvals, eigvecs = np.linalg.eigh(R_bar)
        eigvals = np.clip(eigvals, eps * max(float(eigvals.max()), 1e-12), None)
        mats[int(s)] = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return mats


def apply_ea_matrices(X: np.ndarray, y_id: np.ndarray, mats: Dict[int, np.ndarray]) -> np.ndarray:
    out = np.empty_like(X, dtype=np.float32)
    for s, inv_sqrt in mats.items():
        idx = np.where(y_id == s)[0]
        out[idx] = np.einsum("cd,ndt->nct", inv_sqrt, X[idx].astype(np.float64)).astype(np.float32)
    return out


def add_bandlimited_noise(X: np.ndarray, target_nmse: float, seed: int, fs: float = 160.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, C, T = X.shape
    noise = rng.standard_normal((N, C, T), dtype=np.float64)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    mask = (freqs >= 1.0) & (freqs <= 40.0)
    nf = np.fft.rfft(noise, axis=-1)
    nf[..., ~mask] = 0.0
    noise_bl = np.fft.irfft(nf, n=T, axis=-1)
    x_pow = np.sum(X.astype(np.float64) ** 2, axis=(1, 2), keepdims=True)
    n_pow = np.sum(noise_bl ** 2, axis=(1, 2), keepdims=True) + 1e-12
    scale = np.sqrt((target_nmse * x_pow) / n_pow)
    return (X.astype(np.float64) + scale * noise_bl).astype(np.float32)


def log_cov_vectors(X: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Exact Cov-LDA regularized covariance: C_i = XX^T/T + eps*(tr/C)*I, then upper-tri logm."""
    N, C, T = X.shape
    iu = np.triu_indices(C)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    vecs = np.empty((N, len(iu[0])), dtype=np.float32)
    eye = np.eye(C, dtype=np.float64)
    for i in range(N):
        xi = X[i].astype(np.float64)
        cov = (xi @ xi.T) / max(T, 1)
        tr_c = float(np.trace(cov)) / C
        cov = cov + (eps * max(tr_c, 1e-12)) * eye
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-12, None)
        logc = (eigvecs * np.log(eigvals)) @ eigvecs.T
        vecs[i] = (logc[iu] * w).astype(np.float32)
    return vecs


def geometry_metrics(Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray) -> Dict[str, float]:
    dists = pdist(Z_te, metric="euclidean")
    n = len(y_te)
    i_idx, j_idx = np.triu_indices(n, k=1)
    same = y_te[i_idx] == y_te[j_idx]
    intra = dists[same]
    inter = dists[~same]
    intra_mean = float(intra.mean())
    inter_mean = float(inter.mean())

    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(Z_tr, y_tr)
    cov_lda_acc = float(accuracy_score(y_te, lda.predict(Z_te)) * 100.0)

    return {
        "intra_mean": round(intra_mean, 4),
        "inter_mean": round(inter_mean, 4),
        "inter_intra_ratio": round(inter_mean / max(intra_mean, 1e-12), 4),
        "n_intra_pairs": int(same.sum()),
        "n_inter_pairs": int((~same).sum()),
        "cov_lda_acc": round(cov_lda_acc, 2),
    }


def apply_sanitizer(X: np.ndarray, ckpt_path: Path, expected_hash: str, device: torch.device) -> Tuple[np.ndarray, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("test_idx_hash") == expected_hash, (
        f"Hash mismatch for {ckpt_path.name}: {ckpt.get('test_idx_hash')} != {expected_hash}"
    )
    san = SignalSanitizer(X.shape[1]).to(device)
    san.load_state_dict(ckpt["sanitizer"])
    san.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            xb = torch.from_numpy(X[i : i + 128, None, :, :]).to(device)
            outs.append(san(xb).squeeze(1).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32), float(ckpt["test_nmse_per_trial"])


def summarize(rows: List[Dict[str, float]], deterministic: bool = False) -> Dict[str, float]:
    out = {}
    for k in ("intra_mean", "inter_mean", "inter_intra_ratio", "cov_lda_acc"):
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(vals.mean()), 4)
        out[f"{k}_sd"] = 0.0 if deterministic or len(vals) < 2 else round(float(vals.std(ddof=1)), 4)
    out["n_intra_pairs"] = rows[0]["n_intra_pairs"]
    out["n_inter_pairs"] = rows[0]["n_inter_pairs"]
    out["deterministic"] = deterministic
    return out


def plot_summary(summary: Dict[str, Dict], out_dir: Path) -> None:
    labels = [
        ("raw", "Raw\n(det.)"),
        ("ea_only", "EA Only\n(det.)"),
        ("ea_multiadv", "EA +\nMulti-Adv"),
        ("matched_noise", "Matched\nNoise"),
        ("noise_nmse4", "Noise\nnMSE=4"),
        ("noise_nmse16", "Noise\nnMSE=16"),
    ]
    x = np.arange(len(labels))
    ratios = [summary[k]["inter_intra_ratio_mean"] for k, _ in labels]
    ratio_sd = [summary[k]["inter_intra_ratio_sd"] for k, _ in labels]
    accs = [summary[k]["cov_lda_acc_mean"] for k, _ in labels]
    acc_sd = [summary[k]["cov_lda_acc_sd"] for k, _ in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860"]

    ax1.bar(x, ratios, yerr=ratio_sd, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x); ax1.set_xticklabels([lbl for _, lbl in labels], fontsize=9)
    ax1.set_ylabel("Inter / Intra Log-Euclidean Distance Ratio", fontsize=10)
    ax1.set_title("(a) Test-Split Covariance Separation", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, accs, yerr=acc_sd, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels([lbl for _, lbl in labels], fontsize=9)
    ax2.set_ylabel("Cov-LDA Test Accuracy (%)", fontsize=10)
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Scale-Invariant Cov-LDA Identification", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig5_cov_geometry.png", dpi=300)
    fig.savefig(out_dir / "fig5_cov_geometry.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--notebook", type=str, default="notebooks/privacy_preserving_bci_experiments.ipynb")
    parser.add_argument("--data-cache", type=str, default=os.environ.get("EEG_DATA_CACHE", "/content/drive/MyDrive/eegmmidb_mi.npz"))
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("PRETRAINED_CKPT_DIR", "/content/drive/MyDrive/eeg_privacy_workspace/shared_data/pretrained_sanitizers"))
    parser.add_argument("--out-json", type=str, default="results/cov_geometry_trial_test.json")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_sanitizer_class(Path(args.notebook))
    X_raw, _, y_id = load_cohort_106(Path(args.data_cache))
    tr_idx, _, te_idx, test_hash = make_paper_trial_split(y_id, split_seed=args.split_seed)
    print(f"[CHECK] N={len(X_raw)} (106 subj) | test={len(te_idx)} | test_hash={test_hash}")

    ea_mats = compute_ea_matrices(X_raw, y_id, tr_idx, eps=1e-5)
    X_ea = apply_ea_matrices(X_raw, y_id, ea_mats)

    y_tr, y_te = y_id[tr_idx], y_id[te_idx]
    results = {"meta": {"n_trials": int(len(X_raw)), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)), "test_idx_hash": test_hash, "seeds": args.seeds}, "per_seed": {}, "summary": {}}

    # 1. Deterministic baselines
    Z_raw_tr, Z_raw_te = log_cov_vectors(X_raw[tr_idx]), log_cov_vectors(X_raw[te_idx])
    raw_m = geometry_metrics(Z_raw_tr, y_tr, Z_raw_te, y_te)
    results["summary"]["raw"] = summarize([raw_m], deterministic=True)
    print(f"[RAW] ratio={raw_m['inter_intra_ratio']} | Cov-LDA={raw_m['cov_lda_acc']}%")

    Z_ea_tr, Z_ea_te = log_cov_vectors(X_ea[tr_idx]), log_cov_vectors(X_ea[te_idx])
    ea_m = geometry_metrics(Z_ea_tr, y_tr, Z_ea_te, y_te)
    results["summary"]["ea_only"] = summarize([ea_m], deterministic=True)
    print(f"[EA ] ratio={ea_m['inter_intra_ratio']} | Cov-LDA={ea_m['cov_lda_acc']}%")

    # 2. Multi-seed conditions
    san_rows, matched_rows, n4_rows, n16_rows = [], [], [], []
    ckpt_dir = Path(args.ckpt_dir)
    for seed in args.seeds:
        ckpt_path = ckpt_dir / f"sanitizer_trial_ea_multiadv_lam2_seed{seed}.pt"
        X_san_tr, nmse_s = apply_sanitizer(X_ea[tr_idx], ckpt_path, test_hash, device)
        X_san_te, _ = apply_sanitizer(X_ea[te_idx], ckpt_path, test_hash, device)
        m_san = geometry_metrics(log_cov_vectors(X_san_tr), y_tr, log_cov_vectors(X_san_te), y_te)
        m_san["test_nmse"] = nmse_s
        san_rows.append(m_san)
        print(f"[SAN seed={seed}] nMSE={nmse_s:.4f} | ratio={m_san['inter_intra_ratio']} | Cov-LDA={m_san['cov_lda_acc']}%")

        # Matched noise (independent draws for train and test)
        Xn_tr = add_bandlimited_noise(X_ea[tr_idx], nmse_s, seed=seed * 10 + 1)
        Xn_te = add_bandlimited_noise(X_ea[te_idx], nmse_s, seed=seed * 10 + 2)
        m_mat = geometry_metrics(log_cov_vectors(Xn_tr), y_tr, log_cov_vectors(Xn_te), y_te)
        m_mat["target_nmse"] = nmse_s
        matched_rows.append(m_mat)
        print(f"[MAT seed={seed}] nMSE={nmse_s:.4f} | ratio={m_mat['inter_intra_ratio']} | Cov-LDA={m_mat['cov_lda_acc']}%")

        # Fixed nMSE = 4 and 16
        for target, bucket, tag in [(4.0, n4_rows, "N4 "), (16.0, n16_rows, "N16")]:
            Xf_tr = add_bandlimited_noise(X_ea[tr_idx], target, seed=seed * 100 + int(target) * 2 + 1)
            Xf_te = add_bandlimited_noise(X_ea[te_idx], target, seed=seed * 100 + int(target) * 2 + 2)
            mf = geometry_metrics(log_cov_vectors(Xf_tr), y_tr, log_cov_vectors(Xf_te), y_te)
            bucket.append(mf)
            print(f"[{tag} seed={seed}] ratio={mf['inter_intra_ratio']} | Cov-LDA={mf['cov_lda_acc']}%")

        results["per_seed"][str(seed)] = {"ea_multiadv": m_san, "matched_noise": m_mat}

    results["summary"]["ea_multiadv"] = summarize(san_rows)
    results["summary"]["matched_noise"] = summarize(matched_rows)
    results["summary"]["noise_nmse4"] = summarize(n4_rows)
    results["summary"]["noise_nmse16"] = summarize(n16_rows)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_summary(results["summary"], Path(args.fig_dir))
    print(f"[OK] Saved {out_json} and figures/fig5_cov_geometry.(png|pdf)")


if __name__ == "__main__":
    main()
