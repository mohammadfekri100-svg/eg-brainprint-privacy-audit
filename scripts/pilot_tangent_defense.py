#!/usr/bin/env python3
"""
Pilot Go/No-Go test for Paper #2 (Angle A):
Non-neural Tangent-Space Identity-Subspace Projection on EEGMMIDB.
Evaluates MI (Log-Cov LDA), Cov-LDA (ID), and FB-Cov-LDA (ID) on reconstructed signals.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import journal_core as jc  # noqa: E402


def spd_log_and_cov(X: np.ndarray, eps: float = 1e-4):
    """Return regularized SPD covariances C and vectorized Log-Euclidean tangent vectors."""
    N, C, T = X.shape
    iu = np.triu_indices(C)
    w = np.ones(len(iu[0]), dtype=np.float64)
    w[iu[0] != iu[1]] = np.sqrt(2.0)

    covs = np.empty((N, C, C), dtype=np.float64)
    vecs = np.empty((N, len(iu[0])), dtype=np.float64)
    eye = np.eye(C, dtype=np.float64)

    for i in range(N):
        Xi = X[i].astype(np.float64)
        Xi = Xi - Xi.mean(axis=1, keepdims=True)
        Ci = (Xi @ Xi.T) / max(T - 1, 1)
        tr = np.trace(Ci) / C
        Ci = (1.0 - eps) * Ci + eps * max(tr, 1e-8) * eye
        vals, Q = eigh(Ci)
        vals = np.clip(vals, 1e-10, None)
        logC = (Q * np.log(vals)) @ Q.T
        covs[i] = Ci
        vecs[i] = logC[iu] * w
    return covs, vecs


def unvec_sym(vecs: np.ndarray, C: int) -> np.ndarray:
    """Inverse of upper-triangle sqrt(2) vectorization."""
    N = vecs.shape[0]
    iu = np.triu_indices(C)
    w = np.ones(len(iu[0]), dtype=np.float64)
    w[iu[0] != iu[1]] = np.sqrt(2.0)
    mats = np.zeros((N, C, C), dtype=np.float64)
    scaled = vecs / w
    mats[:, iu[0], iu[1]] = scaled
    mats[:, iu[1], iu[0]] = scaled
    return mats


def reconstruct_signals_from_tangent(X: np.ndarray, C_orig: np.ndarray, Z_new: np.ndarray) -> np.ndarray:
    """Map modified tangent vectors back to SPD and color time-domain EEG: X_new = C_new^{1/2} C_orig^{-1/2} X."""
    N, C, _ = X.shape
    S_new = unvec_sym(Z_new, C)
    X_out = np.empty_like(X, dtype=np.float32)

    for i in range(N):
        v_o, Q_o = eigh(C_orig[i])
        v_o = np.clip(v_o, 1e-10, None)
        inv_sqrt_o = (Q_o * (1.0 / np.sqrt(v_o))) @ Q_o.T

        v_n, Q_n = eigh(S_new[i])
        v_n = np.clip(v_n, -20.0, 20.0)
        sqrt_n = (Q_n * np.exp(0.5 * v_n)) @ Q_n.T

        M = sqrt_n @ inv_sqrt_o
        X_out[i] = (M @ X[i].astype(np.float64)).astype(np.float32)
    return X_out


def fit_identity_subspace(Z_tr: np.ndarray, y_id_tr: np.ndarray, y_mi_tr: np.ndarray,
                          pca_dim: int, rank_r: int, protect_mi: bool = True):
    """Fit PCA + top-r between-subject scatter directions, optionally orthogonalized against MI mean-diff."""
    mean_z = Z_tr.mean(axis=0, keepdims=True)
    Zc = Z_tr - mean_z

    pca_dim = min(pca_dim, Zc.shape[0] - 1, Zc.shape[1])
    pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=42)
    Zp = pca.fit_transform(Zc)

    # Between-subject scatter in PCA space
    classes = np.unique(y_id_tr)
    mu_all = Zp.mean(axis=0, keepdims=True)
    Sb = np.zeros((pca_dim, pca_dim), dtype=np.float64)
    for c in classes:
        idx = (y_id_tr == c)
        n_c = idx.sum()
        if n_c > 0:
            diff = Zp[idx].mean(axis=0, keepdims=True) - mu_all
            Sb += n_c * (diff.T @ diff)

    vals, vecs = eigh(Sb)
    order = np.argsort(vals)[::-1]
    U_id = vecs[:, order[:rank_r]]  # (pca_dim, r)

    if protect_mi:
        mi_classes = np.unique(y_mi_tr)
        if len(mi_classes) == 2:
            w_mi = Zp[y_mi_tr == mi_classes[1]].mean(axis=0) - Zp[y_mi_tr == mi_classes[0]].mean(axis=0)
            norm_w = np.linalg.norm(w_mi)
            if norm_w > 1e-12:
                w_mi = w_mi / norm_w
                # Remove component along w_mi from U_id and re-orthonormalize
                U_id = U_id - np.outer(w_mi, w_mi @ U_id)
                U_id, _ = np.linalg.qr(U_id)

    # Lift basis back to original tangent space: V = pca.components_.T @ U_id
    V = pca.components_.T @ U_id  # (d, r)
    return mean_z, V


def extract_fb_log_cov(X: np.ndarray, fs: float = 160.0,
                       bands=((8, 12), (12, 16), (16, 22), (22, 30))) -> np.ndarray:
    """Filter-bank Log-Covariance features (4 sub-bands in 8-30 Hz)."""
    feats = []
    for lo, hi in bands:
        sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        Xf = sosfiltfilt(sos, X.astype(np.float64), axis=-1).astype(np.float32)
        feats.append(jc.extract_log_cov(Xf))
    return np.concatenate(feats, axis=1)


def evaluate_all(X_tr: np.ndarray, X_te: np.ndarray, y_mi_tr, y_mi_te, y_id_tr, y_id_te, fs: float):
    f_tr = jc.extract_log_cov(X_tr)
    f_te = jc.extract_log_cov(X_te)
    mi_acc = jc.eval_lda(f_tr, y_mi_tr, f_te, y_mi_te)
    cov_id = jc.eval_lda(f_tr, y_id_tr, f_te, y_id_te)

    fb_tr = extract_fb_log_cov(X_tr, fs=fs)
    fb_te = extract_fb_log_cov(X_te, fs=fs)
    fb_id = jc.eval_lda(fb_tr, y_id_tr, fb_te, y_id_te)
    return {"mi_logcov_lda": float(mi_acc), "id_cov_lda": float(cov_id), "id_fbcov_lda": float(fb_id)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", required=True, help="Path to runlevel_cache.npz")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64, 96])
    ap.add_argument("--fs", type=float, default=160.0)
    ap.add_argument("--out-json", default="results/pilot_tangent_defense.json")
    args = ap.parse_args()

    Xs_base, Y_MI, Y_ID, n_id, _, _ = jc.load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    X_tr_raw, X_te_raw = Xs_base["tr"], Xs_base["te"]
    y_mi_tr, y_mi_te = Y_MI["tr"], Y_MI["te"]
    y_id_tr, y_id_te = Y_ID["tr"], Y_ID["te"]

    results = []

    print("[1/3] Evaluating Raw baseline...")
    res_raw = evaluate_all(X_tr_raw, X_te_raw, y_mi_tr, y_mi_te, y_id_tr, y_id_te, args.fs)
    results.append({"method": "Raw", **res_raw})
    print("  Raw:", res_raw)

    print("[2/3] Evaluating EA baseline...")
    Xs_ea = {"tr": X_tr_raw.copy(), "te": X_te_raw.copy()}
    jc.ea_inplace(Xs_ea, Y_ID)
    res_ea = evaluate_all(Xs_ea["tr"], Xs_ea["te"], y_mi_tr, y_mi_te, y_id_tr, y_id_te, args.fs)
    results.append({"method": "EA", **res_ea})
    print("  EA:", res_ea)

    print("[3/3] Computing SPD tangent vectors on Raw...")
    C_tr, Z_tr = spd_log_and_cov(X_tr_raw)
    C_te, Z_te = spd_log_and_cov(X_te_raw)

    for protect_mi in [False, True]:
        tag = "MIprot" if protect_mi else "Plain"
        for r in args.ranks:
            mean_z, V = fit_identity_subspace(Z_tr, y_id_tr, y_mi_tr, args.pca_dim, r, protect_mi=protect_mi)
            Z_tr_p = Z_tr - ((Z_tr - mean_z) @ V) @ V.T
            Z_te_p = Z_te - ((Z_te - mean_z) @ V) @ V.T

            X_tr_p = reconstruct_signals_from_tangent(X_tr_raw, C_tr, Z_tr_p)
            X_te_p = reconstruct_signals_from_tangent(X_te_raw, C_te, Z_te_p)

            res = evaluate_all(X_tr_p, X_te_p, y_mi_tr, y_mi_te, y_id_tr, y_id_te, args.fs)
            row = {"method": f"TanProj-{tag}-r{r}", "rank": r, "protect_mi": protect_mi, **res}
            results.append(row)
            print(f"  {row['method']}: MI={res['mi_logcov_lda']:.4f} | Cov-LDA={res['id_cov_lda']:.4f} | FB-Cov-LDA={res['id_fbcov_lda']:.4f}")

    out_path = REPO_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved pilot results to: {out_path}")


if __name__ == "__main__":
    main()
