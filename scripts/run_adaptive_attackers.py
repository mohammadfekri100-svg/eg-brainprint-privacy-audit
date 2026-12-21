#!/usr/bin/env python3
"""Step 2: Adaptive, denoising, filter-bank, and multi-trial session attackers.

Reuses cached canonical 3-seed ResidualSanitizer checkpoints from Step 1 (no retraining
of sanitizers) and runs all adaptive evaluations strictly with train-only fitting and
atomic per-seed auto-resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from journal_core import (
    FS,
    N_CH,
    N_T,
    EEGNet,
    ShallowConvNet,
    atomic_write_json,
    distortion_metrics,
    ea_inplace,
    eval_lda,
    extract_bp,
    extract_log_cov,
    load_runlevel_trial_split,
    set_seed,
    summarize_rows,
    train_or_load_sanitizer,
)
from noise_control_ea import match_noise_nmse

FB_BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 40.0)]
K_LIST = (1, 3, 5, 10)
COVAVG_K = (3, 5)


def bandpass_sos(X: np.ndarray, lo: float, hi: float, fs: float = FS, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    out = sosfiltfilt(sos, X.astype(np.float64, copy=False), axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


def standardize_by_train(Xs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    mu = Xs["tr"].mean(axis=(0, 2), keepdims=True)
    sd = Xs["tr"].std(axis=(0, 2), keepdims=True) + 1e-6
    return {k: np.ascontiguousarray((v - mu) / sd, dtype=np.float32) for k, v in Xs.items()}


def apply_bp_8_30_recal(Xs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    filt = {k: bandpass_sos(v, 8.0, 30.0, fs=FS) for k, v in Xs.items()}
    return standardize_by_train(filt)


def apply_spatial_pca(Xs: Dict[str, np.ndarray], k_comp: int = 32) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Fit global spatial PCA strictly on tr; return (subspace_k_ch, reconstructed_64_ch)."""
    Xtr = Xs["tr"].astype(np.float64)
    C_tr = np.einsum("nct,ndt->cd", Xtr, Xtr) / (Xtr.shape[0] * Xtr.shape[2])
    ev, U = np.linalg.eigh(C_tr)
    Uk = U[:, -k_comp:]  # (C, k)
    P = Uk @ Uk.T        # (C, C)
    sub = {k: np.ascontiguousarray(np.einsum("ck,nct->nkt", Uk, v.astype(np.float64)), dtype=np.float32) for k, v in Xs.items()}
    rec = {k: np.ascontiguousarray(np.einsum("cd,ndt->nct", P, v.astype(np.float64)), dtype=np.float32) for k, v in Xs.items()}
    return sub, standardize_by_train(rec)


def lda_log_proba(ftr: np.ndarray, ytr: np.ndarray, fte: np.ndarray, yte: np.ndarray) -> Tuple[float, np.ndarray]:
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(ftr)
    Xte_s = sc.transform(fte)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr_s, ytr)
    lp = clf.predict_log_proba(Xte_s)
    acc = float((clf.classes_[np.argmax(lp, axis=1)] == yte).mean() * 100.0)
    return acc, lp.astype(np.float64)


def fb_cov_lda_log_proba(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray) -> Tuple[float, np.ndarray]:
    """Filter-bank log-Euclidean Cov-LDA across 5 canonical EEG bands (train-only scalers/LDAs)."""
    sum_lp = None
    for lo, hi in FB_BANDS:
        ftr = extract_log_cov(bandpass_sos(Xtr, lo, hi, fs=FS))
        fte = extract_log_cov(bandpass_sos(Xte, lo, hi, fs=FS))
        _, lp = lda_log_proba(ftr, ytr, fte, yte)
        sum_lp = lp if sum_lp is None else (sum_lp + lp)
    acc = float((np.argmax(sum_lp, axis=1) == yte).mean() * 100.0)
    return acc, sum_lp


def eval_posthoc_nn_probs(
    cls, Xtr, ytr, Xv, yv, Xt, yt, n_cls: int, seed: int, device: torch.device, epochs: int = 45, lr: float = 1e-3, bs: int = 64
) -> Tuple[float, np.ndarray]:
    set_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=bs, shuffle=True)
    vx, vy = torch.from_numpy(Xv).to(device), torch.from_numpy(yv).to(device)
    tx, ty = torch.from_numpy(Xt).to(device), torch.from_numpy(yt).to(device)
    model = cls(N_CH, N_T, n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def acc(x, y):
        c = 0
        with torch.no_grad():
            for i in range(0, len(x), 256):
                c += (model(x[i : i + 256]).argmax(1) == y[i : i + 256]).sum().item()
        return c / len(x)

    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        sched.step()
        model.eval()
        v = acc(vx, vy)
        if v > best:
            best, state = v, {k: t.cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict({k: t.to(device) for k, t in state.items()})
    model.eval()
    lps = []
    with torch.no_grad():
        for i in range(0, len(tx), 256):
            lps.append(F.log_softmax(model(tx[i : i + 256]), dim=1).cpu().numpy())
    lp = np.concatenate(lps, axis=0).astype(np.float64)
    r = float((np.argmax(lp, axis=1) == yt).mean() * 100.0)
    del model, opt, sched, vx, vy, tx, ty, loader, state
    torch.cuda.empty_cache()
    gc.collect()
    return r, lp


def eval_multitrial_fusion(
    log_proba: np.ndarray, y_te: np.ndarray, k_list: Tuple[int, ...] = K_LIST, n_draws: int = 50, rng_seed: int = 12345
) -> Dict[str, float]:
    """Within-subject K-trial log-probability fusion on held-out test split (no replacement)."""
    rng = np.random.default_rng(rng_seed)
    classes = np.unique(y_te)
    by_cls = {int(c): np.where(y_te == c)[0] for c in classes}
    out = {}
    for K in k_list:
        if K == 1:
            out["K1"] = round(float((np.argmax(log_proba, axis=1) == y_te).mean() * 100.0), 2)
            continue
        correct, total = 0, 0
        for c, idx in by_cls.items():
            keff = min(K, len(idx))
            for _ in range(n_draws):
                pick = rng.choice(idx, size=keff, replace=False)
                pred = int(np.argmax(log_proba[pick].sum(axis=0)))
                correct += int(pred == c)
                total += 1
        out[f"K{K}"] = round(100.0 * correct / max(total, 1), 2)
    return out


def eval_covavg_lda(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, k_list: Tuple[int, ...] = COVAVG_K,
    eps: float = 1e-5, n_tr_draws: int = 30, n_te_draws: int = 50, rng_seed: int = 777
) -> Dict[str, float]:
    """Average K single-trial sample covariances before matrix log (matched train/test K-tuples)."""
    C, T = Xtr.shape[1], Xtr.shape[2]
    iu = np.triu_indices(C)
    off = iu[0] != iu[1]
    eye = np.eye(C, dtype=np.float64)
    rt2 = float(np.sqrt(2.0))

    def trial_covs(X: np.ndarray) -> np.ndarray:
        covs = np.empty((len(X), C, C), dtype=np.float64)
        for i in range(len(X)):
            xi = X[i].astype(np.float64)
            c = xi @ xi.T / T
            c += eps * max(np.trace(c) / C, 1e-12) * eye
            covs[i] = c
        return covs

    def covs_to_logvec(cov_batch: np.ndarray) -> np.ndarray:
        feats = np.empty((len(cov_batch), len(iu[0])), dtype=np.float32)
        for i in range(len(cov_batch)):
            w, v = np.linalg.eigh(cov_batch[i])
            vec = ((v * np.log(np.maximum(w, 1e-12))) @ v.T)[iu]
            vec[off] *= rt2
            feats[i] = vec
        return feats

    C_tr = trial_covs(Xtr)
    C_te = trial_covs(Xte)
    classes = np.unique(ytr)
    tr_by_c = {int(c): np.where(ytr == c)[0] for c in classes}
    te_by_c = {int(c): np.where(yte == c)[0] for c in classes}

    out = {}
    for K in k_list:
        rng = np.random.default_rng(rng_seed + K)
        tr_list, tr_y = [], []
        for c, idx in tr_by_c.items():
            keff = min(K, len(idx))
            for _ in range(n_tr_draws):
                pick = rng.choice(idx, size=keff, replace=False)
                tr_list.append(C_tr[pick].mean(axis=0))
                tr_y.append(c)
        te_list, te_y = [], []
        for c, idx in te_by_c.items():
            keff = min(K, len(idx))
            for _ in range(n_te_draws):
                pick = rng.choice(idx, size=keff, replace=False)
                te_list.append(C_te[pick].mean(axis=0))
                te_y.append(c)
        ftr = covs_to_logvec(np.stack(tr_list))
        fte = covs_to_logvec(np.stack(te_list))
        acc = eval_lda(ftr, np.array(tr_y, dtype=np.int64), fte, np.array(te_y, dtype=np.int64))
        out[f"CovAvg_K{K}"] = round(acc, 2)
    return out


def audit_condition(
    Xs: Dict[str, np.ndarray],
    Y_ID: Dict[str, np.ndarray],
    n_id: int,
    seed: int,
    device: torch.device,
    run_neural: bool = True,
    run_denoise: bool = True,
) -> Dict:
    res: Dict = {"standard": {}, "bp_8_30": {}, "pca32": {}, "fb_cov_lda": {}, "covavg_lda": {}, "multitrial_fusion": {}}

    # 1) Standard (unfiltered defense output)
    bp_acc, bp_lp = lda_log_proba(extract_bp(Xs["tr"], FS), Y_ID["tr"], extract_bp(Xs["te"], FS), Y_ID["te"])
    cov_acc, cov_lp = lda_log_proba(extract_log_cov(Xs["tr"]), Y_ID["tr"], extract_log_cov(Xs["te"]), Y_ID["te"])
    res["standard"]["id_bp_lda"] = round(bp_acc, 2)
    res["standard"]["id_cov_lda"] = round(cov_acc, 2)
    res["multitrial_fusion"]["bp_lda"] = eval_multitrial_fusion(bp_lp, Y_ID["te"], rng_seed=seed * 100 + 1)
    res["multitrial_fusion"]["cov_lda"] = eval_multitrial_fusion(cov_lp, Y_ID["te"], rng_seed=seed * 100 + 2)

    if run_neural:
        eeg_acc, eeg_lp = eval_posthoc_nn_probs(
            EEGNet, Xs["tr"], Y_ID["tr"], Xs["val"], Y_ID["val"], Xs["te"], Y_ID["te"], n_id, seed, device
        )
        shl_acc, shl_lp = eval_posthoc_nn_probs(
            ShallowConvNet, Xs["tr"], Y_ID["tr"], Xs["val"], Y_ID["val"], Xs["te"], Y_ID["te"], n_id, seed, device
        )
        res["standard"]["id_eegnet"] = round(eeg_acc, 2)
        res["standard"]["id_shallow"] = round(shl_acc, 2)
        res["multitrial_fusion"]["eegnet"] = eval_multitrial_fusion(eeg_lp, Y_ID["te"], rng_seed=seed * 100 + 3)
        res["multitrial_fusion"]["shallow"] = eval_multitrial_fusion(shl_lp, Y_ID["te"], rng_seed=seed * 100 + 4)

    # 2) Filter-Bank Cov-LDA (5 bands) + multi-trial fusion
    fb_acc, fb_lp = fb_cov_lda_log_proba(Xs["tr"], Y_ID["tr"], Xs["te"], Y_ID["te"])
    res["fb_cov_lda"]["id_fb_cov_lda"] = round(fb_acc, 2)
    res["multitrial_fusion"]["fb_cov_lda"] = eval_multitrial_fusion(fb_lp, Y_ID["te"], rng_seed=seed * 100 + 5)

    # 3) Multi-trial Covariance Averaging (K=3, 5)
    res["covavg_lda"] = eval_covavg_lda(Xs["tr"], Y_ID["tr"], Xs["te"], Y_ID["te"], rng_seed=seed * 100 + 6)

    if run_denoise:
        # 4) Narrowband 8-30 Hz + channel recalibration
        X_bp = apply_bp_8_30_recal(Xs)
        res["bp_8_30"]["id_bp_lda"] = round(eval_lda(extract_bp(X_bp["tr"], FS), Y_ID["tr"], extract_bp(X_bp["te"], FS), Y_ID["te"]), 2)
        res["bp_8_30"]["id_cov_lda"] = round(eval_lda(extract_log_cov(X_bp["tr"]), Y_ID["tr"], extract_log_cov(X_bp["te"]), Y_ID["te"]), 2)
        if run_neural:
            eeg_bp, _ = eval_posthoc_nn_probs(
                EEGNet, X_bp["tr"], Y_ID["tr"], X_bp["val"], Y_ID["val"], X_bp["te"], Y_ID["te"], n_id, seed, device
            )
            shl_bp, _ = eval_posthoc_nn_probs(
                ShallowConvNet, X_bp["tr"], Y_ID["tr"], X_bp["val"], Y_ID["val"], X_bp["te"], Y_ID["te"], n_id, seed, device
            )
            res["bp_8_30"]["id_eegnet"] = round(eeg_bp, 2)
            res["bp_8_30"]["id_shallow"] = round(shl_bp, 2)
        del X_bp
        gc.collect()

        # 5) Train-fitted Spatial PCA-32 denoising
        X_pca_sub, X_pca_rec = apply_spatial_pca(Xs, k_comp=32)
        res["pca32"]["id_bp_lda"] = round(eval_lda(extract_bp(X_pca_sub["tr"], FS), Y_ID["tr"], extract_bp(X_pca_sub["te"], FS), Y_ID["te"]), 2)
        res["pca32"]["id_cov_lda"] = round(eval_lda(extract_log_cov(X_pca_sub["tr"]), Y_ID["tr"], extract_log_cov(X_pca_sub["te"]), Y_ID["te"]), 2)
        if run_neural:
            eeg_p, _ = eval_posthoc_nn_probs(
                EEGNet, X_pca_rec["tr"], Y_ID["tr"], X_pca_rec["val"], Y_ID["val"], X_pca_rec["te"], Y_ID["te"], n_id, seed, device
            )
            shl_p, _ = eval_posthoc_nn_probs(
                ShallowConvNet, X_pca_rec["tr"], Y_ID["tr"], X_pca_rec["val"], Y_ID["val"], X_pca_rec["te"], Y_ID["te"], n_id, seed, device
            )
            res["pca32"]["id_eegnet"] = round(eeg_p, 2)
            res["pca32"]["id_shallow"] = round(shl_p, 2)
        del X_pca_sub, X_pca_rec
        gc.collect()

    # Compute single-trial worst-case across all evaluated single-trial attackers
    single_vals = [
        res["standard"]["id_bp_lda"],
        res["standard"]["id_cov_lda"],
        res["fb_cov_lda"]["id_fb_cov_lda"],
    ]
    if run_neural:
        single_vals += [res["standard"]["id_eegnet"], res["standard"]["id_shallow"]]
    if run_denoise:
        single_vals += [v for v in res["bp_8_30"].values()] + [v for v in res["pca32"].values()]
    res["adaptive_single_worst"] = round(max(single_vals), 2)
    return res


def flatten_cond(rec: Dict) -> Dict[str, float]:
    flat = {}
    for sec in ("standard", "bp_8_30", "pca32", "fb_cov_lda", "covavg_lda"):
        for k, v in rec.get(sec, {}).items():
            flat[f"{sec}.{k}"] = float(v)
    for att, d in rec.get("multitrial_fusion", {}).items():
        for kk, v in d.items():
            flat[f"fusion.{att}.{kk}"] = float(v)
    flat["adaptive_single_worst"] = float(rec["adaptive_single_worst"])
    return flat


def plot_fig6(summary: Dict, fig_dir: Path, n_id: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Panel (a): Single-trial adaptive countermeasures on EA+Multi-Adv vs Matched Noise
    ax = axes[0]
    metrics_a = [
        ("standard.id_eegnet", "EEGNet\n(std)"),
        ("bp_8_30.id_eegnet", "EEGNet\n(8-30+Rec)"),
        ("standard.id_shallow", "Shallow\n(std)"),
        ("bp_8_30.id_shallow", "Shallow\n(8-30+Rec)"),
        ("standard.id_cov_lda", "Cov-LDA\n(std)"),
        ("bp_8_30.id_cov_lda", "Cov-LDA\n(8-30Hz)"),
        ("pca32.id_cov_lda", "Cov-LDA\n(PCA-32)"),
        ("fb_cov_lda.id_fb_cov_lda", "FB-Cov\n(5-band)"),
        ("standard.id_bp_lda", "BP-LDA\n(std)"),
    ]
    x = np.arange(len(metrics_a))
    w = 0.37
    san_m = [summary["ea_multiadv"][f"{k}_mean"] for k, _ in metrics_a]
    san_s = [summary["ea_multiadv"][f"{k}_sd"] or 0.0 for k, _ in metrics_a]
    noi_m = [summary["matched_noise"][f"{k}_mean"] for k, _ in metrics_a]
    noi_s = [summary["matched_noise"][f"{k}_sd"] or 0.0 for k, _ in metrics_a]
    ax.bar(x - w / 2, san_m, width=w, yerr=san_s, capsize=3, color="#C62828", edgecolor="black", linewidth=0.7, label="EA + Multi-Adv (λ=2.0)")
    ax.bar(x + w / 2, noi_m, width=w, yerr=noi_s, capsize=3, color="#1565C0", edgecolor="black", linewidth=0.7, label="Matched Noise (1–40 Hz)")
    ax.axhline(100.0 / n_id, color="black", linestyle=":", linewidth=1.0, label=f"Chance ({100.0/n_id:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in metrics_a], fontsize=7.8)
    ax.set_ylabel("Single-Trial Test Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("(a) Single-Trial Adaptive Denoising & Filter-Bank Attacks", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel (b): Multi-trial session aggregation (K = 1, 3, 5, 10 trials)
    ax2 = axes[1]
    ks = [1, 3, 5, 10]
    curves = [
        ("ea_multiadv", "fusion.eegnet", "Sanitizer: EEGNet", "#C62828", "o", "--"),
        ("ea_multiadv", "fusion.shallow", "Sanitizer: ShallowConvNet", "#AD1457", "s", "-."),
        ("ea_multiadv", "fusion.cov_lda", "Sanitizer: Cov-LDA", "#8E0000", "^", "-"),
        ("matched_noise", "fusion.bp_lda", "Matched Noise: BP-LDA", "#EF6C00", "D", "-"),
        ("matched_noise", "fusion.fb_cov_lda", "Matched Noise: FB-Cov-LDA", "#1565C0", "v", "-"),
        ("matched_noise", "fusion.cov_lda", "Matched Noise: Cov-LDA", "#00838F", "P", "--"),
        ("noise_nmse16", "fusion.bp_lda", "Noise (nMSE=16): BP-LDA", "#546E7A", "x", ":"),
    ]
    for cond, prefix, lbl, col, mk, ls in curves:
        if cond not in summary or f"{prefix}.K1_mean" not in summary[cond]:
            continue
        ym = [summary[cond][f"{prefix}.K{k}_mean"] for k in ks]
        ys = [summary[cond][f"{prefix}.K{k}_sd"] or 0.0 for k in ks]
        ax2.errorbar(ks, ym, yerr=ys, marker=mk, linestyle=ls, color=col, linewidth=2.0, capsize=3, label=lbl)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"K={k}\n({4*k}s)" for k in ks], fontsize=9)
    ax2.set_xlabel("Session Observation Window (K Test Trials)", fontsize=10)
    ax2.set_ylabel("Subject Identification Accuracy (%)", fontsize=10)
    ax2.set_ylim(0, 106)
    ax2.set_title("(b) Multi-Trial Log-Probability Fusion on Held-Out Test Split", fontsize=10.8, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="lower right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig6_adaptive_attackers.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig6_adaptive_attackers.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", default="/content/drive/MyDrive/eegmmidb_cache/runlevel_cache.npz")
    ap.add_argument("--audit-json", default="/content/drive/MyDrive/eegmmidb_cache/trial_level_matched_3seed_audit.json")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/eeg_privacy_workspace (1)/journal_ext")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--gate-tol", type=float, default=0.2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    units_dir = work_dir / "adaptive_units"
    res_dir = work_dir / "results"
    fig_dir = work_dir / "figures"
    units_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    Xs_base, Y_MI, Y_ID, n_id, excluded, test_hash = load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    n_tr, n_val, n_te = len(Y_ID["tr"]), len(Y_ID["val"]), len(Y_ID["te"])
    min_te_per_subj = int(min(np.bincount(Y_ID["te"], minlength=n_id)))
    print(f"[DATA] N_ID={n_id} | split={n_tr}/{n_val}/{n_te} | min_te/subj={min_te_per_subj} | hash={test_hash} | dev={device}")

    audit_ref = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    ref_s0 = audit_ref["per_seed"][str(audit_ref["seeds"][0])]
    paper_bp_raw = ref_s0["Raw Baseline"]["id_bp_lda"]
    paper_cov_ea = ref_s0["EA Only"]["id_cov_lda"]

    mu_x = Xs_base["tr"].mean(axis=(0, 2), keepdims=True)
    sd_x = Xs_base["tr"].std(axis=(0, 2), keepdims=True) + 1e-6
    bp_raw = eval_lda(
        extract_bp(((Xs_base["tr"] - mu_x) / sd_x).astype(np.float32), FS),
        Y_ID["tr"],
        extract_bp(((Xs_base["te"] - mu_x) / sd_x).astype(np.float32), FS),
        Y_ID["te"],
    )
    Xs_ea = {k: v.copy() for k, v in Xs_base.items()}
    del Xs_base
    gc.collect()
    ea_inplace(Xs_ea, Y_ID)
    cov_ea = eval_lda(extract_log_cov(Xs_ea["tr"]), Y_ID["tr"], extract_log_cov(Xs_ea["te"]), Y_ID["te"])

    gate_ok = abs(bp_raw - paper_bp_raw) <= args.gate_tol and abs(cov_ea - paper_cov_ea) <= args.gate_tol
    print(f"[STEP 0 GATE] Raw BP-LDA={bp_raw:.2f}% (ref {paper_bp_raw}%) | EA Cov-LDA={cov_ea:.2f}% (ref {paper_cov_ea}%)")
    if not gate_ok and not args.force:
        sys.exit("[ABORT] Step 0 tight sanity gate FAILED.")
    print("[STEP 0 GATE] PASSED!")

    per_seed = {}
    for seed in args.seeds:
        unit_path = units_dir / f"adaptive_seed{seed}.json"
        if unit_path.exists() and not args.force:
            prev = json.loads(unit_path.read_text(encoding="utf-8"))
            if prev.get("test_idx_hash") == test_hash:
                print(f"[CACHE] Loaded completed {unit_path.name}")
                per_seed[str(seed)] = prev
                continue

        t0 = time.time()
        print(f"\n=== [STEP 2 ADAPTIVE AUDIT | seed={seed}] ===")
        ck_path = ckpt_dir / f"res_san_lam{args.lam}_mu{args.mu}_ep{args.epochs}_seed{seed}.pt"
        Xsan = train_or_load_sanitizer(
            Xs_ea, Y_MI, Y_ID, n_id, args.lam, args.mu, seed, args.epochs, ck_path, test_hash, device
        )

        d_tr = distortion_metrics(Xs_ea["tr"], Xsan["tr"])
        d_val = distortion_metrics(Xs_ea["val"], Xsan["val"])
        d_te = distortion_metrics(Xs_ea["te"], Xsan["te"])

        # Split-wise matched band-limited noise (zero test leakage into tr/val)
        X_mat = {
            "tr": match_noise_nmse(Xs_ea["tr"], d_tr["nmse_global"], seed=seed * 100 + 11, mode="band", fs=FS)[0],
            "val": match_noise_nmse(Xs_ea["val"], d_val["nmse_global"], seed=seed * 100 + 12, mode="band", fs=FS)[0],
            "te": match_noise_nmse(Xs_ea["te"], d_te["nmse_global"], seed=seed * 100 + 13, mode="band", fs=FS)[0],
        }
        X_n4 = {
            "tr": match_noise_nmse(Xs_ea["tr"], 4.0, seed=seed * 100 + 21, mode="band", fs=FS)[0],
            "val": match_noise_nmse(Xs_ea["val"], 4.0, seed=seed * 100 + 22, mode="band", fs=FS)[0],
            "te": match_noise_nmse(Xs_ea["te"], 4.0, seed=seed * 100 + 23, mode="band", fs=FS)[0],
        }
        X_n16 = {
            "tr": match_noise_nmse(Xs_ea["tr"], 16.0, seed=seed * 100 + 31, mode="band", fs=FS)[0],
            "val": match_noise_nmse(Xs_ea["val"], 16.0, seed=seed * 100 + 32, mode="band", fs=FS)[0],
            "te": match_noise_nmse(Xs_ea["te"], 16.0, seed=seed * 100 + 33, mode="band", fs=FS)[0],
        }

        print(f"  -> Auditing EA Only (seed={seed})...")
        r_ea = audit_condition(Xs_ea, Y_ID, n_id, seed, device, run_neural=True, run_denoise=True)
        print(f"     EA Only    : std_EEG={r_ea['standard']['id_eegnet']} bp830_EEG={r_ea['bp_8_30']['id_eegnet']} | std_Cov={r_ea['standard']['id_cov_lda']} FB-Cov={r_ea['fb_cov_lda']['id_fb_cov_lda']} | worst={r_ea['adaptive_single_worst']}")

        print(f"  -> Auditing EA + Multi-Adv (seed={seed}, nmse_te={d_te['nmse_global']})...")
        r_san = audit_condition(Xsan, Y_ID, n_id, seed, device, run_neural=True, run_denoise=True)
        print(f"     Multi-Adv  : std_EEG={r_san['standard']['id_eegnet']} bp830_EEG={r_san['bp_8_30']['id_eegnet']} pca_EEG={r_san['pca32']['id_eegnet']} | K10_EEG={r_san['multitrial_fusion']['eegnet']['K10']} K10_Shl={r_san['multitrial_fusion']['shallow']['K10']} | FB-Cov={r_san['fb_cov_lda']['id_fb_cov_lda']}")

        print(f"  -> Auditing Matched Noise (seed={seed}, target_te={d_te['nmse_global']})...")
        r_mat = audit_condition(X_mat, Y_ID, n_id, seed, device, run_neural=True, run_denoise=True)
        print(f"     MatchNoise : std_Cov={r_mat['standard']['id_cov_lda']} bp830_Cov={r_mat['bp_8_30']['id_cov_lda']} pca_Cov={r_mat['pca32']['id_cov_lda']} FB-Cov={r_mat['fb_cov_lda']['id_fb_cov_lda']} | CovAvg_K5={r_mat['covavg_lda']['CovAvg_K5']} | K5_BP={r_mat['multitrial_fusion']['bp_lda']['K5']} K10_BP={r_mat['multitrial_fusion']['bp_lda']['K10']} K10_FBCov={r_mat['multitrial_fusion']['fb_cov_lda']['K10']}")

        print(f"  -> Auditing Fixed Noise anchors nMSE=4 & 16 (classical + multi-trial, seed={seed})...")
        r_n4 = audit_condition(X_n4, Y_ID, n_id, seed, device, run_neural=False, run_denoise=True)
        r_n16 = audit_condition(X_n16, Y_ID, n_id, seed, device, run_neural=False, run_denoise=True)
        print(f"     Noise4     : std_BP={r_n4['standard']['id_bp_lda']} K10_BP={r_n4['multitrial_fusion']['bp_lda']['K10']} | std_Cov={r_n4['standard']['id_cov_lda']} FB-Cov={r_n4['fb_cov_lda']['id_fb_cov_lda']} K10_FBCov={r_n4['multitrial_fusion']['fb_cov_lda']['K10']} CovAvg_K5={r_n4['covavg_lda']['CovAvg_K5']}")
        print(f"     Noise16    : std_BP={r_n16['standard']['id_bp_lda']} K10_BP={r_n16['multitrial_fusion']['bp_lda']['K10']} | std_Cov={r_n16['standard']['id_cov_lda']} FB-Cov={r_n16['fb_cov_lda']['id_fb_cov_lda']} K10_FBCov={r_n16['multitrial_fusion']['fb_cov_lda']['K10']} CovAvg_K5={r_n16['covavg_lda']['CovAvg_K5']}")

        rec = {
            "seed": seed,
            "test_idx_hash": test_hash,
            "elapsed_sec": round(time.time() - t0, 1),
            "distortion_san_te": d_te,
            "ea_only": r_ea,
            "ea_multiadv": r_san,
            "matched_noise": r_mat,
            "noise_nmse4": r_n4,
            "noise_nmse16": r_n16,
        }
        atomic_write_json(unit_path, rec)
        per_seed[str(seed)] = rec
        print(f"[SAVED] {unit_path.name} ({rec['elapsed_sec']}s)")
        del Xsan, X_mat, X_n4, X_n16
        torch.cuda.empty_cache()
        gc.collect()

    summary = {}
    for cond in ("ea_only", "ea_multiadv", "matched_noise", "noise_nmse4", "noise_nmse16"):
        rows = [flatten_cond(per_seed[str(s)][cond]) for s in args.seeds]
        keys = tuple(rows[0].keys())
        summary[cond] = summarize_rows(rows, keys, deterministic=False)

    out = {
        "meta": {
            "source_cache": args.rl_cache,
            "n_subjects": n_id,
            "split": [n_tr, n_val, n_te],
            "min_test_trials_per_subject": min_te_per_subj,
            "test_idx_hash": test_hash,
            "seeds": args.seeds,
            "fb_bands_hz": FB_BANDS,
            "multitrial_k": list(K_LIST),
            "covavg_k": list(COVAVG_K),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    out_json = res_dir / "adaptive_attackers_canonical.json"
    atomic_write_json(out_json, out)
    plot_fig6(summary, fig_dir, n_id)
    print(f"\n[DONE] Saved {out_json}")
    print(f"[DONE] Saved {fig_dir / 'fig6_adaptive_attackers.png'} and .pdf")


if __name__ == "__main__":
    main()
