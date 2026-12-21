#!/usr/bin/env python3
"""Canonical journal pipeline verbatim-aligned with Untitled0.ipynb Cell 0 & noise_control_ea.py."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch
from scipy.spatial.distance import pdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from noise_control_ea import match_noise_nmse

FS = 160.0
N_CH, N_T, N_MI = 64, 640, 2


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class GRLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l):
        ctx.l = l
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.l * g, None


def grl(x, l):
    return GRLFn.apply(x, l)


class ResidualSanitizer(nn.Module):
    def __init__(self, n_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, n_ch, 15, padding=7, groups=n_ch),
            nn.Conv1d(n_ch, n_ch, 1),
            nn.BatchNorm1d(n_ch),
            nn.ELU(),
            nn.Conv1d(n_ch, n_ch, 15, padding=7, groups=n_ch),
            nn.Conv1d(n_ch, n_ch, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class EEGNet(nn.Module):
    def __init__(self, n_ch: int, n_t: int, n_cls: int, F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.25):
        super().__init__()
        self.c1 = nn.Conv2d(1, F1, (1, 32), padding="same", bias=False)
        self.b1 = nn.BatchNorm2d(F1)
        self.c2 = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.b2 = nn.BatchNorm2d(F1 * D)
        self.p1 = nn.AvgPool2d((1, 4))
        self.d1 = nn.Dropout(dropout)
        self.c3 = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False)
        self.c4 = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.b3 = nn.BatchNorm2d(F2)
        self.p2 = nn.AvgPool2d((1, 8))
        self.d2 = nn.Dropout(dropout)
        with torch.no_grad():
            feat = self._feat(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.fc = nn.Linear(feat, n_cls)

    def _feat(self, x):
        x = self.d1(self.p1(F.elu(self.b2(self.c2(self.b1(self.c1(x)))))))
        return self.d2(self.p2(F.elu(self.b3(self.c4(self.c3(x)))))).flatten(1)

    def forward(self, x):
        return self.fc(self._feat(x.unsqueeze(1)))


class ShallowConvNet(nn.Module):
    def __init__(self, n_ch: int, n_t: int, n_cls: int, n_filt: int = 40, dropout: float = 0.3):
        super().__init__()
        self.c1 = nn.Conv2d(1, n_filt, (1, 25), bias=False)
        self.c2 = nn.Conv2d(n_filt, n_filt, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filt)
        self.pool = nn.AvgPool2d((1, 35), stride=(1, 7))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            feat = self._feat(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.fc = nn.Linear(feat, n_cls)

    def _feat(self, x):
        x = self.bn(self.c2(self.c1(x)))
        return self.drop(torch.log(torch.clamp(self.pool(x ** 2), min=1e-6))).flatten(1)

    def forward(self, x):
        return self.fc(self._feat(x.unsqueeze(1)))


def extract_bp(X: np.ndarray, fs: float = FS, chunk: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(X), chunk):
        f, p = welch(X[i : i + chunk], fs=fs, nperseg=256, axis=2)
        out.append(
            np.concatenate(
                [
                    np.log(np.maximum(p[:, :, (f >= a) & (f < b)].mean(axis=2), 1e-12))
                    for a, b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
                ],
                axis=1,
            ).astype(np.float32)
        )
    return np.concatenate(out)


def extract_log_cov(X: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    N, C, T = X.shape
    iu = np.triu_indices(C)
    off = iu[0] != iu[1]
    feats = np.empty((N, len(iu[0])), dtype=np.float32)
    eye = np.eye(C, dtype=np.float64)
    rt2 = math.sqrt(2.0)
    for i in range(N):
        xi = X[i].astype(np.float64)
        c = xi @ xi.T / T
        c += eps * max(np.trace(c) / C, 1e-12) * eye
        w, v = np.linalg.eigh(c)
        vec = ((v * np.log(np.maximum(w, 1e-12))) @ v.T)[iu]
        vec[off] *= rt2
        feats[i] = vec
    return feats


def eval_lda(ftr: np.ndarray, ytr: np.ndarray, fte: np.ndarray, yte: np.ndarray) -> float:
    sc = StandardScaler()
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.fit_transform(ftr), ytr)
    return float((clf.predict(sc.transform(fte)) == yte).mean() * 100.0)


def eval_posthoc_nn(
    cls, Xtr, ytr, Xv, yv, Xt, yt, n_cls: int, seed: int, device: torch.device, epochs: int = 45, lr: float = 1e-3, bs: int = 64
) -> float:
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
    r = acc(tx, ty) * 100.0
    del model, opt, sched, vx, vy, tx, ty, loader, state
    torch.cuda.empty_cache()
    gc.collect()
    return float(r)


def distortion_metrics(X_in: np.ndarray, X_out: np.ndarray) -> Dict[str, float]:
    a = X_in.astype(np.float64)
    b = X_out.astype(np.float64)
    diff2 = (b - a) ** 2
    nmse_global = float(np.mean(diff2) / (float(np.std(a)) ** 2 + 1e-12))
    nmse_pt = float(np.mean(np.sum(diff2, axis=(1, 2)) / (np.sum(a ** 2, axis=(1, 2)) + 1e-12)))

    af = a.reshape(len(a), -1)
    bf = b.reshape(len(b), -1)
    af = af - af.mean(axis=1, keepdims=True)
    bf = bf - bf.mean(axis=1, keepdims=True)
    num = np.sum(af * bf, axis=1)
    den = np.sqrt(np.sum(af * af, axis=1) * np.sum(bf * bf, axis=1)) + 1e-12
    r_trial = float(np.mean(num / den))

    return {
        "nmse_global": round(nmse_global, 4),
        "nmse_per_trial": round(nmse_pt, 4),
        "pearson_r_trial": round(r_trial, 4),
        "x_out_std": round(float(np.std(X_out)), 4),
    }


def run_audit(Xin: Dict, Xsan: Dict, Y_MI: Dict, Y_ID: Dict, n_id: int, seed: int, device: torch.device) -> Dict[str, float]:
    dist = distortion_metrics(Xin["te"], Xsan["te"])
    a = (Xsan["tr"], Xsan["val"], Xsan["te"])
    mi = eval_posthoc_nn(EEGNet, a[0], Y_MI["tr"], a[1], Y_MI["val"], a[2], Y_MI["te"], N_MI, seed, device)
    eeg = eval_posthoc_nn(EEGNet, a[0], Y_ID["tr"], a[1], Y_ID["val"], a[2], Y_ID["te"], n_id, seed, device)
    shl = eval_posthoc_nn(ShallowConvNet, a[0], Y_ID["tr"], a[1], Y_ID["val"], a[2], Y_ID["te"], n_id, seed, device)
    bp = eval_lda(extract_bp(a[0], FS), Y_ID["tr"], extract_bp(a[2], FS), Y_ID["te"])
    cov = eval_lda(extract_log_cov(a[0]), Y_ID["tr"], extract_log_cov(a[2]), Y_ID["te"])
    return {
        "mi_posthoc": round(mi, 2),
        "id_eegnet": round(eeg, 2),
        "id_shallow": round(shl, 2),
        "id_bp_lda": round(bp, 2),
        "id_cov_lda": round(cov, 2),
        "worst_case_id": round(max(eeg, shl, bp, cov), 2),
        **dist,
    }


def load_runlevel_trial_split(rl_cache: Path, split_seed: int = 42):
    with np.load(rl_cache) as d:
        X_all = np.concatenate([d["Xtr"], d["Xte"]], axis=0)
        ym_all = np.concatenate([d["mtr"], d["mte"]], axis=0)
        yi_all = np.concatenate([d["itr"], d["ite"]], axis=0)
        common = np.intersect1d(np.unique(d["itr"]), np.unique(d["ite"]))

    excluded_1based = [int(s + 1) for s in np.setdiff1d(np.arange(109), common)]
    smap = np.full(200, -1, dtype=np.int64)
    smap[common] = np.arange(len(common))
    mk = np.isin(yi_all, common)
    X_all, ym_all, yi_all = X_all[mk], ym_all[mk], smap[yi_all[mk]]
    n_id = len(common)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 / 3.0, random_state=split_seed)
    trv_idx, te_idx = next(sss1.split(np.zeros(len(yi_all)), yi_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=split_seed)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trv_idx)), yi_all[trv_idx]))
    tr_idx, val_idx = trv_idx[tr_rel], trv_idx[val_rel]

    assert len(set(tr_idx) & set(val_idx)) == 0
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(set(val_idx) & set(te_idx)) == 0

    Xs_base = {"tr": X_all[tr_idx], "val": X_all[val_idx], "te": X_all[te_idx]}
    Y_ID = {"tr": yi_all[tr_idx], "val": yi_all[val_idx], "te": yi_all[te_idx]}
    Y_MI = {"tr": ym_all[tr_idx], "val": ym_all[val_idx], "te": ym_all[te_idx]}
    test_hash = hashlib.sha256(np.sort(te_idx).tobytes()).hexdigest()[:16]
    del X_all
    gc.collect()
    return Xs_base, Y_MI, Y_ID, n_id, excluded_1based, test_hash


def ea_inplace(Xs: Dict[str, np.ndarray], Y: Dict[str, np.ndarray], eps: float = 1e-5) -> None:
    for s in np.unique(Y["tr"]):
        itr = np.where(Y["tr"] == s)[0]
        Xf = Xs["tr"][itr].astype(np.float64)
        R = np.einsum("nct,ndt->cd", Xf, Xf) / (len(itr) * Xf.shape[2])
        R += eps * np.trace(R) / R.shape[0] * np.eye(R.shape[0])
        ev, U = np.linalg.eigh(R)
        ev = np.maximum(ev, eps * ev.max())
        W = (U * ev ** -0.5) @ U.T
        for k in Xs:
            idx = np.where(Y[k] == s)[0]
            if len(idx):
                Xs[k][idx] = np.einsum("cd,ndt->nct", W, Xs[k][idx].astype(np.float64)).astype(np.float32)


def train_or_load_sanitizer(
    Xin: Dict[str, np.ndarray],
    Y_MI: Dict[str, np.ndarray],
    Y_ID: Dict[str, np.ndarray],
    n_id: int,
    lam: float,
    mu_fid: float,
    seed: int,
    epochs: int,
    ckpt_path: Path,
    test_hash: str,
    device: torch.device,
    ramp: int = 10,
    lr: float = 1e-3,
    bs: int = 64,
) -> Dict[str, np.ndarray]:
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ok = (
            ck.get("test_idx_hash") == test_hash
            and float(ck.get("lam", -1)) == float(lam)
            and float(ck.get("mu_fid", -1)) == float(mu_fid)
            and int(ck.get("epochs", -1)) == int(epochs)
        )
        if not ok:
            raise RuntimeError(f"Checkpoint metadata mismatch for {ckpt_path}")
        print(f"[CACHE] Loaded {ckpt_path.name} (test_hash={test_hash})")
        san = ResidualSanitizer(N_CH).to(device)
        san.load_state_dict(ck["sanitizer"])
    else:
        t0 = time.time()
        set_seed(seed)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(Xin["tr"]),
                torch.from_numpy(Y_MI["tr"]),
                torch.from_numpy(Y_ID["tr"]),
            ),
            batch_size=bs,
            shuffle=True,
        )
        san = ResidualSanitizer(N_CH).to(device)
        clf = EEGNet(N_CH, N_T, N_MI).to(device)
        a_eeg = EEGNet(N_CH, N_T, n_id, F1=16, F2=32).to(device)
        a_shl = ShallowConvNet(N_CH, N_T, n_id).to(device)
        opt_m = torch.optim.AdamW(list(san.parameters()) + list(clf.parameters()), lr=lr, weight_decay=1e-4)
        opt_a = torch.optim.AdamW(
            [{"params": a_eeg.parameters(), "lr": 2e-3}, {"params": a_shl.parameters(), "lr": 1e-3}],
            weight_decay=1e-4,
        )
        for ep in range(1, epochs + 1):
            for m in (san, clf, a_eeg, a_shl):
                m.train()
            cl = lam * min(1.0, ep / ramp)
            for xb, ymb, yib in loader:
                xb, ymb, yib = xb.to(device), ymb.to(device), yib.to(device)
                xs = san(xb)
                xg = grl(xs, cl)
                loss = (
                    F.cross_entropy(clf(xs), ymb)
                    + mu_fid * F.mse_loss(xs, xb)
                    + 0.5 * (F.cross_entropy(a_eeg(xg), yib) + F.cross_entropy(a_shl(xg), yib))
                )
                opt_m.zero_grad()
                opt_a.zero_grad()
                loss.backward()
                opt_m.step()
                opt_a.step()
            if ep in (1, 20, 40, epochs):
                print(f"  [seed={seed} lam={lam} mu={mu_fid}] Ep {ep:02d}/{epochs} ({time.time()-t0:.1f}s)")

        san.eval()
        out_te = np.empty_like(Xin["te"])
        with torch.no_grad():
            for i in range(0, len(Xin["te"]), 128):
                out_te[i : i + 128] = san(torch.from_numpy(Xin["te"][i : i + 128]).to(device)).cpu().numpy()
        d_te = distortion_metrics(Xin["te"], out_te)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "sanitizer": {k: v.cpu() for k, v in san.state_dict().items()},
                "arch": "ResidualSanitizer",
                "seed": seed,
                "lam": float(lam),
                "mu_fid": float(mu_fid),
                "epochs": int(epochs),
                "ramp": int(ramp),
                "selection": "final_epoch",
                "test_idx_hash": test_hash,
                **d_te,
            },
            ckpt_path,
        )
        print(f"[SAVED] {ckpt_path.name} ({time.time()-t0:.1f}s) | {d_te}")
        del clf, a_eeg, a_shl, opt_m, opt_a, loader
        torch.cuda.empty_cache()
        gc.collect()

    san.eval()
    out = {}
    for k, v in Xin.items():
        o = np.empty_like(v)
        with torch.no_grad():
            for i in range(0, len(v), 128):
                o[i : i + 128] = san(torch.from_numpy(v[i : i + 128]).to(device)).cpu().numpy()
        out[k] = o
    del san
    torch.cuda.empty_cache()
    gc.collect()
    return out


def geom_metrics(Z_tr, y_tr, Z_te, y_te, keep_dists: bool = False):
    dists = pdist(Z_te, metric="euclidean")
    i_idx, j_idx = np.triu_indices(len(y_te), k=1)
    same = y_te[i_idx] == y_te[j_idx]
    intra = dists[same]
    inter = dists[~same]
    cov_lda = eval_lda(Z_tr, y_tr, Z_te, y_te)
    m = {
        "intra_mean": round(float(intra.mean()), 4),
        "inter_mean": round(float(inter.mean()), 4),
        "intra_std": round(float(intra.std(ddof=1)), 4),
        "inter_std": round(float(inter.std(ddof=1)), 4),
        "inter_intra_ratio": round(float(inter.mean() / max(float(intra.mean()), 1e-12)), 4),
        "n_intra_pairs": int(same.sum()),
        "n_inter_pairs": int((~same).sum()),
        "cov_lda_acc": round(cov_lda, 2),
    }
    if keep_dists:
        rng = np.random.default_rng(0)
        inter_sub = rng.choice(inter, size=min(len(inter), 50000), replace=False)
        return m, (intra.astype(np.float32), inter_sub.astype(np.float32))
    return m, None


def summarize_rows(rows: List[Dict[str, float]], keys: Tuple[str, ...], deterministic: bool = False) -> Dict:
    out = {"deterministic": deterministic}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = round(float(vals.mean()), 4)
        out[f"{k}_sd"] = 0.0 if deterministic or len(vals) < 2 else round(float(vals.std(ddof=1)), 4)
    if "n_intra_pairs" in rows[0]:
        out["n_intra_pairs"] = rows[0]["n_intra_pairs"]
        out["n_inter_pairs"] = rows[0]["n_inter_pairs"]
    return out


def plot_fig5(summary: Dict, dist_samples: Dict, out_dir: Path, n_id: int) -> None:
    fig = plt.figure(figsize=(13.5, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.12], hspace=0.45, wspace=0.55)

    dist_specs = [
        ("ea_only", "(a) EA Only (det.)", gs[0, 0:2]),
        ("ea_multiadv", "(b) EA + Multi-Adv (seed 42)", gs[0, 2:4]),
        ("matched_noise", "(c) Matched Noise (seed 42)", gs[0, 4:6]),
    ]
    for key, title, slot in dist_specs:
        ax = fig.add_subplot(slot)
        intra, inter = dist_samples[key]
        lo = float(np.percentile(np.concatenate([intra, inter]), 0.5))
        hi = float(np.percentile(np.concatenate([intra, inter]), 99.5))
        bins = np.linspace(lo, hi, 48)
        ax.hist(intra, bins=bins, density=True, alpha=0.58, color="#2E7D32", label=f"Intra (μ={intra.mean():.2f})")
        ax.hist(inter, bins=bins, density=True, alpha=0.52, color="#C62828", label=f"Inter (μ={inter.mean():.2f})")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Log-Euclidean distance", fontsize=9.5)
        ax.set_ylabel("Density", fontsize=9.5)
        ax.legend(fontsize=8, frameon=True)
        ax.grid(alpha=0.25)

    labels = [
        ("raw", "Raw\n(det.)"),
        ("ea_only", "EA Only\n(det.)"),
        ("ea_multiadv", "EA +\nMulti-Adv"),
        ("matched_noise", "Matched\nNoise"),
        ("noise_nmse4", "Noise\nnMSE=4"),
        ("noise_nmse16", "Noise\nnMSE=16"),
    ]
    x = np.arange(len(labels))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860"]

    ax_r = fig.add_subplot(gs[1, 0:3])
    rm = [summary[k]["inter_intra_ratio_mean"] for k, _ in labels]
    rs = [summary[k]["inter_intra_ratio_sd"] for k, _ in labels]
    ax_r.bar(x, rm, yerr=rs, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
    ax_r.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([l for _, l in labels], fontsize=9)
    ax_r.set_ylabel("Inter / Intra Log-Euclidean Ratio", fontsize=10)
    ax_r.set_title("(d) Test-Split Covariance Separation Ratio", fontsize=11, fontweight="bold")
    ax_r.grid(axis="y", alpha=0.3)

    ax_a = fig.add_subplot(gs[1, 3:6])
    am = [summary[k]["cov_lda_acc_mean"] for k, _ in labels]
    asd = [summary[k]["cov_lda_acc_sd"] for k, _ in labels]
    chance = 100.0 / n_id
    ax_a.bar(x, am, yerr=asd, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
    ax_a.axhline(chance, color="black", linestyle=":", linewidth=1.1, label=f"Chance ({chance:.2f}%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([l for _, l in labels], fontsize=9)
    ax_a.set_ylabel("Cov-LDA Test Accuracy (%)", fontsize=10)
    ax_a.set_ylim(0, 108)
    ax_a.set_title("(e) Scale-Invariant Cov-LDA Identification", fontsize=11, fontweight="bold")
    ax_a.legend(fontsize=8.5, loc="upper right")
    ax_a.grid(axis="y", alpha=0.3)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig5_cov_geometry.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig5_cov_geometry.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", default="/content/drive/MyDrive/eegmmidb_cache/runlevel_cache.npz")
    ap.add_argument("--audit-json", default="/content/drive/MyDrive/eegmmidb_cache/trial_level_matched_3seed_audit.json")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/eeg_privacy_workspace (1)/journal_ext")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--posthoc-seeds", type=int, nargs="*", default=[42], help="Seeds to run full post-hoc NN audit on (default: [42])")
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    res_dir = work_dir / "results"
    fig_dir = work_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)

    Xs_base, Y_MI, Y_ID, n_id, excluded, test_hash = load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    n_tr, n_val, n_te = len(Y_ID["tr"]), len(Y_ID["val"]), len(Y_ID["te"])
    print(f"[DATA] N_ID={n_id} (excl={excluded}) | split={n_tr}/{n_val}/{n_te} | test_hash={test_hash} | dev={device}")

    audit_ref = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    ref_s0 = audit_ref["per_seed"][str(audit_ref["seeds"][0])]
    paper_bp_raw = ref_s0["Raw Baseline"]["id_bp_lda"]
    paper_cov_ea = ref_s0["EA Only"]["id_cov_lda"]
    paper_cov_raw = ref_s0["Raw Baseline"]["id_cov_lda"]
    assert (n_id, n_tr, n_val, n_te) == (
        audit_ref["n_subjects"], audit_ref["n_train"], audit_ref["n_val"], audit_ref["n_test"]
    ), f"Split mismatch vs audit json: {(n_id, n_tr, n_val, n_te)}"

    mu = Xs_base["tr"].mean(axis=(0, 2), keepdims=True)
    sd = Xs_base["tr"].std(axis=(0, 2), keepdims=True) + 1e-6
    Xraw = {k: ((v - mu) / sd).astype(np.float32) for k, v in Xs_base.items()}
    Xs_ea = {k: v.copy() for k, v in Xs_base.items()}
    ea_inplace(Xs_ea, Y_ID)

    # Step 0: Zero-perturbation sanity gate
    Z_raw_tr, Z_raw_te = extract_log_cov(Xraw["tr"]), extract_log_cov(Xraw["te"])
    Z_ea_tr, Z_ea_te = extract_log_cov(Xs_ea["tr"]), extract_log_cov(Xs_ea["te"])
    bp_raw = eval_lda(extract_bp(Xraw["tr"], FS), Y_ID["tr"], extract_bp(Xraw["te"], FS), Y_ID["te"])
    cov_raw_m, _ = geom_metrics(Z_raw_tr, Y_ID["tr"], Z_raw_te, Y_ID["te"])
    cov_ea_m, ea_dists = geom_metrics(Z_ea_tr, Y_ID["tr"], Z_ea_te, Y_ID["te"], keep_dists=True)
    print(f"[STEP 0 GATE] Raw BP-LDA : {bp_raw:6.2f}% (paper {paper_bp_raw}%)")
    print(f"[STEP 0 GATE] Raw Cov-LDA: {cov_raw_m['cov_lda_acc']:6.2f}% (paper {paper_cov_raw}%) | ratio={cov_raw_m['inter_intra_ratio']}")
    print(f"[STEP 0 GATE] EA  Cov-LDA: {cov_ea_m['cov_lda_acc']:6.2f}% (paper {paper_cov_ea}%) | ratio={cov_ea_m['inter_intra_ratio']}")

    gate_ok = abs(bp_raw - paper_bp_raw) <= 0.8 and abs(cov_ea_m["cov_lda_acc"] - paper_cov_ea) <= 1.5
    if not gate_ok and not args.force:
        sys.exit("[ABORT] Step 0 sanity gate FAILED.")
    print("[STEP 0 GATE] PASSED!")

    # Step 1: Canonical 3-seed checkpoints + distortion + geometry + selected post-hoc audit
    g_keys = ("intra_mean", "inter_mean", "inter_intra_ratio", "cov_lda_acc")
    d_keys = ("nmse_global", "nmse_per_trial", "pearson_r_trial", "x_out_std")
    a_keys = ("mi_posthoc", "id_eegnet", "id_shallow", "id_bp_lda", "id_cov_lda", "worst_case_id", *d_keys)

    san_g, mat_g, n4_g, n16_g = [], [], [], []
    san_d, mat_d, san_a = [], [], []
    dist_samples = {"ea_only": ea_dists}
    per_seed = {}
    posthoc_set = set(args.posthoc_seeds)

    for seed in args.seeds:
        ck_path = ckpt_dir / f"res_san_lam{args.lam}_mu{args.mu}_ep{args.epochs}_seed{seed}.pt"
        Xsan = train_or_load_sanitizer(
            Xs_ea, Y_MI, Y_ID, n_id, args.lam, args.mu, seed, args.epochs, ck_path, test_hash, device
        )
        d_san = distortion_metrics(Xs_ea["te"], Xsan["te"])
        san_d.append(d_san)
        m_san, san_dists = geom_metrics(
            extract_log_cov(Xsan["tr"]), Y_ID["tr"], extract_log_cov(Xsan["te"]), Y_ID["te"], keep_dists=(seed == args.seeds[0])
        )
        san_g.append(m_san)
        if san_dists is not None:
            dist_samples["ea_multiadv"] = san_dists
        print(f"[SAN s={seed}] nmse_g={d_san['nmse_global']} nmse_pt={d_san['nmse_per_trial']} r={d_san['pearson_r_trial']} | ratio={m_san['inter_intra_ratio']} | Cov-LDA={m_san['cov_lda_acc']}%")

        seed_audit = None
        if seed in posthoc_set:
            seed_audit = run_audit(Xs_ea, Xsan, Y_MI, Y_ID, n_id, seed, device)
            san_a.append(seed_audit)
            ref_s = audit_ref["per_seed"].get(str(seed), {}).get("EA + Multi-Adv (λ=2.0)", {})
            print(f"  [AUDIT s={seed}] MI={seed_audit['mi_posthoc']} (ref {ref_s.get('mi_posthoc')}) | EEG={seed_audit['id_eegnet']} (ref {ref_s.get('id_eegnet')}) | Shl={seed_audit['id_shallow']} (ref {ref_s.get('id_shallow')}) | BP={seed_audit['id_bp_lda']} (ref {ref_s.get('id_bp_lda')}) | Cov={seed_audit['id_cov_lda']} (ref {ref_s.get('id_cov_lda')})")

        # Canonical matched-noise control: exact match_noise_nmse with sanitizer global nMSE target (matching run_noise_control.py line 212)
        target_nmse = d_san["nmse_global"]
        Xn_tr, _ = match_noise_nmse(Xs_ea["tr"], target_nmse, seed=seed * 10 + 1, mode="band", fs=FS)
        Xn_te, _ = match_noise_nmse(Xs_ea["te"], target_nmse, seed=seed * 10 + 2, mode="band", fs=FS)
        d_mat = distortion_metrics(Xs_ea["te"], Xn_te)
        mat_d.append(d_mat)
        m_mat, mat_dists = geom_metrics(
            extract_log_cov(Xn_tr), Y_ID["tr"], extract_log_cov(Xn_te), Y_ID["te"], keep_dists=(seed == args.seeds[0])
        )
        mat_g.append(m_mat)
        if mat_dists is not None:
            dist_samples["matched_noise"] = mat_dists
        print(f"[MAT s={seed}] nmse_g={d_mat['nmse_global']} nmse_pt={d_mat['nmse_per_trial']} r={d_mat['pearson_r_trial']} | ratio={m_mat['inter_intra_ratio']} | Cov-LDA={m_mat['cov_lda_acc']}%")

        for target, bucket, tag in [(4.0, n4_g, "N4 "), (16.0, n16_g, "N16")]:
            Xf_tr, _ = match_noise_nmse(Xs_ea["tr"], target, seed=seed * 100 + int(target) * 2 + 1, mode="band", fs=FS)
            Xf_te, _ = match_noise_nmse(Xs_ea["te"], target, seed=seed * 100 + int(target) * 2 + 2, mode="band", fs=FS)
            mf, _ = geom_metrics(extract_log_cov(Xf_tr), Y_ID["tr"], extract_log_cov(Xf_te), Y_ID["te"])
            bucket.append(mf)
            print(f"[{tag} s={seed}] ratio={mf['inter_intra_ratio']} | Cov-LDA={mf['cov_lda_acc']}%")

        per_seed[str(seed)] = {
            "distortion_san": d_san,
            "distortion_matched_noise": d_mat,
            "geom_san": m_san,
            "geom_matched_noise": m_mat,
            "posthoc_audit_san": seed_audit,
        }
        del Xsan, Xn_tr, Xn_te
        gc.collect()

    summary_geom = {
        "raw": summarize_rows([cov_raw_m], g_keys, deterministic=True),
        "ea_only": summarize_rows([cov_ea_m], g_keys, deterministic=True),
        "ea_multiadv": summarize_rows(san_g, g_keys),
        "matched_noise": summarize_rows(mat_g, g_keys),
        "noise_nmse4": summarize_rows(n4_g, g_keys),
        "noise_nmse16": summarize_rows(n16_g, g_keys),
    }
    summary_dist = {
        "ea_multiadv": summarize_rows(san_d, d_keys),
        "matched_noise": summarize_rows(mat_d, d_keys),
    }
    summary_audit = summarize_rows(san_a, a_keys, deterministic=(len(san_a) < 2)) if san_a else None

    out = {
        "meta": {
            "source_cache": args.rl_cache,
            "n_subjects": n_id,
            "excluded_1based": excluded,
            "split": [n_tr, n_val, n_te],
            "test_idx_hash": test_hash,
            "seeds": args.seeds,
            "posthoc_seeds": sorted(posthoc_set),
            "lam": args.lam,
            "mu_fid": args.mu,
            "epochs": args.epochs,
            "sanitizer_selection": "final_epoch",
            "posthoc_nn_selection": "best_val_acc",
            "noise_matching": "noise_control_ea.match_noise_nmse(mode='band', target=san_nmse_global)",
        },
        "step0_gate": {
            "bp_raw": round(bp_raw, 2),
            "paper_bp_raw": paper_bp_raw,
            "cov_raw": cov_raw_m["cov_lda_acc"],
            "paper_cov_raw": paper_cov_raw,
            "cov_ea": cov_ea_m["cov_lda_acc"],
            "paper_cov_ea": paper_cov_ea,
            "passed": gate_ok,
        },
        "paper_multiadv_ref": audit_ref.get("summary_mean_std", {}).get("EA + Multi-Adv (λ=2.0)"),
        "summary_geometry": summary_geom,
        "summary_distortion": summary_dist,
        "summary_posthoc_san": summary_audit,
        "per_seed": per_seed,
    }
    out_json = res_dir / "cov_geometry_canonical.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_fig5(summary_geom, dist_samples, fig_dir, n_id)
    print(f"\n[DONE] Saved {out_json}")
    print(f"[DONE] Saved {fig_dir / 'fig5_cov_geometry.png'} and .pdf")


if __name__ == "__main__":
    main()
