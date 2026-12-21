#!/usr/bin/env python3
"""Train and atomically save trial-level EA + Multi-Adv (lambda=2.0) sanitizer checkpoints."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_notebook_models(nb_path: Path) -> None:
    nb = json.load(open(nb_path, encoding="utf-8"))
    required = ("def grad_reverse", "class SignalSanitizer", "class EEGNet", "class ShallowConvNet")
    target_src = None
    for cell in nb["cells"]:
        csrc = "".join(cell.get("source", []))
        if all(r in csrc for r in required):
            target_src = csrc
            break
    if target_src is None:
        raise RuntimeError(f"Could not find model definitions in {nb_path}")

    tree = ast.parse(target_src)
    keep_names = {"grad_reverse", "SignalSanitizer", "EEGNet", "ShallowConvNet"}
    snippets = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            if node.name in keep_names or "grl" in node.name.lower() or "gradrev" in node.name.lower():
                seg = ast.get_source_segment(target_src, node)
                if seg:
                    snippets.append(seg)
    globals().setdefault("math", __import__("math"))
    exec("\n\n".join(snippets), globals())


def load_cohort_106(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float32)
    y_mi = np.asarray(d["y_mi"], dtype=np.int64).reshape(-1)
    y_id = np.asarray(d["y_id"], dtype=np.int64).reshape(-1)

    if "subjects" in d and np.asarray(d["subjects"]).ndim == 1:
        uniq_map = np.asarray(d["subjects"]).reshape(-1)
        if y_id.min() == 0 and y_id.max() < len(uniq_map) and uniq_map.min() == 1:
            subj_1based = uniq_map[y_id]
        else:
            subj_1based = y_id
    else:
        subj_1based = y_id

    keep = ~np.isin(subj_1based, [88, 92, 100])
    X, y_mi, subj_1based = X[keep], y_mi[keep], subj_1based[keep]
    _, y_id_remap = np.unique(subj_1based, return_inverse=True)

    assert len(np.unique(y_id_remap)) == 106, f"Expected 106 subjects, got {len(np.unique(y_id_remap))}"
    assert X.shape[0] == 4748, f"Expected 4748 trials, got {X.shape[0]}"
    return X, y_mi, y_id_remap.astype(np.int64)


def make_paper_trial_split(y_id: np.ndarray, split_seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Exact paper trial-level split: 1/3 test (1583), 12.5% of remainder val (396), rest train (2769)."""
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=1.0 / 3.0, random_state=split_seed)
    trval_idx, te_idx = next(sss_test.split(np.zeros(len(y_id)), y_id))

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=split_seed)
    tr_rel, val_rel = next(sss_val.split(np.zeros(len(trval_idx)), y_id[trval_idx]))
    tr_idx, val_idx = trval_idx[tr_rel], trval_idx[val_rel]

    assert len(tr_idx) == 2769, f"Expected 2769 train trials, got {len(tr_idx)}"
    assert len(val_idx) == 396, f"Expected 396 val trials, got {len(val_idx)}"
    assert len(te_idx) == 1583, f"Expected 1583 test trials, got {len(te_idx)}"
    assert len(set(tr_idx) & set(val_idx)) == 0
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(set(val_idx) & set(te_idx)) == 0

    test_hash = hashlib.sha256(np.sort(te_idx).tobytes()).hexdigest()[:16]
    return tr_idx, val_idx, te_idx, test_hash


def compute_ea_matrices(X: np.ndarray, y_id: np.ndarray, train_idx: np.ndarray, eps: float = 1e-5) -> Dict[int, np.ndarray]:
    """Fit Euclidean Alignment whitening matrices STRICTLY on train_idx per subject."""
    assert len(train_idx) == 2769, "EA must be fitted strictly on the 2769-trial training split."
    mats: Dict[int, np.ndarray] = {}
    X_tr = X[train_idx].astype(np.float64)
    y_tr = y_id[train_idx]
    for s in np.unique(y_id):
        idx = np.where(y_tr == s)[0]
        assert len(idx) > 0, f"Subject {s} has no training trials."
        Xs = X_tr[idx]
        covs = np.einsum("nct,ndt->ncd", Xs, Xs) / max(Xs.shape[-1], 1)
        R_bar = covs.mean(axis=0)
        eigvals, eigvecs = np.linalg.eigh(R_bar)
        floor = eps * max(float(eigvals.max()), 1e-12)
        eigvals = np.clip(eigvals, floor, None)
        mats[int(s)] = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return mats


def apply_ea_matrices(X: np.ndarray, y_id: np.ndarray, mats: Dict[int, np.ndarray]) -> np.ndarray:
    out = np.empty_like(X, dtype=np.float32)
    for s, inv_sqrt in mats.items():
        idx = np.where(y_id == s)[0]
        out[idx] = np.einsum("cd,ndt->nct", inv_sqrt, X[idx].astype(np.float64)).astype(np.float32)
    return out


def make_loaders(X: np.ndarray, y_mi: np.ndarray, y_id: np.ndarray, tr_idx, val_idx, te_idx, batch_size: int = 64):
    def _loader(idx, shuffle):
        ds = TensorDataset(
            torch.from_numpy(X[idx][:, None, :, :]),
            torch.from_numpy(y_mi[idx]),
            torch.from_numpy(y_id[idx]),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    return {"train": _loader(tr_idx, True), "val": _loader(val_idx, False), "test": _loader(te_idx, False)}


def compute_test_nmse(sanitizer: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    sanitizer.eval()
    per_trial = []
    with torch.no_grad():
        for xb, _, _ in test_loader:
            xb = xb.to(device)
            xs = sanitizer(xb)
            num = torch.sum((xs - xb) ** 2, dim=(1, 2, 3))
            den = torch.sum(xb ** 2, dim=(1, 2, 3)) + 1e-12
            per_trial.append((num / den).cpu().numpy())
    return float(np.mean(np.concatenate(per_trial)))


def train_one_seed(
    loader_dict,
    n_ch: int,
    n_t: int,
    n_subj: int,
    seed: int,
    split_seed: int,
    test_hash: str,
    lambda_adv: float,
    mu_fid: float,
    epochs: int,
    lr: float,
    device: torch.device,
    out_path: Path,
) -> None:
    set_seed(seed)
    sanitizer = SignalSanitizer(n_ch).to(device)
    nn.init.zeros_(sanitizer.net[-1].weight)
    nn.init.zeros_(sanitizer.net[-1].bias)

    mi_model = EEGNet(n_classes=2, chans=n_ch, samples=n_t, F1=8, D=2, F2=16, dropout=0.25).to(device)
    adv_eeg = EEGNet(n_classes=n_subj, chans=n_ch, samples=n_t, F1=16, D=2, F2=32, dropout=0.25).to(device)
    adv_shl = ShallowConvNet(n_classes=n_subj, chans=n_ch, samples=n_t).to(device)

    opt_san_mi = torch.optim.AdamW(list(sanitizer.parameters()) + list(mi_model.parameters()), lr=lr, weight_decay=1e-4)
    opt_adv = torch.optim.AdamW([
        {"params": adv_eeg.parameters(), "lr": 2e-3},
        {"params": adv_shl.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    min_sel_ep = 15 if epochs >= 15 else 1
    best_score = -1e9
    best_payload = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        sanitizer.train(); mi_model.train(); adv_eeg.train(); adv_shl.train()
        cur_lam = lambda_adv * min(1.0, ep / 10.0)
        for xb, ymb, yib in loader_dict["train"]:
            xb, ymb, yib = xb.to(device), ymb.to(device), yib.to(device)
            x_san = sanitizer(xb)
            loss_mi = crit(mi_model(x_san), ymb)
            loss_fid = F.mse_loss(x_san, xb)
            x_rev = grad_reverse(x_san, cur_lam)
            loss_id = 0.5 * (crit(adv_eeg(x_rev), yib) + crit(adv_shl(x_rev), yib))
            loss_total = loss_mi + loss_id + mu_fid * loss_fid
            opt_san_mi.zero_grad(); opt_adv.zero_grad()
            loss_total.backward()
            opt_san_mi.step(); opt_adv.step()

        sanitizer.eval(); mi_model.eval(); adv_eeg.eval(); adv_shl.eval()
        mp, mt, ep_p, sp_p, it = [], [], [], [], []
        with torch.no_grad():
            for xb, ymb, yib in loader_dict["val"]:
                x_san = sanitizer(xb.to(device))
                mp.append(mi_model(x_san).argmax(1).cpu().numpy()); mt.append(ymb.numpy())
                ep_p.append(adv_eeg(x_san).argmax(1).cpu().numpy())
                sp_p.append(adv_shl(x_san).argmax(1).cpu().numpy())
                it.append(yib.numpy())
        v_mi = accuracy_score(np.concatenate(mt), np.concatenate(mp)) * 100.0
        v_eeg = accuracy_score(np.concatenate(it), np.concatenate(ep_p)) * 100.0
        v_shl = accuracy_score(np.concatenate(it), np.concatenate(sp_p)) * 100.0
        score = v_mi - 0.5 * max(v_eeg, v_shl)

        if ep >= min_sel_ep and score > best_score:
            best_score = score
            best_payload = {
                "split_type": "trial",
                "split_seed": int(split_seed),
                "test_idx_hash": test_hash,
                "seed": int(seed),
                "lambda_adv": float(lambda_adv),
                "mu_fid": float(mu_fid),
                "epochs": int(epochs),
                "best_epoch": int(ep),
                "val_mi": round(v_mi, 2),
                "val_eeg": round(v_eeg, 2),
                "val_shl": round(v_shl, 2),
                "sanitizer": {k: v.cpu() for k, v in sanitizer.state_dict().items()},
                "mi_model": {k: v.cpu() for k, v in mi_model.state_dict().items()},
            }
        if ep % 20 == 0 or ep == 1 or ep == epochs:
            print(f"[seed={seed} lam={lambda_adv:g}] Ep {ep:02d}/{epochs} | Val MI: {v_mi:.2f}% | EEG: {v_eeg:.2f}% | Shl: {v_shl:.2f}%")

    sanitizer.load_state_dict({k: v.to(device) for k, v in best_payload["sanitizer"].items()})
    best_payload["test_nmse_per_trial"] = round(compute_test_nmse(sanitizer, loader_dict["test"], device), 4)

    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(best_payload, tmp_path)
    os.replace(tmp_path, out_path)
    print(
        f"[OK] Saved {out_path.name} ({time.time() - t0:.1f}s) | "
        f"best_ep={best_payload['best_epoch']} val_mi={best_payload['val_mi']}% "
        f"test_nMSE={best_payload['test_nmse_per_trial']} test_hash={test_hash}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--lambda-adv", type=float, default=2.0)
    parser.add_argument("--mu-fid", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke test on seed 42 only.")
    parser.add_argument("--notebook", type=str, default="notebooks/privacy_preserving_bci_experiments.ipynb")
    parser.add_argument("--data-cache", type=str, default=os.environ.get("EEG_DATA_CACHE", "/content/drive/MyDrive/eegmmidb_mi.npz"))
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("PRETRAINED_CKPT_DIR", "/content/drive/MyDrive/eeg_privacy_workspace/shared_data/pretrained_sanitizers"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.seeds = [42]
        args.epochs = 2
        args.force = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | smoke={args.smoke}")
    load_notebook_models(Path(args.notebook))

    npz_path = Path(args.data_cache)
    if npz_path.is_dir():
        npz_path = next(npz_path.rglob("*.npz"))
    X, y_mi, y_id = load_cohort_106(npz_path)

    tr_idx, val_idx, te_idx, test_hash = make_paper_trial_split(y_id, split_seed=args.split_seed)
    print(f"[CHECK] Split 2769/396/1583 OK | split_seed={args.split_seed} | test_hash={test_hash}")

    ea_mats = compute_ea_matrices(X, y_id, tr_idx, eps=1e-5)
    X_ea = apply_ea_matrices(X, y_id, ea_mats)
    loaders = make_loaders(X_ea, y_mi, y_id, tr_idx, val_idx, te_idx)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, n_ch, n_t = X.shape

    for seed in args.seeds:
        prefix = "smoke_" if args.smoke else ""
        out_path = ckpt_dir / f"{prefix}sanitizer_trial_ea_multiadv_lam{args.lambda_adv:g}_seed{seed}.pt"
        if out_path.exists() and not args.force:
            print(f"[SKIP] {out_path.name} already exists.")
            continue
        train_one_seed(
            loaders, n_ch, n_t, 106, seed, args.split_seed, test_hash,
            args.lambda_adv, args.mu_fid, args.epochs, args.lr, device, out_path,
        )


if __name__ == "__main__":
    main()
