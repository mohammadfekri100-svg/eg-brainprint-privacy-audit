#!/usr/bin/env python3
"""
EA + nMSE-matched noise control (3 seeds) — with terminal progress, fail-fast checks,
memory-safe noise generation and crash-resume.

Usage (Colab):  !python scripts/run_noise_control.py --noise band
Options:        --noise band|white   --split-seed 42   --force   --fresh
"""
import os, sys, json, gc, random, time, argparse
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from progress import Progress
from noise_control_ea import match_noise_nmse

ap = argparse.ArgumentParser()
ap.add_argument("--noise", choices=["band", "white"], default="band")
ap.add_argument("--notebook", default="/content/drive/MyDrive/Colab Notebooks/Untitled0.ipynb")
ap.add_argument("--cell", type=int, default=4)
ap.add_argument("--cache", default="/content/drive/MyDrive/eegmmidb_cache/eegmmidb_mi.npz")
ap.add_argument("--audit", default="results/trial_level_matched_3seed_audit.json")
ap.add_argument("--split-seed", type=int, default=42)
ap.add_argument("--force", action="store_true", help="continue even if sanity gate fails")
ap.add_argument("--fresh", action="store_true", help="ignore partial results")
args, _ = ap.parse_known_args()

# ---- paper reference values (matched trial-level, N=106) ----
EXPECT = dict(n_trials=4748, n_id=106, n_tr=2769, n_val=396, n_te=1583)
PAPER = dict(bp_raw=99.56, cov_ea=96.59)
TOL = dict(bp_raw=0.6, cov_ea=1.5)

audit = json.load(open(args.audit, encoding="utf-8"))
seeds = audit["seeds"]
OUT = f"results/noise_control_ea_{args.noise}_3seed.json"
PART = OUT.replace(".json", ".partial.json")

stages = [("1 load notebook definitions", 1, False), ("2 load cache + checks", 3, False),
          ("3 matched split (1/3 test)", 1, False), ("4 EA fit/apply", 3, False),
          ("5 sanity gate vs paper", 2, False)]
stages += [(f"{6 + i} seed={s} (noise+4 attackers+MI)", 30, True) for i, s in enumerate(seeds)]
stages += [(f"{6 + len(seeds)} summary + save", 1, False)]
P = Progress(stages)
P.start()
names = [s[0] for s in stages]
nm = lambda prefix: next(n for n in names if n.startswith(prefix))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from scipy.signal import welch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
P.log(f"device: {device} | noise mode: {args.noise} | seeds: {seeds}")

# ---------------- 1) notebook definitions ----------------
P.begin(nm("1 "))
nb = json.load(open(args.notebook, encoding="utf-8"))
lines = "".join(nb["cells"][args.cell]["source"]).splitlines()
a = next(i for i, l in enumerate(lines) if l.startswith("class GRLFn"))
b = next(i for i, l in enumerate(lines) if l.startswith("def train_multi_adv"))
exec("\n".join(lines[a:b]), globals())
missing = [f for f in ("eval_lda", "extract_bp", "extract_log_cov", "run_unified_audit") if f not in globals()]
if missing:
    P.stop(); sys.exit(f"[ABORT] not defined in notebook cell {args.cell} lines {a}-{b}: {missing}. "
                       f"They may live in another cell/notebook (which one produced the matched-audit JSON?).")
P.end()

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------------- 2) cache + checks ----------------
P.begin(nm("2 "))
d = np.load(args.cache, allow_pickle=True)
X_raw = d["X"]; X_raw = X_raw if X_raw.dtype == np.float32 else X_raw.astype(np.float32)
y_mi, y_id = d["y_mi"].astype(np.int64), d["y_id"].astype(np.int64)
n_before = len(np.unique(y_id))
P.log(f"[check] cache: X={X_raw.shape} | subjects in cache={n_before}")
if n_before == 109:
    excl = [s - 1 for s in audit.get("excluded_subjects_1based", [88, 92, 100])]
    keep = ~np.isin(y_id, excl)
    X_raw, y_mi, y_id = X_raw[keep], y_mi[keep], y_id[keep]
elif n_before == 106:
    P.log("[check] cache already has 106 subjects -> NOT excluding anything (old script would have removed 3 wrong ones)")
else:
    P.log(f"[WARN] unexpected subject count {n_before}")
_, y_id = np.unique(y_id, return_inverse=True)
gc.collect()
sub = X_raw[:: max(1, len(X_raw) // 200)].astype(np.float64)
m, s = sub.mean(axis=2), sub.std(axis=2)
P.log(f"[check] per-trial per-channel mean|max|={np.abs(m).max():.3g}  std range=({s.min():.3g}, {s.max():.3g})")
if np.abs(m).max() < 1e-3 and np.abs(s - 1).max() < 1e-2:
    P.log("[WARN] cache looks PER-TRIAL Z-SCORED (paper: no per-trial z-score) -> covariance/amplitude info removed!")
del sub, m, s
N_CH, N_T = X_raw.shape[1], X_raw.shape[2]
N_MI, N_ID, FS = int(len(np.unique(y_mi))), int(len(np.unique(y_id))), 160.0
P.log(f"[check] trials={len(X_raw)} (paper {EXPECT['n_trials']}) | N_ID={N_ID} (paper {EXPECT['n_id']}) | C×T={N_CH}×{N_T}")
P.end()

# ---------------- 3) matched split ----------------
P.begin(nm("3 "))
s1 = StratifiedShuffleSplit(n_splits=1, test_size=1 / 3, random_state=args.split_seed)
tr_val_idx, te_idx = next(s1.split(np.zeros(len(y_id)), y_id))
s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=args.split_seed)
tr_sub, val_sub = next(s2.split(np.zeros(len(tr_val_idx)), y_id[tr_val_idx]))
tr_idx, val_idx = tr_val_idx[tr_sub], tr_val_idx[val_sub]
got = dict(n_trials=len(X_raw), n_id=N_ID, n_tr=len(tr_idx), n_val=len(val_idx), n_te=len(te_idx))
P.log(f"[check] split got={got}\n        paper={EXPECT}")
if got != EXPECT and not args.force:
    P.stop(); sys.exit("[ABORT] data/split sizes differ from the paper. Fix cache/subjects first (or --force).")
P.end()

# ---------------- 4) EA ----------------
P.begin(nm("4 "))
def apply_ea(X, subj_ids, fit_idx, eps=1e-5):
    X_ea = np.empty(X.shape, dtype=np.float32)
    fit_mask = np.zeros(len(X), dtype=bool); fit_mask[fit_idx] = True
    for sid in np.unique(subj_ids):
        idx = np.where(subj_ids == sid)[0]
        fi = idx[fit_mask[idx]]
        Xf = X[fi].astype(np.float64)
        R = np.einsum("nct,ndt->cd", Xf, Xf) / (len(fi) * X.shape[2])
        R = R + eps * np.trace(R) / R.shape[0] * np.eye(R.shape[0])
        ev, U = np.linalg.eigh(R)
        ev = np.maximum(ev, eps * ev.max())
        W = (U * ev ** -0.5) @ U.T
        X_ea[idx] = np.einsum("cd,ndt->nct", W, X[idx].astype(np.float64)).astype(np.float32)
    return X_ea

mu = X_raw[tr_idx].mean(axis=(0, 2), keepdims=True)
sd = X_raw[tr_idx].std(axis=(0, 2), keepdims=True) + 1e-6
X_ea_all = apply_ea(X_raw, y_id, tr_idx)
# sanity bits needed later, computed on subsets only (no full-size normalised copy)
Xtr_raw_n = ((X_raw[tr_idx] - mu) / sd).astype(np.float32)
Xte_raw_n = ((X_raw[te_idx] - mu) / sd).astype(np.float32)
del X_raw; gc.collect()      # NOTE: if run_unified_audit needs X_raw/X_raw_norm globals -> NameError; remove this del
P.end()

# ---------------- 5) sanity gate ----------------
P.begin(nm("5 "))
bp_raw = eval_lda(extract_bp(Xtr_raw_n, FS), y_id[tr_idx], extract_bp(Xte_raw_n, FS), y_id[te_idx])
cov32 = eval_lda(extract_log_cov(X_ea_all[tr_idx]), y_id[tr_idx], extract_log_cov(X_ea_all[te_idx]), y_id[te_idx])
cov64 = eval_lda(extract_log_cov(X_ea_all[tr_idx].astype(np.float64)), y_id[tr_idx],
                 extract_log_cov(X_ea_all[te_idx].astype(np.float64)), y_id[te_idx])
del Xtr_raw_n, Xte_raw_n; gc.collect()
P.log(f"[sanity] BP-LDA raw : {bp_raw:6.2f}%  (paper {PAPER['bp_raw']})\n"
      f"[sanity] Cov-LDA EA : {cov32:6.2f}% float32 | {cov64:6.2f}% float64  (paper {PAPER['cov_ea']})")
cov_ea = max(cov32, cov64)
ok = abs(bp_raw - PAPER["bp_raw"]) <= TOL["bp_raw"] and abs(cov_ea - PAPER["cov_ea"]) <= TOL["cov_ea"]
if not ok and not args.force:
    P.stop()
    sys.exit("[ABORT] sanity gate FAILED: zero-noise pipeline does not reproduce the paper, so any noise-control "
             "result would be uninterpretable. Check: per-trial z-score warning, split seed, which notebook cell "
             "produced the JSON, float64 in logm. (use --force to override)")
P.end()

# ---------------- 6..) seeds (resume-able) ----------------
partial = {}
if os.path.exists(PART) and not args.fresh:
    raw_p = json.load(open(PART, encoding="utf-8")); partial = raw_p.get("per_seed", raw_p); P.log(f"[resume] found seeds {list(partial)}")
out = dict(condition=f"EA + {args.noise} Gaussian noise (matched nMSE)", seeds=seeds,
           sanity=dict(bp_raw=round(float(bp_raw), 2), cov_ea=round(float(cov_ea), 2)), per_seed=partial)
os.makedirs("results", exist_ok=True)

for seed in seeds:
    P.begin(nm(f"{6 + seeds.index(seed)} "))
    if str(seed) in partial:
        P.end(skipped=True); continue
    set_seed(seed)
    target = audit["per_seed"][str(seed)]["EA + Multi-Adv (λ=2.0)"]["nmse"]
    X_noisy, realized = match_noise_nmse(X_ea_all, target, seed, mode=args.noise, fs=FS)
    met = run_unified_audit(X_ea_all, X_noisy, seed)
    met["target_nmse"] = round(float(target), 4); met["realized_nmse"] = round(float(realized.mean()), 4)
    partial[str(seed)] = met
    json.dump(out, open(PART, "w", encoding="utf-8"), indent=2)          # save after every seed
    P.log(f"seed={seed} | nMSE={met['realized_nmse']:.3f} | MI={met['mi_posthoc']:.2f} | EEG={met['id_eegnet']:.2f} | "
          f"Shl={met['id_shallow']:.2f} | BP={met['id_bp_lda']:.2f} | Cov={met['id_cov_lda']:.2f} | "
          f"Worst={met['worst_case_id']:.2f} ({met['worst_attacker']})")
    del X_noisy, realized; gc.collect(); torch.cuda.empty_cache()
    P.end()

# ---------------- summary ----------------
P.begin(nm(f"{6 + len(seeds)} "))
summary = {}
for k in ["mi_posthoc", "id_eegnet", "id_shallow", "id_bp_lda", "id_cov_lda", "worst_case_id", "realized_nmse"]:
    v = [out["per_seed"][str(s)][k] for s in seeds]
    summary[k] = dict(mean=round(float(np.mean(v)), 2), std=round(float(np.std(v, ddof=1)), 2))
out["summary"] = summary
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
P.end(); P.stop()
print("\n=== SUMMARY (mean ± sd, ddof=1) ===")
for k, v in summary.items():
    print(f"  {k:15s}: {v['mean']:.2f} ± {v['std']:.2f}")
print(f"\nSaved -> {OUT}")
