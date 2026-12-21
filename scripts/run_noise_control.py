#!/usr/bin/env python3
"""
EA + matched-perturbation control with progress display, fail-fast checks, memory-safe noise and resume.

  # trial-level (paper numbers, nMSE of the sanitizer per seed)
  python scripts/run_noise_control.py --noise band
  # run-level (train/val runs 4,8 ; test run 12)
  python scripts/run_noise_control.py --noise band --split run
  # nMSE sweep, one process (setup + sanity done once)
  python scripts/run_noise_control.py --noise band --nmse-grid 0.25 1 4 16
  # gain control (X*(1+sqrt(nMSE)) -> same nMSE, zero information removed)
  python scripts/run_noise_control.py --noise gain
Other: --seeds 42 (subset) | --force (skip gates) | --fresh (ignore partial) | --cache/--audit/--notebook/--cell
"""
import os, sys, json, gc, random, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from progress import Progress
from noise_control_ea import match_noise_nmse
import math, time, re

ap = argparse.ArgumentParser()
ap.add_argument("--noise", choices=["band", "white", "gain"], default="band")
ap.add_argument("--split", choices=["matched", "run"], default="matched")
ap.add_argument("--nmse-grid", type=float, nargs="+", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--notebook", default="/content/drive/MyDrive/Colab Notebooks/Untitled0.ipynb")
ap.add_argument("--cell", type=int, default=4)
ap.add_argument("--cache", default="/content/drive/MyDrive/eegmmidb_cache/eegmmidb_mi_106_1_40hz.npz")
ap.add_argument("--audit", default=None)
ap.add_argument("--run-key", default="auto")
ap.add_argument("--split-seed", type=int, default=42)
ap.add_argument("--force", action="store_true")
ap.add_argument("--fresh", action="store_true")
args, _ = ap.parse_known_args()
if args.audit is None:
    args.audit = ("results/trial_level_matched_3seed_audit.json" if args.split == "matched"
                  else "results/run_level_3seed_audit.json")

audit = json.load(open(args.audit, encoding="utf-8"))
SAN = "EA + Multi-Adv (λ=2.0)"
seeds = args.seeds or audit["seeds"]
grid = args.nmse_grid or [None]
units = [(g, s) for g in grid for s in seeds]
EXPECT = dict(n_trials=audit["n_train"] + audit["n_val"] + audit["n_test"], n_id=audit["n_subjects"],
              n_tr=audit["n_train"], n_val=audit["n_val"], n_te=audit["n_test"])
ref = audit["per_seed"][str(audit["seeds"][0])]
PAPER = dict(bp_raw=ref["Raw Baseline"]["id_bp_lda"], cov_ea=ref["EA Only"]["id_cov_lda"])
TOL = dict(bp_raw=0.6, cov_ea=1.5)

if args.nmse_grid:
    OUT = f"results/noise_sweep_{args.noise}_{args.split}.json"
elif args.split == "matched":
    OUT = f"results/noise_control_ea_{args.noise}_3seed.json"
else:
    OUT = f"results/noise_control_ea_{args.noise}_run_3seed.json"
PART = OUT.replace(".json", ".partial.json")
SIG = dict(cache=args.cache, split=args.split, noise=args.noise, split_seed=args.split_seed)

uname = lambda k, g, s: f"{6 + k} " + (f"nmse={g:g} " if g is not None else "") + f"seed={s} (perturb+4 attackers+MI)"
stages = [("1 load notebook definitions", 1, False), ("2 load cache + checks", 3, False),
          (f"3 {args.split} split", 1, False), ("4 EA fit/apply", 3, False), ("5 sanity gate vs paper", 2, False)]
stages += [(uname(k, g, s), 30, True) for k, (g, s) in enumerate(units)]
stages += [(f"{6 + len(units)} summary + save", 1, False)]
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
P.log(f"device: {device} | noise: {args.noise} | split: {args.split} | units: {len(units)} | audit: {args.audit}")

# ---------------- 1) notebook definitions ----------------
P.begin(nm("1 "))
nb = json.load(open(args.notebook, encoding="utf-8"))
lines = "".join(nb["cells"][args.cell]["source"]).splitlines()
a = next(i for i, l in enumerate(lines) if l.startswith("class GRLFn"))
b = next(i for i, l in enumerate(lines) if l.startswith("def train_multi_adv"))
exec("\n".join(lines[a:b]), globals())
globals().setdefault("math", __import__("math"))
missing = [f for f in ("eval_lda", "extract_bp", "extract_log_cov", "run_unified_audit") if f not in globals()]
if missing:
    P.stop(); sys.exit(f"[ABORT] not defined in notebook cell {args.cell} lines {a}-{b}: {missing}")
P.end()

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------------- 2) cache + checks ----------------
P.begin(nm("2 "))
d = np.load(args.cache, allow_pickle=True)
X_raw = d["X"]; X_raw = X_raw if X_raw.dtype == np.float32 else X_raw.astype(np.float32)
y_mi, y_id = d["y_mi"].astype(np.int64), d["y_id"].astype(np.int64)
runs = None
if args.split == "run":
    rk = args.run_key if args.run_key != "auto" else next(
        (k for k in ["runs", "run", "y_run", "run_id", "run_ids"] if k in d.files), None)
    if rk is None or rk not in d.files:
        P.stop(); sys.exit(f"[ABORT] run-level split needs a run array; cache has keys {d.files}. Use --run-key NAME.")
    runs = d[rk].astype(np.int64)
n_before = len(np.unique(y_id))
P.log(f"[check] cache: X={X_raw.shape} | subjects={n_before} | keys={d.files}")
if n_before == 109:
    excl = [s - 1 for s in audit.get("excluded_subjects_1based", [88, 92, 100])]
    keep = ~np.isin(y_id, excl)
    X_raw, y_mi, y_id = X_raw[keep], y_mi[keep], y_id[keep]
    runs = runs[keep] if runs is not None else None
elif n_before == 106:
    P.log("[check] cache already has 106 subjects -> no exclusion")
else:
    P.log(f"[WARN] unexpected subject count {n_before}")
_, y_id = np.unique(y_id, return_inverse=True)
gc.collect()
sub = X_raw[:: max(1, len(X_raw) // 200)].astype(np.float64)
m_, s_ = sub.mean(axis=2), sub.std(axis=2)
P.log(f"[check] per-trial per-channel |mean|max={np.abs(m_).max():.3g}  std range=({s_.min():.3g}, {s_.max():.3g})")
if np.abs(m_).max() < 1e-3 and np.abs(s_ - 1).max() < 1e-2:
    P.log("[WARN] cache looks PER-TRIAL Z-SCORED (paper: no per-trial z-score)")
del sub, m_, s_
N_CH, N_T = X_raw.shape[1], X_raw.shape[2]
N_MI, N_ID, FS = int(len(np.unique(y_mi))), int(len(np.unique(y_id))), 160.0
P.log(f"[check] trials={len(X_raw)} (paper {EXPECT['n_trials']}) | N_ID={N_ID} (paper {EXPECT['n_id']}) | C×T={N_CH}×{N_T}")
P.end()

# ---------------- 3) split ----------------
P.begin(nm("3 "))
if args.split == "matched":
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=1 / 3, random_state=args.split_seed)
    tr_val_idx, te_idx = next(s1.split(np.zeros(len(y_id)), y_id))
else:
    uniq = np.unique(runs)
    P.log("[check] trials per run id: " + ", ".join(f"{u}:{int((runs == u).sum())}" for u in uniq) + f" -> test run = {uniq.max()}")
    te_idx = np.where(runs == uniq.max())[0]
    tr_val_idx = np.where(runs != uniq.max())[0]
s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=args.split_seed)
tr_sub, val_sub = next(s2.split(np.zeros(len(tr_val_idx)), y_id[tr_val_idx]))
tr_idx, val_idx = tr_val_idx[tr_sub], tr_val_idx[val_sub]
got = dict(n_trials=len(X_raw), n_id=N_ID, n_tr=len(tr_idx), n_val=len(val_idx), n_te=len(te_idx))
P.log(f"[check] split got ={got}\n        paper={EXPECT}")
if got != EXPECT and not args.force:
    P.stop(); sys.exit("[ABORT] data/split sizes differ from the paper (use --force to override).")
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
Xtr_raw_n = ((X_raw[tr_idx] - mu) / sd).astype(np.float32)
Xte_raw_n = ((X_raw[te_idx] - mu) / sd).astype(np.float32)
del X_raw; gc.collect()     # if run_unified_audit needs X_raw/X_raw_norm globals -> NameError: remove this del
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
    P.stop(); sys.exit("[ABORT] sanity gate FAILED: zero-perturbation pipeline does not reproduce the paper.")
P.end()

# ---------------- 6..) units (resume-able) ----------------
store = {}
if os.path.exists(PART) and not args.fresh:
    old = json.load(open(PART, encoding="utf-8"))
    if old.get("_sig") == SIG:
        store = old.get("units", {}); P.log(f"[resume] {len(store)} finished units found")
    else:
        P.log("[resume] partial file belongs to different settings -> ignored")
os.makedirs("results", exist_ok=True)
KEYS = ["mi_posthoc", "id_eegnet", "id_shallow", "id_bp_lda", "id_cov_lda", "worst_case_id", "realized_nmse"]

for k, (g, seed) in enumerate(units):
    P.begin(nm(f"{6 + k} "))
    key = f"{g}|{seed}"
    if key in store:
        P.end(skipped=True); continue
    set_seed(seed)
    target = g if g is not None else audit["per_seed"][str(seed)][SAN]["nmse"]
    X_pert, realized = match_noise_nmse(X_ea_all, target, seed, mode=args.noise, fs=FS)
    met = run_unified_audit(X_ea_all, X_pert, seed)
    met["mi_posthoc"] = met.get("mi_posthoc", met.get("mi_acc"))
    met["target_nmse"] = round(float(target), 4); met["realized_nmse"] = round(float(realized.mean()), 4)
    store[key] = met
    json.dump(dict(_sig=SIG, units=store), open(PART, "w", encoding="utf-8"), indent=2)
    P.log(f"[nmse={target:.3f} seed={seed}] MI={met['mi_posthoc']:.2f} | EEG={met['id_eegnet']:.2f} | "
          f"Shl={met['id_shallow']:.2f} | BP={met['id_bp_lda']:.2f} | Cov={met['id_cov_lda']:.2f} | "
          f"Worst={met['worst_case_id']:.2f} ({met.get('worst_attacker', '?')})")
    del X_pert, realized; gc.collect(); torch.cuda.empty_cache()
    P.end()

# ---------------- summary ----------------
P.begin(nm(f"{6 + len(units)} "))
def summarize(g):
    rows = [store[f"{g}|{s}"] for s in seeds]
    return dict(per_seed={str(s): store[f"{g}|{s}"] for s in seeds},
                summary={k: dict(mean=round(float(np.mean([r[k] for r in rows])), 2),
                                 std=round(float(np.std([r[k] for r in rows], ddof=1 if len(rows) > 1 else 0)), 2)) for k in KEYS})
out = dict(condition=f"EA + {args.noise} perturbation (matched nMSE)", split=args.split, noise=args.noise,
           seeds=seeds, cache=args.cache, sanity=dict(bp_raw=round(float(bp_raw), 2), cov_ea=round(float(cov_ea), 2)),
           sanitizer_reference=audit.get("summary_mean_std", {}).get(SAN))
if args.nmse_grid:
    out["grid"] = {str(g): summarize(g) for g in grid}
else:
    r = summarize(None); out["per_seed"], out["summary"] = r["per_seed"], r["summary"]
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
P.end(); P.stop()
for g in grid:
    sm = (out["grid"][str(g)] if args.nmse_grid else out)["summary"]
    print(f"\n=== SUMMARY {'nMSE=' + format(g, 'g') if g is not None else '(sanitizer nMSE per seed)'} (mean ± sd, ddof=1) ===")
    for kk, v in sm.items():
        print(f"  {kk:15s}: {v['mean']:.2f} ± {v['std']:.2f}")
print(f"\nSaved -> {OUT}")
