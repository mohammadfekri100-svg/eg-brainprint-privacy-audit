#!/usr/bin/env python3
"""Fast local parity checks before spending Colab GPU time."""

import ast
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_control_ea import match_noise_nmse

# AST-extract pure numpy functions from run_noise_control.py and journal_core.py (works even without torch locally)
def load_funcs(path: Path, names: tuple[str, ...]) -> dict:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {"np": np, "math": math}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(src, node), ns)
    return ns

rnc_ns = load_funcs(Path("scripts/run_noise_control.py"), ("apply_ea",))
jc_ns = load_funcs(Path("scripts/journal_core.py"), ("extract_log_cov", "ea_inplace", "distortion_metrics"))

rng = np.random.default_rng(0)

# 1) Log-Euclidean sqrt(2) weighting == exact Frobenius norm of matrix logarithms
X = rng.standard_normal((6, 64, 640)).astype(np.float32)
F_mat = jc_ns["extract_log_cov"](X)
def ref_logcov(x):
    c = x @ x.T / x.shape[1]
    c += 1e-5 * max(np.trace(c) / 64, 1e-12) * np.eye(64)
    w, v = np.linalg.eigh(c)
    return (v * np.log(np.maximum(w, 1e-12))) @ v.T

L = [ref_logcov(x.astype(np.float64)) for x in X]
d_ref = float(np.linalg.norm(L[0] - L[1]))
d_vec = float(np.linalg.norm(F_mat[0].astype(np.float64) - F_mat[1].astype(np.float64)))
rel_err = abs(d_vec - d_ref) / d_ref
assert rel_err < 1e-5, f"Log-Euclidean distance mismatch: {d_vec} vs {d_ref}"
print(f"[PASS 1] Log-Euclidean Frobenius parity: rel_err={rel_err:.2e}")

# 2) Canonical noise_control_ea.match_noise_nmse: band-limited [1, 40] Hz and exact target
Xin = rng.standard_normal((20, 64, 640)).astype(np.float32)
X_pert, realized = match_noise_nmse(Xin, 4.0, seed=1, mode="band", fs=160.0)
diff = (X_pert - Xin).astype(np.float64)
P = np.abs(np.fft.rfft(diff, axis=-1)) ** 2
freqs = np.fft.rfftfreq(640, d=1.0 / 160.0)
out_band = float(P[..., (freqs < 1.0) | (freqs > 40.0)].sum() / P.sum())
assert out_band < 1e-4, f"Out-of-band energy too high: {out_band}"
assert abs(float(realized.mean()) - 4.0) < 1e-4, f"Realized nMSE mismatch: {realized.mean()}"
d_m = jc_ns["distortion_metrics"](Xin, X_pert)
print(f"[PASS 2] Band-limited noise parity: out_band={out_band:.2e} | per_trial={d_m['nmse_per_trial']} | global={d_m['nmse_global']}")

# 3) EA parity: journal_core.ea_inplace vs run_noise_control.apply_ea
X_all = rng.standard_normal((30, 64, 640)).astype(np.float32)
y_all = np.repeat(np.arange(3), 10)
tr_idx = np.array([0,1,2,3,4,5, 10,11,12,13,14,15, 20,21,22,23,24,25])
te_idx = np.setdiff1d(np.arange(30), tr_idx)
X_ref_ea = rnc_ns["apply_ea"](X_all, y_all, tr_idx, eps=1e-5)
Xs = {"tr": X_all[tr_idx].copy(), "te": X_all[te_idx].copy()}
Ys = {"tr": y_all[tr_idx], "te": y_all[te_idx]}
jc_ns["ea_inplace"](Xs, Ys, eps=1e-5)
max_diff_tr = float(np.max(np.abs(Xs["tr"] - X_ref_ea[tr_idx])))
max_diff_te = float(np.max(np.abs(Xs["te"] - X_ref_ea[te_idx])))
assert max(max_diff_tr, max_diff_te) < 1e-6, (max_diff_tr, max_diff_te)
print(f"[PASS 3] EA parity (train-only fit): max_diff_tr={max_diff_tr:.2e}, max_diff_te={max_diff_te:.2e}")
print("[ALL LOCAL PARITY CHECKS PASSED]")
