#!/usr/bin/env python3
"""Step 3: Loss-function ablation over adversarial weight (lambda) and fidelity weight (mu).

Imports all canonical data, EA, ResidualSanitizer, post-hoc audit, and Log-Euclidean
geometry primitives directly from journal_core.py to guarantee 100% pipeline parity.
Supports multi-account execution via --sweep / --pairs / --seeds and atomic auto-resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from journal_core import (
    FS,
    atomic_write_json,
    distortion_metrics,
    ea_inplace,
    eval_lda,
    extract_bp,
    extract_log_cov,
    geom_metrics,
    load_runlevel_trial_split,
    run_audit,
    summarize_rows,
    train_or_load_sanitizer,
)

SWEEP_PRESETS: Dict[str, List[Tuple[float, float]]] = {
    "lam": [(0.0, 0.1), (0.5, 0.1), (1.0, 0.1), (5.0, 0.1), (10.0, 0.1)],
    "mu": [(2.0, 0.0), (2.0, 0.01), (2.0, 1.0), (2.0, 5.0)],
    "canonical": [(2.0, 0.1)],
    "all_new": [
        (0.0, 0.1), (0.5, 0.1), (1.0, 0.1), (5.0, 0.1), (10.0, 0.1),
        (2.0, 0.0), (2.0, 0.01), (2.0, 1.0), (2.0, 5.0),
    ],
    "all": [
        (0.0, 0.1), (0.5, 0.1), (1.0, 0.1), (2.0, 0.1), (5.0, 0.1), (10.0, 0.1),
        (2.0, 0.0), (2.0, 0.01), (2.0, 1.0), (2.0, 5.0),
    ],
}

METRIC_KEYS = (
    "mi_posthoc",
    "id_eegnet",
    "id_shallow",
    "id_bp_lda",
    "id_cov_lda",
    "worst_case_id",
    "nmse_global",
    "nmse_per_trial",
    "pearson_r_trial",
    "inter_intra_ratio",
    "lda_inter_intra_ratio",
    "lda_silhouette",
    "knn1_acc",
)


def fmt_num(v: float) -> str:
    return f"{float(v):g}"


def unit_filename(lam: float, mu: float, epochs: int, seed: int) -> str:
    return f"ablation_lam{fmt_num(lam)}_mu{fmt_num(mu)}_ep{epochs}_seed{seed}.json"


def parse_pairs(sweep: str, pairs_arg: Optional[List[str]]) -> List[Tuple[float, float]]:
    if pairs_arg:
        out = []
        for item in pairs_arg:
            l_str, m_str = item.split(":")
            out.append((float(l_str), float(m_str)))
        return out
    return SWEEP_PRESETS[sweep]


def aggregate_and_plot(units_dir: Path, out_dir: Path, fig_dir: Path) -> None:
    files = sorted(units_dir.glob("ablation_lam*_mu*_ep*_seed*.json"))
    if not files:
        print(f"[AGG] No unit JSON files found in {units_dir}")
        return

    grouped: Dict[Tuple[float, float], List[Dict]] = {}
    hashes = set()
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        hashes.add(rec.get("test_idx_hash"))
        key = (float(rec["lam"]), float(rec["mu_fid"]))
        grouped.setdefault(key, []).append(rec)

    if len(hashes) > 1:
        raise RuntimeError(f"Mismatched test_idx_hash across ablation files: {hashes}")

    summary_by_pair: Dict[str, Dict] = {}
    for (lam, mu), recs in sorted(grouped.items()):
        recs = sorted(recs, key=lambda r: int(r["seed"]))
        ok_rows = []
        div_seeds = []
        for r in recs:
            if r.get("diverged"):
                div_seeds.append(int(r["seed"]))
                continue
            merged = {**r["audit"], **r["geometry"]}
            ok_rows.append(merged)
        pkey = f"lam={fmt_num(lam)}_mu={fmt_num(mu)}"
        entry = {
            "lam": lam,
            "mu_fid": mu,
            "seeds_ok": [int(r["seed"]) for r in recs if not r.get("diverged")],
            "seeds_diverged": div_seeds,
            "summary": summarize_rows(ok_rows, METRIC_KEYS, deterministic=False) if ok_rows else None,
        }
        summary_by_pair[pkey] = entry

    out_payload = {
        "test_idx_hash": next(iter(hashes)),
        "n_unit_files": len(files),
        "n_pairs": len(summary_by_pair),
        "pairs": summary_by_pair,
    }
    out_json = out_dir / "loss_ablation_summary.json"
    atomic_write_json(out_json, out_payload)
    print(f"[AGG] Merged {len(files)} units across {len(summary_by_pair)} (lam, mu) pairs -> {out_json}")

    lam_pts = sorted(
        [v for v in summary_by_pair.values() if abs(v["mu_fid"] - 0.1) < 1e-9 and v["summary"]],
        key=lambda v: v["lam"],
    )
    mu_pts = sorted(
        [v for v in summary_by_pair.values() if abs(v["lam"] - 2.0) < 1e-9 and v["summary"]],
        key=lambda v: v["mu_fid"],
    )
    if len(lam_pts) < 2 and len(mu_pts) < 2:
        print("[AGG] Not enough points yet to plot fig6_loss_ablation.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)

    def plot_row(ax_acc, ax_dist, pts, x_field: str, x_label: str, row_tag: str):
        if not pts:
            ax_acc.set_visible(False)
            ax_dist.set_visible(False)
            return
        xs = np.arange(len(pts))
        x_ticks = [fmt_num(p[x_field]) for p in pts]
        series = [
            ("mi_posthoc", "MI Utility (EEGNet)", "#1B5E20", "o", "-"),
            ("id_eegnet", "ID: EEGNet", "#1565C0", "s", "--"),
            ("id_shallow", "ID: ShallowConvNet", "#6A1B9A", "^", "--"),
            ("id_bp_lda", "ID: BP-LDA", "#EF6C00", "D", "-."),
            ("id_cov_lda", "ID: Cov-LDA", "#C62828", "v", "-"),
        ]
        for k, lbl, col, mk, ls in series:
            ym = [p["summary"][f"{k}_mean"] for p in pts]
            ys = [p["summary"][f"{k}_sd"] or 0.0 for p in pts]
            ax_acc.errorbar(xs, ym, yerr=ys, marker=mk, linestyle=ls, color=col, linewidth=1.9, capsize=3, label=lbl)
        ax_acc.set_xticks(xs)
        ax_acc.set_xticklabels(x_ticks)
        ax_acc.set_xlabel(x_label, fontsize=10)
        ax_acc.set_ylabel("Test Accuracy (%)", fontsize=10)
        ax_acc.set_ylim(0, 106)
        ax_acc.set_title(f"{row_tag} Utility vs. Cross-Family Identification", fontsize=10.5, fontweight="bold")
        ax_acc.grid(alpha=0.3)
        ax_acc.legend(fontsize=8, loc="best", ncol=2)

        nm = [p["summary"]["nmse_global_mean"] for p in pts]
        ns = [p["summary"]["nmse_global_sd"] or 0.0 for p in pts]
        rm = [p["summary"]["pearson_r_trial_mean"] for p in pts]
        rs = [p["summary"]["pearson_r_trial_sd"] or 0.0 for p in pts]
        ax_dist.errorbar(xs, nm, yerr=ns, marker="o", color="#B71C1C", linewidth=2.0, capsize=3, label="Global nMSE (left)")
        ax_dist.set_xticks(xs)
        ax_dist.set_xticklabels(x_ticks)
        ax_dist.set_xlabel(x_label, fontsize=10)
        ax_dist.set_ylabel("Global nMSE", color="#B71C1C", fontsize=10)
        ax_dist.tick_params(axis="y", labelcolor="#B71C1C")
        ax_dist.grid(alpha=0.3)

        ax2 = ax_dist.twinx()
        ax2.errorbar(xs, rm, yerr=rs, marker="s", linestyle="--", color="#0D47A1", linewidth=1.8, capsize=3, label="Pearson r (right)")
        ax2.set_ylabel("Trial Pearson r", color="#0D47A1", fontsize=10)
        ax2.set_ylim(-0.05, 1.05)
        ax2.tick_params(axis="y", labelcolor="#0D47A1")
        ax_dist.set_title(f"{row_tag} Signal Distortion & Correlation", fontsize=10.5, fontweight="bold")
        h1, l1 = ax_dist.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax_dist.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

    plot_row(axes[0, 0], axes[0, 1], lam_pts, "lam", r"Adversarial Weight $\lambda$ (fixed $\mu=0.1$)", "(a)")
    plot_row(axes[1, 0], axes[1, 1], mu_pts, "mu_fid", r"Fidelity Weight $\mu$ (fixed $\lambda=2.0$)", "(b)")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig6_loss_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig6_loss_ablation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[AGG] Saved {fig_dir / 'fig6_loss_ablation.png'} and .pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", default="/content/drive/MyDrive/eegmmidb_cache/runlevel_cache.npz")
    ap.add_argument("--audit-json", default="/content/drive/MyDrive/eegmmidb_cache/trial_level_matched_3seed_audit.json")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/journal_ext_ablation")
    ap.add_argument("--ckpt-dir", default=None, help="Optional checkpoint dir (defaults to <work-dir>/checkpoints)")
    ap.add_argument("--sweep", choices=list(SWEEP_PRESETS.keys()), default="all_new")
    ap.add_argument("--pairs", nargs="+", default=None, help="Explicit lam:mu pairs, e.g. 0.0:0.1 5.0:0.1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--gate-tol", type=float, default=0.2)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (work_dir / "checkpoints")
    units_dir = work_dir / "ablation_units"
    res_dir = work_dir / "results"
    fig_dir = work_dir / "figures"
    units_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        aggregate_and_plot(units_dir, res_dir, fig_dir)
        return

    pairs = parse_pairs(args.sweep, args.pairs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ABLATION] pairs={pairs} | seeds={args.seeds} | work_dir={work_dir} | dev={device}")

    Xs_base, Y_MI, Y_ID, n_id, excluded, test_hash = load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    n_tr, n_val, n_te = len(Y_ID["tr"]), len(Y_ID["val"]), len(Y_ID["te"])
    audit_ref = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    ref_s0 = audit_ref["per_seed"][str(audit_ref["seeds"][0])]
    paper_bp_raw = ref_s0["Raw Baseline"]["id_bp_lda"]
    paper_cov_ea = ref_s0["EA Only"]["id_cov_lda"]
    assert (n_id, n_tr, n_val, n_te) == (
        audit_ref["n_subjects"], audit_ref["n_train"], audit_ref["n_val"], audit_ref["n_test"]
    ), f"Split mismatch: {(n_id, n_tr, n_val, n_te)}"

    mu_x = Xs_base["tr"].mean(axis=(0, 2), keepdims=True)
    sd_x = Xs_base["tr"].std(axis=(0, 2), keepdims=True) + 1e-6
    Xraw_tr = ((Xs_base["tr"] - mu_x) / sd_x).astype(np.float32)
    Xraw_te = ((Xs_base["te"] - mu_x) / sd_x).astype(np.float32)
    bp_raw = eval_lda(extract_bp(Xraw_tr, FS), Y_ID["tr"], extract_bp(Xraw_te, FS), Y_ID["te"])
    del Xraw_tr, Xraw_te
    gc.collect()

    Xs_ea = {k: v.copy() for k, v in Xs_base.items()}
    del Xs_base
    gc.collect()
    ea_inplace(Xs_ea, Y_ID)

    cov_ea = eval_lda(extract_log_cov(Xs_ea["tr"]), Y_ID["tr"], extract_log_cov(Xs_ea["te"]), Y_ID["te"])
    gate_ok = abs(bp_raw - paper_bp_raw) <= args.gate_tol and abs(cov_ea - paper_cov_ea) <= args.gate_tol
    print(f"[STEP 0 GATE] Raw BP-LDA={bp_raw:.2f}% (ref {paper_bp_raw}%) | EA Cov-LDA={cov_ea:.2f}% (ref {paper_cov_ea}%) | hash={test_hash}")
    if not gate_ok and not args.force:
        sys.exit("[ABORT] Step 0 gate FAILED.")
    print("[STEP 0 GATE] PASSED!")

    total_units = len(pairs) * len(args.seeds)
    done_idx = 0
    for lam, mu_fid in pairs:
        for seed in args.seeds:
            done_idx += 1
            out_path = units_dir / unit_filename(lam, mu_fid, args.epochs, seed)
            if out_path.exists() and not args.force:
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                if prev.get("test_idx_hash") == test_hash:
                    print(f"[{done_idx}/{total_units}] SKIP cached {out_path.name}")
                    continue

            t0 = time.time()
            ck_path = ckpt_dir / f"res_san_lam{float(lam)}_mu{float(mu_fid)}_ep{args.epochs}_seed{seed}.pt"
            print(f"\n[{done_idx}/{total_units}] START lam={lam} mu={mu_fid} seed={seed}")
            Xsan = train_or_load_sanitizer(
                Xs_ea, Y_MI, Y_ID, n_id, lam, mu_fid, seed, args.epochs, ck_path, test_hash, device
            )

            finite_ok = all(bool(np.isfinite(Xsan[k]).all()) for k in ("tr", "val", "te"))
            if not finite_ok:
                rec = {
                    "lam": float(lam),
                    "mu_fid": float(mu_fid),
                    "epochs": int(args.epochs),
                    "seed": int(seed),
                    "test_idx_hash": test_hash,
                    "diverged": True,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "audit": None,
                    "geometry": None,
                }
                atomic_write_json(out_path, rec)
                print(f"  [WARN] Non-finite sanitizer output (diverged) -> saved {out_path.name}")
                del Xsan
                gc.collect()
                continue

            audit_res = run_audit(Xs_ea, Xsan, Y_MI, Y_ID, n_id, seed, device)
            geom_res, _ = geom_metrics(
                extract_log_cov(Xsan["tr"]), Y_ID["tr"], extract_log_cov(Xsan["te"]), Y_ID["te"], keep_dists=False
            )
            dist_tr = distortion_metrics(Xs_ea["tr"], Xsan["tr"])
            rec = {
                "lam": float(lam),
                "mu_fid": float(mu_fid),
                "epochs": int(args.epochs),
                "seed": int(seed),
                "test_idx_hash": test_hash,
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "diverged": False,
                "elapsed_sec": round(time.time() - t0, 1),
                "distortion_tr": dist_tr,
                "audit": audit_res,
                "geometry": geom_res,
            }
            atomic_write_json(out_path, rec)
            print(
                f"  [DONE {rec['elapsed_sec']}s] MI={audit_res['mi_posthoc']} | "
                f"EEG={audit_res['id_eegnet']} Shl={audit_res['id_shallow']} "
                f"BP={audit_res['id_bp_lda']} Cov={audit_res['id_cov_lda']} | "
                f"nMSE={audit_res['nmse_global']} r={audit_res['pearson_r_trial']} | "
                f"lda_r={geom_res['lda_inter_intra_ratio']} sil={geom_res['lda_silhouette']}"
            )
            del Xsan
            torch.cuda.empty_cache()
            gc.collect()

    aggregate_and_plot(units_dir, res_dir, fig_dir)


if __name__ == "__main__":
    main()
