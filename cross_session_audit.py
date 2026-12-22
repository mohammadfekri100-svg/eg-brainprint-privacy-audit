#!/usr/bin/env python3
"""Cross-session brainprint audit (reuses models from scripts/journal_core.py).

One training set (2/3 of the source session) is tested on:
  within = held-out 1/3 of the SAME session, cross = the OTHER session.
Run from the repository's scripts/ folder, or pass --repo-scripts.
"""
import argparse, gc, json, shutil, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="Lee2019_MI", choices=["Lee2019_MI", "BNCI2014_001", "synthetic"])
ap.add_argument("--out", default="/content/drive/MyDrive/cross_session")
ap.add_argument("--repo-scripts", default=".")
ap.add_argument("--raw-dir", default="/content/raw_eeg")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
ap.add_argument("--sources", type=int, nargs="+", default=[0, 1], help="source session index")
ap.add_argument("--subjects", type=int, default=0, help="0 = all")
ap.add_argument("--epochs-san", type=int, default=60)
ap.add_argument("--epochs-att", type=int, default=45)
ap.add_argument("--ea-ref", default="train", choices=["train", "session"],
                help="test-session EA matrix: from source-train (paper) or from the target session itself")
args = ap.parse_args()

sys.path.insert(0, str(Path(args.repo_scripts).resolve()))
import torch, torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import journal_core as jc

OUT = Path(args.out) / f"{args.dataset}_ea-{args.ea_ref}"
CACHE = Path(args.out) / "cache" / args.dataset
OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_subjects():
    """Return X [N,C,640] in microvolts, subject, session (0/1), MI label."""
    if args.dataset == "synthetic":
        r = np.random.default_rng(0)
        mix = r.normal(size=(4, 8, 8)) * 0.3 + np.eye(8)
        X = np.stack([mix[s] @ r.normal(size=(8, 640)) for s in range(4) for _ in range(48)]).astype(np.float32)
        s = np.repeat(np.arange(4), 48)
        return X, s, np.tile(np.repeat([0, 1], 24), 4), np.tile([0, 1], 96)

    import os
    os.environ["MNE_DATA"] = args.raw_dir
    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    from moabb import datasets
    from moabb.paradigms import LeftRightImagery
    ds = getattr(datasets, args.dataset)()
    par = LeftRightImagery(fmin=1, fmax=40, resample=160)
    subs = ds.subject_list[: args.subjects or None]
    parts = []
    for n, sub in enumerate(subs):
        f = CACHE / f"sub{sub:03d}.npz"
        if not f.exists():
            X, lab, meta = par.get_data(dataset=ds, subjects=[sub])
            names = sorted(meta["session"].unique())
            assert len(names) == 2 and X.shape[2] >= 640, (names, X.shape)
            np.savez(f.with_suffix(".tmp.npz"), X=X[:, :, :640].astype(np.float32),
                     ses=np.array([names.index(v) for v in meta["session"]]),
                     mi=(np.asarray(lab) == "right_hand").astype(np.int64))
            f.with_suffix(".tmp.npz").rename(f)
            if args.dataset == "Lee2019_MI":   # free disk: raw files are ~65 GB in total
                for m in Path(args.raw_dir).rglob("*.mat"):
                    m.unlink()
        d = np.load(f)
        parts.append((d["X"], np.full(len(d["mi"]), n), d["ses"], d["mi"]))
        print(f"[data] subject {sub}: {len(d['mi'])} trials", flush=True)
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def whitener(x, eps=1e-5):
    R = np.einsum("nct,ndt->cd", x, x, dtype=np.float64) / (len(x) * x.shape[2])
    R += eps * np.trace(R) / len(R) * np.eye(len(R))
    w, U = np.linalg.eigh(R)
    return (U * np.maximum(w, eps * w.max()) ** -0.5) @ U.T


def apply_ea(Xs, Ys):
    out = {k: np.empty_like(v) for k, v in Xs.items()}
    for s in np.unique(Ys["tr"]):
        W = whitener(Xs["tr"][Ys["tr"] == s])
        for k, v in Xs.items():
            m = Ys[k] == s
            Wk = whitener(v[m]) if (k == "cross" and args.ea_ref == "session") else W
            out[k][m] = np.einsum("cd,ndt->nct", Wk, v[m])
    return out


def attack_nn(cls, X, Y, n_cls, seed):
    """Same recipe as jc.eval_posthoc_nn, but scores both test sets with one model."""
    jc.set_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(X["tr"]), torch.from_numpy(Y["tr"])), batch_size=64, shuffle=True)
    model = cls(jc.N_CH, jc.N_T, n_cls).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_att)

    def acc(k):
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(torch.from_numpy(X[k][i:i + 256]).to(DEV)).argmax(1).cpu()
                           for i in range(0, len(X[k]), 256)]).numpy()
        return float((p == Y[k]).mean() * 100)

    best, state = -1, None
    for _ in range(args.epochs_att):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            F.cross_entropy(model(xb.to(DEV)), yb.to(DEV)).backward()
            opt.step()
        sch.step()
        v = acc("val")
        if v > best:
            best, state = v, {k: t.cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return {k: acc(k) for k in ("within", "cross")}


def attack_lda(feat, X, Y):
    """LDA accuracy plus 95% bootstrap CI over SUBJECTS."""
    ftr, out, rng = feat(X["tr"]), {}, np.random.default_rng(0)
    for k in ("within", "cross"):
        acc, clf, Z = jc.fit_eval_lda(ftr, Y["tr"], feat(X[k]), Y[k])
        hit = clf.predict(Z) == Y[k]
        per = np.array([hit[Y[k] == s].mean() for s in np.unique(Y[k])]) * 100
        boot = per[rng.integers(0, len(per), (2000, len(per)))].mean(1)
        out[k] = acc
        out[k + "_ci95"] = np.percentile(boot, [2.5, 97.5]).round(2).tolist()
    return out


def bandpass(x):
    sos = butter(4, [8, 30], "bandpass", fs=160, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


X, sub, ses, mi = load_subjects()
jc.N_CH, jc.N_T = X.shape[1], X.shape[2]
n_id = int(sub.max()) + 1
print(f"[data] {X.shape}, subjects={n_id}, chance={100 / n_id:.2f}%, device={DEV}")

for src in args.sources:
    for seed in args.seeds:
        res_path = OUT / f"src{src}_seed{seed}_n{n_id}_ep{args.epochs_san}-{args.epochs_att}.json"
        if res_path.exists():
            print("[skip]", res_path.name); continue
        si = np.where(ses == src)[0]
        strat = sub[si] * 2 + mi[si]
        trv, within = train_test_split(si, test_size=1 / 3, stratify=strat, random_state=seed)
        tr, val = train_test_split(trv, test_size=0.125, stratify=sub[trv] * 2 + mi[trv], random_state=seed)
        idx = {"tr": tr, "val": val, "within": within, "cross": np.where(ses != src)[0]}
        Ys = {k: sub[i].astype(np.int64) for k, i in idx.items()}
        Ym = {k: mi[i].astype(np.int64) for k, i in idx.items()}
        base = {k: X[i] for k, i in idx.items()}

        mu = base["tr"].mean(axis=(0, 2), keepdims=True)
        sd = base["tr"].std(axis=(0, 2), keepdims=True) + 1e-6
        ea = apply_ea(base, Ys)
        # journal_core expects a "te" key; it is only an alias of "within"
        ein = {**ea, "te": ea["within"]}
        yi, ym = {**Ys, "te": Ys["within"]}, {**Ym, "te": Ym["within"]}
        ck = OUT / f"san_src{src}_seed{seed}_n{n_id}_ep{args.epochs_san}.pt"
        san = jc.train_or_load_sanitizer(ein, ym, yi, n_id, 2.0, 0.1, seed, args.epochs_san, ck,
                                         f"{args.dataset}-{src}-{seed}-{n_id}", DEV)
        nmse = {k: jc.distortion_metrics(ea[k], san[k])["nmse_global"] for k in ea}
        noise = {k: jc.match_noise_nmse(ea[k], nmse[k], seed=seed * 10 + i, mode="band", fs=160.0)[0]
                 for i, k in enumerate(ea)}
        conds = {"raw": {k: ((v - mu) / sd).astype(np.float32) for k, v in base.items()},
                 "ea": ea, "ea_san": {k: san[k] for k in ea}, "ea_noise": noise}

        res = {"source_session": src, "seed": seed, "n_subjects": n_id, "ea_ref": args.ea_ref,
               "n_trials": {k: len(i) for k, i in idx.items()}, "nmse": nmse, "conditions": {}}
        for name, Xc in conds.items():
            Xc = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in Xc.items()}
            bp830 = {k: bandpass(v) for k, v in Xc.items()}
            r = {"mi_eegnet": attack_nn(jc.EEGNet, Xc, Ym, 2, seed),
                 "id_eegnet": attack_nn(jc.EEGNet, Xc, Ys, n_id, seed),
                 "id_shallow": attack_nn(jc.ShallowConvNet, Xc, Ys, n_id, seed),
                 "id_bp_lda": attack_lda(jc.extract_bp, Xc, Ys),
                 "id_cov_lda": attack_lda(jc.extract_log_cov, Xc, Ys),
                 "id_eegnet_8_30": attack_nn(jc.EEGNet, bp830, Ys, n_id, seed),
                 "id_cov_lda_8_30": attack_lda(jc.extract_log_cov, bp830, Ys)}
            res["conditions"][name] = r
            print(f"src={src} seed={seed} {name}: " + " | ".join(
                f"{a} {v['within']:.1f}/{v['cross']:.1f}" for a, v in r.items()), flush=True)
            gc.collect(); torch.cuda.empty_cache()
        res_path.write_text(json.dumps(res, indent=2))

# summary: average the two directions within each seed, then mean/SD over seeds
runs = [json.loads(p.read_text()) for p in OUT.glob(f"src*_n{n_id}_ep{args.epochs_san}-{args.epochs_att}.json")]
lines = ["condition,attacker,within_mean,within_sd,cross_mean,cross_sd,n_seeds"]
for c in runs[0]["conditions"]:
    for a in runs[0]["conditions"][c]:
        row, seeds = [c, a], sorted({r["seed"] for r in runs})
        for k in ("within", "cross"):
            v = [np.mean([r["conditions"][c][a][k] for r in runs if r["seed"] == s]) for s in seeds]
            row += [f"{np.mean(v):.2f}", f"{np.std(v, ddof=1):.2f}" if len(v) > 1 else ""]
        lines.append(",".join(row + [str(len(seeds))]))
(OUT / "summary.csv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
