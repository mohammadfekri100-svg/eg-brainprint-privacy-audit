#!/usr/bin/env python3
"""Read-only audit of existing results. Writes ONLY to results/low_cost_audit/ and
docs/LOW_COST_STATISTICAL_AUDIT.md (refuses to overwrite the doc). No training."""
import ast, csv, json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/low_cost_audit"
DOC = ROOT / "docs/LOW_COST_STATISTICAL_AUDIT.md"
IDA = ["id_eegnet", "id_shallow", "id_bp_lda", "id_cov_lda", "id_eegnet_8_30", "id_cov_lda_8_30"]
FILES = ["run_level_3seed_audit.json", "trial_level_matched_3seed_audit.json",
         "adaptive_attackers_canonical.json", "cov_geometry_canonical.json",
         "noise_control_ea_band_run_3seed.json", "noise_control_ea_band_3seed.json"]
SUBJ_TOKENS = ("per_subject", "subject_acc", "subj", "pred", "logit", "ci95", "boot")
md = []


def stats(v):
    v = np.asarray(v, float)
    return {"values": [round(float(x), 4) for x in v], "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max())}


def walk(o, path=""):
    """Yield (path, leaf) for every scalar / numeric list."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list) and o and all(isinstance(x, (int, float)) for x in o):
        yield path, o
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, o


def inventory():
    md.append("## 1. Inventory of existing result files\n")
    for name in FILES:
        p = ROOT / "results" / name
        if not p.exists():
            md.append(f"- `{name}`: **NOT FOUND**"); continue
        obj = json.loads(p.read_text())
        leaves = list(walk(obj))
        seed3 = [(q, l) for q, l in leaves if isinstance(l, list) and len(l) == 3]
        subj = sorted({q for q, _ in leaves if any(t in q.lower() for t in SUBJ_TOKENS)})
        top = list(obj)[:12] if isinstance(obj, dict) else type(obj).__name__
        md.append(f"- `{name}`: top-level {top}; {len(leaves)} leaves; "
                  f"{len(seed3)} numeric lists of length 3 (candidate seed-level values); "
                  f"{len(subj)} paths whose name suggests subject-level/CI/prediction data.")
        for q in subj[:15]:
            md.append(f"    - subject-like path: `{q}`")
        for q, l in seed3[:10]:
            md.append(f"    - 3-value list: `{q}` = {l}  (verify these are seeds before using)")
    md.append("")


def cross_session():
    d = ROOT / "results/cross_session/Lee2019_MI_ea-train"
    files = sorted(d.glob("src*_n54_ep60-45.json"))
    md.append("## 2-3. Lee2019_MI cross-session (seed-level values and existing bootstrap CIs)\n")
    md.append(f"Input files ({len(files)}): " + ", ".join(f"`{f.name}`" for f in files) + "\n")
    if len(files) != 6:
        md.append("**Expected 6 files; analysis skipped.**\n"); return
    runs = [json.loads(f.read_text()) for f in files]
    seeds = sorted({r["seed"] for r in runs})
    rows, cis = [], []
    for c in runs[0]["conditions"]:
        atts = list(runs[0]["conditions"][c])
        for split in ("within", "cross"):
            for a in atts + ["WORST_CASE_ID"]:
                per_seed = []
                for s in seeds:
                    rs = [r for r in runs if r["seed"] == s]
                    if a == "WORST_CASE_ID":
                        vals = [max(r["conditions"][c][x][split] for x in IDA) for r in rs]
                    else:
                        vals = [r["conditions"][c][a][split] for r in rs]
                    per_seed.append(np.mean(vals))   # average of the 2 directions, as in the paper
                st = stats(per_seed)
                rows.append([c, split, a, *st["values"], round(st["mean"], 2), round(st["sd"], 2),
                             round(st["min"], 2), round(st["max"], 2)])
            for a in atts:
                for r in runs:
                    ci = r["conditions"][c][a].get(f"{split}_ci95")
                    if ci:
                        cis.append([c, split, a, r["source_session"], r["seed"],
                                    round(r["conditions"][c][a][split], 2), ci[0], ci[1]])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cross_session_seed_level.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "split", "attacker"] + [f"seed{s}" for s in seeds] +
                   ["mean", "sd_ddof1", "min", "max"])
        w.writerows(rows)
    with open(OUT / "cross_session_existing_ci95.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "split", "attacker", "source_session", "seed", "acc", "ci_lo", "ci_hi"])
        w.writerows(cis)
    have_ci = sorted({x[2] for x in cis})
    no_ci = sorted({a for a in runs[0]["conditions"]["raw"]} - set(have_ci))
    md.append("Seed-level table written to `results/low_cost_audit/cross_session_seed_level.csv` "
              "(each seed value = mean of the two transfer directions; SD uses ddof=1; "
              "this SD is seed variability, NOT a confidence interval).\n")
    md.append(f"Existing subject-bootstrap CIs (per run = one source session and one seed, "
              f"{len(cis)} entries) exist only for: {have_ci}. They are in "
              "`cross_session_existing_ci95.csv` and are deliberately NOT averaged across runs.\n")
    md.append(f"No CI stored for: {no_ci} and for Worst-Case ID (a max over attackers).\n")
    md.append("Bootstrap implementation (`attack_lda`): resamples SUBJECTS (per-subject accuracy vector, "
              "2000 draws, `default_rng(0)` shared across the within and cross calls), CI = 2.5/97.5 percentiles. "
              "Per-subject accuracies are not saved, so paired between-condition bootstrap is impossible "
              "from stored results.\n")


def noise_compare():
    md.append("## 5. Noise-control provenance comparison\n")
    toks = ("split", "seed", "target", "nmse", "realized", "protocol", "ref", "sanitizer",
            "level", "hash", "n_train", "n_test", "ckpt", "mode", "note", "desc")
    data = {}
    for name in FILES[4:]:
        p = ROOT / "results" / name
        if p.exists():
            data[name] = {q: l for q, l in walk(json.loads(p.read_text()))
                          if any(t in q.lower() for t in toks)}
    if len(data) < 2:
        md.append("One or both files missing.\n"); return
    (n1, d1), (n2, d2) = data.items()
    keys = sorted(set(d1) | set(d2))
    md.append(f"| path | `{n1}` | `{n2}` |\n|---|---|---|")
    for k in keys:
        a, b = d1.get(k, "—"), d2.get(k, "—")
        md.append(f"| `{k}` | {a} | {b} |")
    md.append("\nInterpretation must be done by a human: equal fields support equivalence, "
              "differing split/hash/target/sanitizer fields mean DIFFERENT protocols; do not pool.\n")


def tangent():
    md.append("## 6. Tangent-space probe assessment\n")
    p = ROOT / "scripts/tangent_dispersion_probe.py"
    if not p.exists():
        md.append("File not found.\n"); return
    src = p.read_text()
    tree = ast.parse(src)
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    flags = {t: bool(re.search(t, src)) for t in
             ["LinearDiscriminantAnalysis", "LDA", r"\.fit\(", r"\.predict\(", "train_test_split",
              "accuracy", "MDM", "Riemann", "load_subjects|np\\.load|json\\.load", "default_rng"]}
    md.append(f"Functions: {funcs}\n")
    md.append("Pattern presence: " + ", ".join(f"`{k}`={v}" for k, v in flags.items()) + "\n")
    real = flags[r"\.fit\("] and flags[r"\.predict\("] and flags["train_test_split"]
    md.append("Verdict: " + ("contains classifier-like calls; inspect manually." if real else
              "no classifier fit/predict or train/test split detected: it is NOT an attacker and "
              "must not be reported as one.") + "\n")


def main():
    if DOC.exists():
        raise SystemExit(f"{DOC} exists; refusing to overwrite. Move it first.")
    md.append("# Low-cost statistical audit (generated by scripts/analyze_existing_results.py)\n")
    md.append("No training, no new seeds. Inputs are read from `results/`; outputs go to "
              "`results/low_cost_audit/`.\n")
    inventory(); cross_session(); noise_compare(); tangent()
    md.append("## 7-8. Recommendations and limitations (fill in after reading the above)\n")
    md.append("- Seed-level SD is training variability, not subject-level uncertainty; never call it a 95% CI.\n"
              "- Subject-level CIs exist only where listed in section 2-3. Neural attackers and Worst-Case ID "
              "need stored per-subject predictions (new inference runs) for CIs or paired tests.\n")
    DOC.parent.mkdir(exist_ok=True)
    DOC.write_text("\n".join(md))
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()