import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"

def fmt(d, key, dec=2):
    m = d.get(f"{key}_mean")
    s = d.get(f"{key}_sd")
    if m is None:
        return "--"
    if s is None:
        return f"${m:.{dec}f}$"
    return f"${m:.{dec}f} \\pm {s:.{dec}f}$"

# 1) Step 2: Adaptive & Multi-Trial Attackers table
adap = json.loads((RESULTS / "adaptive_attackers_canonical.json").read_text(encoding="utf-8"))
asum = adap["summary"]
rows_s2 = [
    ("ea_only", "EA Only"),
    ("ea_multiadv", "EA + Multi-Adv"),
    ("matched_noise", "Matched Noise"),
    ("noise_nmse4", "Noise ($\\mathrm{nMSE}=4$)"),
    ("noise_nmse16", "Noise ($\\mathrm{nMSE}=16$)"),
]
cols_s2 = [
    "standard.id_eegnet",
    "bp_8_30.id_eegnet",
    "fusion.eegnet.K10",
    "fusion.shallow.K10",
    "standard.id_bp_lda",
    "fusion.bp_lda.K10",
    "standard.id_cov_lda",
    "fb_cov_lda.id_fb_cov_lda",
    "fusion.fb_cov_lda.K10",
]

lines_s2 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Three-seed adaptive and multi-trial privacy audit on the canonical 106-subject split (\texttt{hash=de3f2769769548a4}; mean $\pm$ SD across seeds $\{42,123,456\}$). Preprocessing (\texttt{bp\_8\_30}, \texttt{pca32}) and filter-bank (\texttt{FB-Cov-LDA}) are fit on \texttt{tr} only. Multi-trial fusion ($K=10$) represents an \emph{oracle-linked session upper bound} assuming the adversary knows which test trials belong to the same subject. Uses retrained 3-seed sanitizer checkpoints ($\mathrm{nMSE}=3.33\pm0.73$); ``--'' indicates neural attackers not run on fixed-nMSE anchors.}",
    r"\label{tab:adaptive_attackers}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lccccccccc}",
    r"\toprule",
    r"Condition & Std EEGNet & \texttt{bp\_8\_30} EEGNet & $K{=}10$ EEGNet & $K{=}10$ Shallow & Std BP-LDA & $K{=}10$ BP-LDA & Std Cov-LDA & FB-Cov ($K{=}1$) & $K{=}10$ FB-Cov \\",
    r"\midrule",
]
for key, label in rows_s2:
    s = asum[key]
    vals = " & ".join(fmt(s, c, 2) for c in cols_s2)
    lines_s2.append(f"{label} & {vals} \\\\")
lines_s2 += [
    r"\bottomrule",
    r"\end{tabular}}",
    r"\end{table*}",
]
(PAPER / "tab_adaptive.tex").write_text("\n".join(lines_s2) + "\n", encoding="utf-8")

# 2) Step 3: Loss Ablation table
ab = json.loads((RESULTS / "loss_ablation_summary.json").read_text(encoding="utf-8"))
pairs = ab["pairs"]
lam_keys = ["lam=0_mu=0.1", "lam=0.5_mu=0.1", "lam=1_mu=0.1", "lam=5_mu=0.1", "lam=10_mu=0.1"]
mu_keys  = ["lam=2_mu=0", "lam=2_mu=0.01", "lam=2_mu=1", "lam=2_mu=5"]

def ab_row(k):
    p = pairs[k]
    s = p["summary"]
    lbl = f"$({p['lam']:g},\\,{p['mu_fid']:g})$"
    nmse_str = f"${s['nmse_global_mean']:.1f} \\pm {s['nmse_global_sd']:.1f}$" if s["nmse_global_mean"] > 100 else fmt(s, "nmse_global", 2)
    return " & ".join([
        lbl,
        fmt(s, "mi_posthoc", 2),
        fmt(s, "id_eegnet", 2),
        fmt(s, "id_shallow", 2),
        fmt(s, "id_bp_lda", 2),
        fmt(s, "id_cov_lda", 2),
        nmse_str,
        fmt(s, "pearson_r_trial", 3),
        fmt(s, "lda_inter_intra_ratio", 2),
        fmt(s, "knn1_acc", 2),
    ]) + r" \\"

lines_s3 = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Three-seed loss ablation over adversarial weight $\lambda$ ($\mu=0.1$) and fidelity weight $\mu$ ($\lambda=2.0$) on the canonical 106-subject split (\texttt{hash=de3f2769769548a4}, 27 runs; mean $\pm$ SD across seeds $\{42,123,456\}$). Across the entire $(\lambda,\mu)$ grid---including complete waveform collapse at $\mu=0$---mean Cov-LDA remains $\ge 97.75\%$. Reference point $(2.0, 0.1)^\dagger$ is taken from the Step~1 retrained checkpoints ($\mathrm{nMSE}=3.33\pm0.73$); $(2,0)$ exhibits heavy-tailed nMSE across seeds.}",
    r"\label{tab:loss_ablation}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lccccccccc}",
    r"\toprule",
    r"$(\lambda, \mu)$ & MI (\%) & EEGNet (\%) & Shallow (\%) & BP-LDA (\%) & Cov-LDA (\%) & nMSE & $r$ & $\mathrm{LDA}_r$ & 1-NN (\%) \\",
    r"\midrule",
    r"\multicolumn{10}{l}{\textit{$\lambda$-sweep ($\mu = 0.1$)}} \\",
]
for k in lam_keys:
    lines_s3.append(ab_row(k))
ref_row = r"$(2.0,\,0.1)^\dagger$ & $79.11 \pm 0.40$ & $12.45 \pm 4.02$ & $34.60 \pm 9.02$ & $98.27 \pm 2.17$ & $99.66 \pm 0.15$ & $3.33 \pm 0.73$ & $0.392 \pm 0.018$ & $1.98 \pm 0.07$ & $62.12 \pm 0.61$ \\"
lines_s3 += [
    r"\midrule",
    r"\multicolumn{10}{l}{\textit{Reference operating point (Step~1 checkpoints)}} \\",
    ref_row,
    r"\midrule",
    r"\multicolumn{10}{l}{\textit{$\mu$-sweep ($\lambda = 2.0$)}} \\",
]
for k in mu_keys:
    lines_s3.append(ab_row(k))
lines_s3 += [
    r"\bottomrule",
    r"\end{tabular}}",
    r"\end{table*}",
]
(PAPER / "tab_ablation.tex").write_text("\n".join(lines_s3) + "\n", encoding="utf-8")
print("Generated paper/tab_adaptive.tex and paper/tab_ablation.tex successfully.")
