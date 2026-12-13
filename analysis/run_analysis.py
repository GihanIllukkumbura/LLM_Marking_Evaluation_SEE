"""Evaluation protocol analysis for LLM marking. Usage:
  python3 run_analysis.py --data data/marking_data.csv --out ../02_anonymised_manuscript --delta 0.25
Required columns: response_id, question_id, subgroup, m1, m2, llm1, llm2, llm3 (scores 0-5).
Writes tables/tab_agreement.tex, tab_fairness.tex, tab_decision.tex, figures/fig2_bland_altman.png, results_summary.json.
Decision thresholds follow Table 1 of the manuscript; change them here only BEFORE looking at results."""
import argparse, json, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from icc_utils import icc_a1, icc_point, qwk

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--delta", type=float, required=True, help="equivalence margin in score points, fixed before marking")
ap.add_argument("--noninf", type=float, default=0.05); ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args(); rng = np.random.default_rng(2026)
df = pd.read_csv(a.data).dropna(subset=["m1", "m2", "llm1", "llm2", "llm3"]).reset_index(drop=True)
df["cons"] = (df.m1 + df.m2) / 2; df["llm"] = df["llm1"]; df["llm_mean3"] = df[["llm1", "llm2", "llm3"]].mean(axis=1); df["diff"] = df.llm - df.cons  # primary LLM score = single run, comparable with a single human rating
tab = os.path.join(a.out, "tables"); fig = os.path.join(a.out, "figures"); os.makedirs(tab, exist_ok=True); os.makedirs(fig, exist_ok=True)
n = len(df)

def pair_icc(x, y): return icc_a1(np.c_[x, y])
rows = {"LLM vs marker 1": pair_icc(df.llm, df.m1), "LLM vs marker 2": pair_icc(df.llm, df.m2), "Marker 1 vs marker 2": pair_icc(df.m1, df.m2)}
q = {"LLM vs marker 1": qwk(df.llm, df.m1), "LLM vs marker 2": qwk(df.llm, df.m2), "Marker 1 vs marker 2": qwk(df.m1, df.m2), "LLM vs consensus": qwk(df.llm, df.cons)}
icc_cons = pair_icc(df.llm, df.cons)

# non-inferiority: mean(LLM-human ICCs) minus human-human ICC, bootstrap over responses
def ni_stat(d):
    return (icc_point(np.c_[d.llm, d.m1]) + icc_point(np.c_[d.llm, d.m2])) / 2 - icc_point(np.c_[d.m1, d.m2])
ni_obs = ni_stat(df); boots = [ni_stat(df.iloc[rng.integers(0, n, n)]) for _ in range(a.nboot)]
ni_lo, ni_hi = np.percentile(boots, [2.5, 97.5])
qb = [qwk(df.llm.values[i], df.cons.values[i]) for i in (rng.integers(0, n, n) for _ in range(a.nboot))]
q_lo, q_hi = np.percentile(qb, [2.5, 97.5])

# Bland-Altman against consensus
md, sd = df["diff"].mean(), df["diff"].std(ddof=1); loa = (md - 1.96 * sd, md + 1.96 * sd)

# stability across runs
runs = df[["llm1", "llm2", "llm3"]].values; st_icc = icc_a1(runs)
bands = np.floor(runs + 0.5).clip(0, 5); band_change = float((bands.max(1) != bands.min(1)).mean())

# fairness: subgroup contrasts vs largest group, mixed model with random intercept for question
ref = df.subgroup.value_counts().index[0]; groups = [g for g in df.subgroup.unique() if g != ref]
mm = smf.mixedlm("diff ~ C(subgroup, Treatment(reference=ref))", df, groups=df["question_id"]).fit(reml=True)
fair = []
for g in groups:
    name = [p for p in mm.params.index if f"[T.{g}]" in p][0]
    b, se = mm.params[name], mm.bse[name]; lo90, hi90 = b - 1.645 * se, b + 1.645 * se
    p_lo = 1 - stats.norm.cdf((b + a.delta) / se); p_hi = stats.norm.cdf((b - a.delta) / se)  # TOST p-values
    fair.append(dict(group=g, n=int((df.subgroup == g).sum()), diff=b, lo90=lo90, hi90=hi90, p_tost=max(p_lo, p_hi), equiv=bool(lo90 > -a.delta and hi90 < a.delta)))
order = np.argsort([f["p_tost"] for f in fair]); m = len(fair); holm = {}; run_max = 0
for rank, idx in enumerate(order):
    run_max = max(run_max, min(1, (m - rank) * fair[idx]["p_tost"])); holm[idx] = run_max
for i, f in enumerate(fair): f["p_holm"] = holm[i]
overall_equiv = (md - 1.645 * sd / np.sqrt(n) > -a.delta) and (md + 1.645 * sd / np.sqrt(n) < a.delta)

# decisions
u1 = icc_cons[0] >= 0.70 and q["LLM vs consensus"] >= 0.70
u2 = u1 and ni_lo > -a.noninf and overall_equiv
u3 = u2 and all(f["equiv"] for f in fair) and st_icc[0] >= 0.90 and band_change < 0.10
dec = [("Feedback only", u1), ("Second marker for moderation", u2), ("Sole summative marker", u3)]

def f2(x): return f"{x:.2f}"
with open(os.path.join(tab, "tab_agreement.tex"), "w") as f:
    f.write("\\begin{table}[t]\\caption{Agreement statistics ($N=%d$ responses). ICC: two-way random effects, single rater, absolute agreement, with 95\\%% CI. QWK: quadratic-weighted kappa on rounded bands. Mean bias and limits of agreement are LLM minus consensus (score points).}\\label{tab:agreement}\n\\small\\begin{tabular}{lcc}\\toprule\nComparison & ICC (95\\%% CI) & QWK \\\\\\midrule\n" % n)
    for k_, (i, lo, hi) in rows.items(): f.write("%s & %s [%s, %s] & %s \\\\\n" % (k_, f2(i), f2(lo), f2(hi), f2(q[k_])))
    f.write("LLM vs consensus & %s [%s, %s] & %s [%s, %s] \\\\\n" % (f2(icc_cons[0]), f2(icc_cons[1]), f2(icc_cons[2]), f2(q["LLM vs consensus"]), f2(q_lo), f2(q_hi)))
    f.write("\\midrule\nNon-inferiority: mean LLM--human ICC minus human--human ICC & \\multicolumn{2}{c}{%s [%s, %s]} \\\\\n" % (f2(ni_obs), f2(ni_lo), f2(ni_hi)))
    f.write("Mean bias [95\\%% limits of agreement] & \\multicolumn{2}{c}{%s [%s, %s]} \\\\\n\\bottomrule\\end{tabular}\\end{table}\n" % (f2(md), f2(loa[0]), f2(loa[1])))
with open(os.path.join(tab, "tab_fairness.tex"), "w") as f:
    f.write("\\begin{table}[t]\\caption{Subgroup contrasts in LLM-minus-consensus score relative to the reference group (%s). 90\\%% CI used for two one-sided tests; margin $\\delta=%.2f$ points. Holm-adjusted TOST $p$-values.}\\label{tab:fairness}\n\\small\\begin{tabular}{lccccc}\\toprule\nSubgroup & $n$ & Difference & 90\\%% CI & Holm $p$ & Equivalent? \\\\\\midrule\n" % (ref, a.delta))
    for x in fair: f.write("%s & %d & %s & [%s, %s] & %.3f & %s \\\\\n" % (x["group"], x["n"], f2(x["diff"]), f2(x["lo90"]), f2(x["hi90"]), x["p_holm"], "Yes" if x["equiv"] else "Not shown"))
    f.write("\\bottomrule\\end{tabular}\\end{table}\n")
with open(os.path.join(tab, "tab_decision.tex"), "w") as f:
    f.write("\\begin{table}[t]\\caption{Decision for each intended use under the pre-specified conditions (Table~\\ref{tab:rules}). Run-to-run ICC $=%s$ [%s, %s]; responses changing band across runs: %.1f\\%%.}\\label{tab:decision}\n\\begin{tabular}{lc}\\toprule\nIntended use & Evidence sufficient? \\\\\\midrule\n" % (f2(st_icc[0]), f2(st_icc[1]), f2(st_icc[2]), 100 * band_change))
    for k_, v in dec: f.write("%s & %s \\\\\n" % (k_, "Yes" if v else "No"))
    f.write("\\bottomrule\\end{tabular}\\end{table}\n")

fg, ax = plt.subplots(figsize=(5.2, 3.8)); mean_ = (df.llm + df.cons) / 2
ax.scatter(mean_, df["diff"], s=10, alpha=.45, color="#0ea5e9"); ax.axhline(md, color="#0f172a", lw=1.2)
for l in loa: ax.axhline(l, color="#64748b", ls="--", lw=1)
ax.set_xlabel("Mean of LLM and consensus score"); ax.set_ylabel("LLM minus consensus")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fg.savefig(os.path.join(fig, "fig2_bland_altman.png"), dpi=300, bbox_inches="tight"); plt.close(fg)
sens = dict(icc_mean3_vs_cons=icc_a1(np.c_[df.llm_mean3, df.cons]), qwk_mean3_vs_cons=qwk(df.llm_mean3, df.cons), bias_mean3=float((df.llm_mean3 - df.cons).mean()))
json.dump(dict(sensitivity_mean_of_three_runs=sens, n=n, icc=rows, qwk=q, ni=[ni_obs, ni_lo, ni_hi], bias=md, loa=loa, stability=st_icc, band_change=band_change, fairness=fair, decisions=dict(dec)), open(os.path.join(a.out, "results_summary.json"), "w"), indent=2, default=float)
print("n", n, "| ICC LLM-cons", f2(icc_cons[0]), "| NI diff", f2(ni_obs), [f2(ni_lo), f2(ni_hi)], "| decisions", dict(dec))
for x in fair: print("  subgroup", x["group"], "n", x["n"], "diff", f2(x["diff"]), "equiv", x["equiv"])
