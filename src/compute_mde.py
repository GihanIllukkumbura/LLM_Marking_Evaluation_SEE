"""Achieved minimum detectable effect (MDE) for each pre-specified subgroup.

Reads work/05_results/primary/results_summary.json (for subgroup n and the
90% CI half-width) and analysis/data/marking_data.csv (for SD of diff), then
writes work/05_results/mde_table.json.

MDE is approximated as (z_0.95 + z_0.80) * SE = 2.486 * SE, where SE is the
standard error of the subgroup contrast from the pre-registered mixed model.
This is the smallest contrast detectable with 80% power at the 90% CI used by
the TOST procedure. It is a descriptive precision check, not a new test.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRIMARY = os.path.join(ROOT, "research-framework", "work", "05_results", "primary", "results_summary.json")
DATA = os.path.join(ROOT, "analysis", "data", "marking_data.csv")
OUT = os.path.join(ROOT, "research-framework", "work", "05_results", "mde_table.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=PRIMARY)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    res = json.load(open(a.summary))
    df = pd.read_csv(a.data)
    df["cons"] = (df.m1 + df.m2) / 2
    df["diff"] = df.llm1 - df.cons
    z = stats.norm.ppf(0.95) + stats.norm.ppf(0.80)
    rows = []
    for f in res["fairness"]:
        g = f["group"]
        sub = df[df.subgroup == g]
        se_ci = (f["hi90"] - f["lo90"]) / (2 * 1.645)  # implied SE from 90% CI
        rows.append(dict(group=g, n=int(f["n"]), sd_diff=float(sub["diff"].std(ddof=1)),
                         ci_halfwidth_90=float((f["hi90"] - f["lo90"]) / 2),
                         mde_80pct=float(z * se_ci),
                         equivalent=bool(f["equiv"]), p_holm=float(f["p_holm"])))
    out = dict(alpha_90ci=0.90, power=0.80, z_sum=float(z),
               formula="MDE = (z0.95 + z0.80) * SE; SE from 90% CI half-width / 1.645",
               subgroups=rows)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
