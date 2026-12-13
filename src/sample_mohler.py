"""Stratified sample of the Mohler ASAG open-ended set for T-03.

Outputs work/05_results/T-03/sample.csv with columns:
  response_id, question_id, exam, subgroup, m1, m2, question,
  instructor_answer, student_answer

Design: N=360, proportional by examination paper (E01-E12), fixed seed 2026.
subgroup = response-length tercile computed on the FULL 2,273-response dataset
(thresholds therefore do not depend on the sample). E11-E12 human scores are
rescaled from 0-10 to 0-5 by dividing by 2 (DECISIONS.md D-005).
"""
import argparse, json, os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DATA = os.path.join(ROOT, "analysis", "data", "mohler_asag_cleaned_oe.parquet")
DEFAULT_OUT = os.path.join(ROOT, "research-framework", "work", "05_results", "T-03", "sample.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=360)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    df = pd.read_parquet(a.data)
    df["exam"] = df["id"].str.slice(0, 3)
    # Full question identifier (e.g. E01.Q01) so that mixed models group by
    # question, not by exam; the previous 6-character slice collapsed Q01-Q09.
    df["question_id"] = df["id"].str.slice(0, 7)
    # human scores on a common 0-5 metric
    scale = np.where(df["exam"].isin(["E11", "E12"]), 2.0, 1.0)
    df["m1"] = df["score_grader_1"].astype(float) / scale
    df["m2"] = df["score_grader_2"].astype(float) / scale
    # length terciles on the full dataset (fixed thresholds)
    df["len_chars"] = df["student_answer"].str.len()
    _, bins = pd.qcut(df["len_chars"], 3, retbins=True, labels=["short", "medium", "long"])
    edges = [float(bins[1]), float(bins[2])]
    df["subgroup"] = pd.cut(df["len_chars"], bins=bins, labels=["short", "medium", "long"], include_lowest=True).astype(str)

    rng = np.random.default_rng(a.seed)
    picks = []
    exams = sorted(df["exam"].unique())
    counts = df["exam"].value_counts()
    raw = {e: a.n * counts[e] / len(df) for e in exams}
    alloc = {e: int(np.floor(raw[e])) for e in exams}
    # distribute remaining seats by largest fractional part, at least 4 per exam
    for e in exams:
        alloc[e] = max(alloc[e], 4)
    while sum(alloc.values()) > a.n:
        e = max(exams, key=lambda x: alloc[x])
        alloc[e] -= 1
    while sum(alloc.values()) < a.n:
        e = max(exams, key=lambda x: raw[x] - alloc[x])
        alloc[e] += 1
    for e in exams:
        sub = df[df["exam"] == e]
        take = min(alloc[e], len(sub))
        idx = rng.choice(sub.index.values, size=take, replace=False)
        picks.extend(idx)
    sample = df.loc[sorted(picks)].copy().reset_index(drop=True)
    sample["response_id"] = sample["id"]
    out = sample[["response_id", "question_id", "exam", "subgroup", "m1", "m2",
                  "question", "instructor_answer", "student_answer", "len_chars"]]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)

    meta = {
        "n": int(len(out)),
        "seed": a.seed,
        "source": a.data,
        "per_exam": {e: int(alloc[e]) for e in exams},
        "subgroup_counts": out["subgroup"].value_counts().to_dict(),
        "length_tercile_edges": edges,
        "score_rescale": "E11-E12 divided by 2 (0-10 -> 0-5)",
        "output": a.out,
    }
    with open(os.path.join(os.path.dirname(a.out), "sample_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
