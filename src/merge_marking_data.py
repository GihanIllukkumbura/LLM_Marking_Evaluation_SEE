"""Merge the stratified sample and the three independent LLM passes into the
analysis-ready marking_data.csv, validate it, and print a SHA-256.

Usage: python src/merge_marking_data.py
"""
import hashlib, json, os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
T3 = os.path.join(ROOT, "research-framework", "work", "05_results", "T-03")
OUT = os.path.join(ROOT, "analysis", "data", "marking_data.csv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    s = pd.read_csv(os.path.join(T3, "sample.csv"))
    m = s[["response_id", "question_id", "subgroup", "m1", "m2"]].copy()
    for p in (1, 2, 3):
        f = os.path.join(T3, f"pass{p}_scores.csv")
        d = pd.read_csv(f)[["response_id", "llm_score"]].rename(columns={"llm_score": f"llm{p}"})
        if d["response_id"].duplicated().any():
            raise SystemExit(f"duplicate ids in {f}")
        m = m.merge(d, on="response_id", how="left")
        miss = int(m[f"llm{p}"].isna().sum())
        print(f"pass{p}: {len(d)} scores, missing after merge={miss}")
    cols = ["response_id", "question_id", "subgroup", "m1", "m2", "llm1", "llm2", "llm3"]
    m = m[cols]
    req = cols
    missing = m[req].isna().sum().to_dict()
    out_of_range = {c: int(((m[c] < 0) | (m[c] > 5)).sum()) for c in ["m1", "m2", "llm1", "llm2", "llm3"]}
    m.to_csv(OUT, index=False)
    report = dict(n=int(len(m)), missing=missing, out_of_range=out_of_range,
                  output=OUT, sha256=sha256(OUT),
                  subgroup_counts=m["subgroup"].value_counts().to_dict(),
                  llm_means={c: float(m[c].mean()) for c in ["llm1", "llm2", "llm3"]})
    with open(os.path.join(T3, "marking_data_validation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if any(missing.values()) or any(out_of_range.values()) or len(m) < 300:
        raise SystemExit("VALIDATION FAILED")


if __name__ == "__main__":
    main()
