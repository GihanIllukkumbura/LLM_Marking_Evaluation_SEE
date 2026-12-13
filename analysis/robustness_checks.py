"""Post hoc robustness checks for the LLM marking evaluation.

Adds: (1) leave-one-marker-out and human upper-bound positive controls;
(2) cluster bootstrap confidence intervals for agreement, bias, limits of
agreement and the non-inferiority statistic, resampling questions and papers.

This script does not modify the pre-specified primary analysis. It is a
transparency check requested during revision. Outputs a JSON file and a
human-readable Markdown summary.

Usage:
    python analysis/robustness_checks.py --data analysis/data/marking_data_qid7.csv \
        --out research-framework/work/05_results/R-012 --nboot 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icc_utils import icc_a1, icc_point, qwk


def agreement(x: np.ndarray, y: np.ndarray) -> dict:
    icc, lo, hi = icc_a1(np.c_[x, y])
    return {
        "icc": float(icc),
        "icc_lo": float(lo),
        "icc_hi": float(hi),
        "qwk": float(qwk(x, y)),
        "bias": float(np.mean(x - y)),
    }


def ni_stat(d: pd.DataFrame) -> float:
    return float(
        (icc_point(np.c_[d.llm1, d.m1]) + icc_point(np.c_[d.llm1, d.m2])) / 2
        - icc_point(np.c_[d.m1, d.m2])
    )


def loa(d: pd.DataFrame) -> tuple[float, float, float]:
    diff = d.llm1 - d.cons
    md = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return md, md - 1.96 * sd, md + 1.96 * sd


def bootstrap_cluster(df: pd.DataFrame, cluster_col: str, nboot: int, seed: int) -> dict:
    """Percentile bootstrap that resamples whole clusters."""
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].drop_duplicates().to_numpy()
    rows = []
    for _ in range(nboot):
        chosen = rng.choice(clusters, size=len(clusters), replace=True)
        parts = [df[df[cluster_col] == c] for c in chosen]
        d = pd.concat(parts, ignore_index=True)
        try:
            icc, icc_lo, icc_hi = icc_a1(np.c_[d.llm1, d.cons])
            q = qwk(d.llm1, d.cons)
            ni = ni_stat(d)
            md, llo, lhi = loa(d)
            rows.append((icc, icc_lo, icc_hi, q, ni, md, llo, lhi))
        except Exception:
            continue
    arr = np.asarray(rows, dtype=float)
    if len(arr) == 0:
        return {"n_valid": 0}
    names = ["icc", "icc_lo", "icc_hi", "qwk", "ni", "bias", "loa_lo", "loa_hi"]
    out = {"n_valid": int(len(arr)), "n_clusters": int(len(clusters))}
    for i, name in enumerate(names):
        lo, hi = np.percentile(arr[:, i], [2.5, 97.5])
        out[name] = {
            "point": float(np.mean(arr[:, i])),
            "lo": float(lo),
            "hi": float(hi),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data).dropna(
        subset=["m1", "m2", "llm1", "llm2", "llm3"]
    ).reset_index(drop=True)
    df["cons"] = (df.m1 + df.m2) / 2
    df["paper_id"] = df.response_id.str[:3]

    # QWK bootstrap CI for the agreement table (response-level, as in the
    # primary analysis; the cluster bootstrap below is the robustness check).
    rng = np.random.default_rng(a.seed)
    n = len(df)
    q_boot = []
    for _ in range(a.nboot):
        idx = rng.integers(0, n, n)
        try:
            q_boot.append(qwk(df.llm1.values[idx], df.cons.values[idx]))
        except Exception:
            continue
    q_lo, q_hi = np.percentile(q_boot, [2.5, 97.5])

    # Positive controls. QWK intervals are response-level percentile
    # bootstraps, shown only to interpret the 0.70 gate.
    control_pairs = {
        "leave_one_marker_out_m1_vs_m2": (df.m1.values, df.m2.values),
        "leave_one_marker_out_m2_vs_m1": (df.m2.values, df.m1.values),
        "human_upper_bound_m1_vs_consensus": (df.m1.values, df.cons.values),
        "human_upper_bound_m2_vs_consensus": (df.m2.values, df.cons.values),
        "llm_run1_vs_run2": (df.llm1.values, df.llm2.values),
        "llm_run1_vs_run3": (df.llm1.values, df.llm3.values),
        "llm_run2_vs_run3": (df.llm2.values, df.llm3.values),
    }
    controls = {}
    for key, (x, y) in control_pairs.items():
        rec = agreement(x, y)
        qb = []
        for _ in range(a.nboot):
            idx = rng.integers(0, n, n)
            try:
                qb.append(qwk(x[idx], y[idx]))
            except Exception:
                continue
        rec["qwk_lo"], rec["qwk_hi"] = (float(v) for v in np.percentile(qb, [2.5, 97.5]))
        controls[key] = rec

    # Cluster bootstrap by question and by paper.
    by_question = bootstrap_cluster(df, "question_id", a.nboot, a.seed)
    by_paper = bootstrap_cluster(df, "paper_id", a.nboot, a.seed)

    # Observed point values for comparison.
    observed = agreement(df.llm1.values, df.cons.values)
    observed["qwk_lo"] = float(q_lo)
    observed["qwk_hi"] = float(q_hi)
    observed["ni"] = ni_stat(df)
    md, llo, lhi = loa(df)
    observed.update({"bias": md, "loa_lo": llo, "loa_hi": lhi})

    result = {
        "n": int(n),
        "n_questions": int(df.question_id.nunique()),
        "n_papers": int(df.paper_id.nunique()),
        "observed": observed,
        "positive_controls": controls,
        "cluster_bootstrap": {
            "question": by_question,
            "paper": by_paper,
        },
        "note": (
            "Cluster bootstrap resamples whole questions or whole papers. "
            "Positive controls are post hoc checks that the decision pipeline "
            "can return a pass; they are not part of the primary analysis."
        ),
    }
    with open(out / "robustness_checks.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    lines = [
        "# Robustness checks (R-012)",
        "",
        f"N = {n} responses; {result['n_questions']} questions; {result['n_papers']} papers.",
        "",
        "## Positive controls",
        "",
        "| Comparison | ICC(2,1) [95% CI] | QWK [95% CI] | Bias |",
        "|---|---|---|---|",
    ]
    for key, v in controls.items():
        lines.append(
            f"| {key} | {v['icc']:.3f} [{v['icc_lo']:.3f}, {v['icc_hi']:.3f}] | "
            f"{v['qwk']:.3f} [{v['qwk_lo']:.3f}, {v['qwk_hi']:.3f}] | {v['bias']:.3f} |"
        )
    lines += [
        "",
        "## Cluster bootstrap (95% percentile intervals)",
        "",
        "| Statistic | Observed | Question clusters | Paper clusters |",
        "|---|---|---|---|",
    ]
    for name in ["icc", "qwk", "ni", "bias", "loa_lo", "loa_hi"]:
        q = by_question.get(name, {})
        p = by_paper.get(name, {})
        lines.append(
            f"| {name} | {observed.get(name, float('nan')):.3f} | "
            f"[{q.get('lo', float('nan')):.3f}, {q.get('hi', float('nan')):.3f}] | "
            f"[{p.get('lo', float('nan')):.3f}, {p.get('hi', float('nan')):.3f}] |"
        )
    (out / "robustness_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
