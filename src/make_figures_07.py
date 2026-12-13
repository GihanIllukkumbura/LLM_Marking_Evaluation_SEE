"""Generate publication-quality Stage 07 figures.

All data figures are derived from the frozen analysis outputs:
  - analysis/data/marking_data.csv
  - research-framework/work/05_results/R-008/results_summary.json
  - research-framework/work/05_results/primary/tables/tab_agreement.tex

The R-008 summary supersedes R-004 for subgroup fairness (D-009); agreement,
bias, and stability estimates are identical in both runs.

Usage (from the repository root):
    python src/make_figures_07.py

Outputs (PNG at 300 dpi and vector PDF):
    research-framework/work/07_figures/fig1_protocol.{png,pdf}
    research-framework/work/07_figures/fig2_agreement.{png,pdf}
    research-framework/work/07_figures/fig3_bland_altman.{png,pdf}
    research-framework/work/07_figures/fig4_subgroup_forest.{png,pdf}
    research-framework/work/07_figures/fig5_stability.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from icc_utils import icc_a1, qwk  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
GREY = "#6B7280"
LIGHT_GREY = "#E5E7EB"
DARK = "#1F2937"


def save(fig: plt.Figure, name: str, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: pre-registered, stakes-tiered protocol
# ---------------------------------------------------------------------------
def fig_protocol(outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.0, rad=0.018):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.006,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color=GREY, lw=1.1):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>", mutation_scale=10,
                color=color, linewidth=lw, zorder=3,
                shrinkA=1, shrinkB=1,
            )
        )

    # Evidence column -------------------------------------------------------
    box(0.01, 0.10, 0.235, 0.82, "#F3F7FA", BLUE, lw=1.0)
    ax.text(0.1275, 0.885, "Evidence inputs", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=BLUE)
    ax.plot([0.025, 0.230], [0.855, 0.855], color=BLUE, lw=0.7, alpha=0.5)
    evidence = [
        "ICC(2,1) vs consensus",
        "Quadratic-weighted κ",
        "Human–human ICC",
        "Non-inferiority bootstrap",
        "Bland–Altman bias/LoA",
        "Length-subgroup TOST",
        "Three-run stability",
    ]
    y = 0.795
    for item in evidence:
        ax.text(0.028, y, "•", ha="left", va="center", fontsize=9, color=BLUE)
        ax.text(0.045, y, item, ha="left", va="center", fontsize=6.7, color=DARK)
        y -= 0.092

    # Gate column -----------------------------------------------------------
    gx, gw, gh = 0.305, 0.435, 0.215
    gates = [
        (
            0.735,
            "Tier 1 · Formative feedback",
            "ICC ≥ 0.70 and QWK ≥ 0.70",
            "REJECTED",
            "ICC 0.62 · QWK 0.56",
        ),
        (
            0.445,
            "Tier 2 · Second marker for moderation",
            "Tier 1 plus NI lower bound > −0.05\nand overall bias within ±δ",
            "REJECTED",
            "inherits Tier 1 failure",
        ),
        (
            0.155,
            "Tier 3 · Sole summative marker",
            "Tier 2 plus all subgroups equivalent,\nstability ICC ≥ 0.90, band change < 10%",
            "REJECTED",
            "inherits Tier 1 failure",
        ),
    ]

    for gy, title, criteria, verdict, detail in gates:
        box(gx, gy, gw, gh, "#FFFFFF", BLUE, lw=1.0)
        ax.text(gx + 0.018, gy + gh - 0.045, title, ha="left", va="center",
                fontsize=8.7, fontweight="bold", color=DARK)
        ax.text(gx + 0.018, gy + 0.075, criteria, ha="left", va="center",
                fontsize=7.4, color="#374151", linespacing=1.25)

        # Verdict badge
        bx, bw = 0.785, 0.205
        box(bx, gy + 0.025, bw, gh - 0.05, "#FDF0EE", VERMILLION, lw=1.0)
        ax.text(bx + bw / 2, gy + gh - 0.075, verdict, ha="center", va="center",
                fontsize=7.8, fontweight="bold", color=VERMILLION)
        ax.text(bx + bw / 2, gy + gh - 0.135, detail, ha="center", va="center",
                fontsize=6.7, color="#7F1D1D")
        arrow(gx + gw + 0.006, gy + gh / 2, bx - 0.006, gy + gh / 2,
              color=VERMILLION, lw=1.0)

    # Arrows between tiers
    arrow(gx + gw / 2, 0.735 - 0.004, gx + gw / 2, 0.445 + gh + 0.004)
    arrow(gx + gw / 2, 0.445 - 0.004, gx + gw / 2, 0.155 + gh + 0.004)

    # Evidence to Tier 1 and to the tier stack
    arrow(0.248, 0.842, gx - 0.006, 0.842)

    # Bottom note
    ax.text(0.50, 0.035, "Pre-registered decision rule: a tier is supported only if every criterion in that tier and all lower tiers is met.",
            ha="center", va="center", fontsize=7.0, color=GREY, style="italic")

    save(fig, "fig1_protocol", outdir)


# ---------------------------------------------------------------------------
# Figure 2: agreement against the 0.70 usability gates
# ---------------------------------------------------------------------------
def parse_agreement_table(path: Path) -> dict:
    """Parse the frozen agreement table for the consensus QWK confidence interval."""
    text = path.read_text(encoding="utf-8")
    out = {}
    for label in ["LLM vs marker 1", "LLM vs marker 2", "Marker 1 vs marker 2", "LLM vs consensus"]:
        line = next((ln for ln in text.splitlines() if ln.startswith(label)), None)
        if line is None:
            continue
        nums = re.findall(r"-?\d+\.\d+", line)
        out[label] = [float(x) for x in nums]
    return out


def fig_agreement(df: pd.DataFrame, outdir: Path, table_path: Path) -> None:
    cons = (df.m1 + df.m2) / 2
    comparisons = {
        "LLM vs\nmarker 1": (df.llm1, df.m1),
        "LLM vs\nmarker 2": (df.llm1, df.m2),
        "Marker 1 vs\nmarker 2": (df.m1, df.m2),
        "LLM vs\nconsensus": (df.llm1, cons),
    }
    rows = []
    for label, (x, y) in comparisons.items():
        icc, lo, hi = icc_a1(np.c_[x, y])
        rows.append({"label": label, "icc": icc, "lo": lo, "hi": hi, "qwk": qwk(x, y)})

    parsed = parse_agreement_table(table_path)
    qwk_ci = None
    if "LLM vs consensus" in parsed and len(parsed["LLM vs consensus"]) >= 6:
        qwk_ci = parsed["LLM vs consensus"][4:6]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharey=True)
    y = np.arange(len(rows))[::-1]

    ax = axes[0]
    for yi, r in zip(y, rows):
        color = TEAL if r["icc"] >= 0.70 else VERMILLION
        ax.errorbar(
            r["icc"], yi,
            xerr=[[r["icc"] - r["lo"]], [r["hi"] - r["icc"]]],
            fmt="o", color=color, ecolor=color, elinewidth=1.4,
            capsize=3, capthick=1.0, markersize=5.5, zorder=3,
        )
        ax.text(r["hi"] + 0.02, yi, f"{r['icc']:.2f}", va="center", ha="left",
                fontsize=7.5, color=color, fontweight="bold")
    ax.axvline(0.70, color=GREY, ls="--", lw=1.0, zorder=1)
    ax.text(
        0.705, 0.93, "0.70 gate",
        transform=ax.get_xaxis_transform(),
        rotation=90, va="top", ha="left", fontsize=6.8, color=GREY,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                  edgecolor="none", alpha=0.85),
        zorder=5,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("ICC(2,1) with 95% CI")
    ax.set_title("(a) Absolute agreement", loc="left", fontweight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax = axes[1]
    for yi, r in zip(y, rows):
        color = TEAL if r["qwk"] >= 0.70 else VERMILLION
        ax.barh(yi, r["qwk"], height=0.52, color=color, alpha=0.85, zorder=2)
        if r["label"] == "LLM vs\nconsensus" and qwk_ci:
            ax.errorbar(
                r["qwk"], yi,
                xerr=[[r["qwk"] - qwk_ci[0]], [qwk_ci[1] - r["qwk"]]],
                fmt="none", ecolor=DARK, elinewidth=1.1, capsize=3, zorder=3,
            )
        ax.text(0.02, yi, f"{r['qwk']:.2f}", va="center", ha="left",
                fontsize=7.2, color="white", fontweight="bold", zorder=4)
    ax.axvline(0.70, color=GREY, ls="--", lw=1.0, zorder=1)
    ax.text(
        0.705, 0.93, "0.70 gate",
        transform=ax.get_xaxis_transform(),
        rotation=90, va="top", ha="left", fontsize=6.8, color=GREY,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                  edgecolor="none", alpha=0.85),
        zorder=5,
    )
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Quadratic-weighted kappa")
    ax.set_title("(b) Band agreement", loc="left", fontweight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_agreement", outdir)


# ---------------------------------------------------------------------------
# Figure 3: Bland–Altman agreement plot
# ---------------------------------------------------------------------------
def fig_bland_altman(df: pd.DataFrame, summary: dict, outdir: Path) -> None:
    cons = (df.m1 + df.m2) / 2
    diff = df.llm1 - cons
    mean = (df.llm1 + cons) / 2
    bias = float(summary["bias"])
    loa = summary["loa"]

    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    ax.scatter(mean, diff, s=13, alpha=0.42, color=BLUE, edgecolors="none", zorder=2)
    ax.axhline(0, color=GREY, lw=0.8, ls=":", zorder=1)
    ax.axhline(bias, color=DARK, lw=1.3, zorder=3)
    for value in loa:
        ax.axhline(value, color=VERMILLION, lw=1.0, ls="--", zorder=3)

    ax.text(0.03, bias + 0.12, f"Bias = {bias:.2f}", fontsize=8, color=DARK,
            ha="left", va="bottom", fontweight="bold")
    ax.text(0.03, loa[0] + 0.12, f"Lower LoA = {loa[0]:.2f}", fontsize=7.5,
            color=VERMILLION, ha="left", va="bottom")
    ax.text(0.03, loa[1] + 0.12, f"Upper LoA = {loa[1]:.2f}", fontsize=7.5,
            color=VERMILLION, ha="left", va="bottom")

    ax.set_xlim(0, 5)
    ax.set_ylim(-4.1, 3.0)
    ax.set_xlabel("Mean of LLM and human consensus score")
    ax.set_ylabel("LLM minus consensus score")
    ax.grid(color=LIGHT_GREY, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save(fig, "fig3_bland_altman", outdir)


# ---------------------------------------------------------------------------
# Figure 4: subgroup equivalence forest plot
# ---------------------------------------------------------------------------
def fig_subgroup(summary: dict, outdir: Path) -> None:
    fair = summary["fairness"]
    delta = 0.25
    # Long first, medium second (matching Table 2)
    fair = sorted(fair, key=lambda r: 0 if r["group"] == "long" else 1)
    y = np.arange(len(fair))[::-1]

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.axvspan(-delta, delta, color=TEAL, alpha=0.10, zorder=0)
    ax.axvline(0, color=GREY, lw=0.9, zorder=1)
    for bound in (-delta, delta):
        ax.axvline(bound, color=TEAL, lw=0.8, ls="--", zorder=1)

    for yi, r in zip(y, fair):
        color = TEAL if r["equiv"] else VERMILLION
        ax.errorbar(
            r["diff"], yi,
            xerr=[[r["diff"] - r["lo90"]], [r["hi90"] - r["diff"]]],
            fmt="o", color=color, ecolor=color, elinewidth=1.6,
            capsize=4, capthick=1.1, markersize=6.5, zorder=3,
        )
        verdict = "Equivalent" if r["equiv"] else "Not shown equivalent"
        ax.text(1.02, yi + 0.13, verdict, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=7.5, color=color,
                fontweight="bold", clip_on=False)
        ax.text(1.02, yi - 0.13, f"Holm p = {r['p_holm']:.3f}",
                transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.0, color=GREY, clip_on=False)

    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"Long (n = {fair[0]['n']})", f"Medium (n = {fair[1]['n']})"], fontsize=8.5
    )
    ax.set_xlim(-0.40, 0.42)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("Difference in LLM − consensus score vs short responses (90% CI)")
    ax.grid(axis="x", color=LIGHT_GREY, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.0, 1.42, "Equivalence band: ±0.25 points", ha="center", va="center",
            fontsize=7.2, color=TEAL)

    fig.tight_layout()
    save(fig, "fig4_subgroup_forest", outdir)


# ---------------------------------------------------------------------------
# Figure 5: run-to-run stability
# ---------------------------------------------------------------------------
def fig_stability(df: pd.DataFrame, summary: dict, outdir: Path) -> None:
    runs = df[["llm1", "llm2", "llm3"]].to_numpy()
    ranges = runs.max(axis=1) - runs.min(axis=1)
    values, counts = np.unique(ranges, return_counts=True)
    counts_map = {int(v): int(c) for v, c in zip(values, counts)}
    categories = [0, 1, 2]
    proportions = [counts_map.get(c, 0) / len(df) * 100 for c in categories]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    bars = ax.bar(
        range(len(categories)), proportions, width=0.58,
        color=[TEAL, ORANGE, ORANGE], alpha=0.9, zorder=2,
    )
    for bar, pct in zip(bars, proportions):
        ax.text(bar.get_x() + bar.get_width() / 2, pct + 1.2, f"{pct:.1f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(["0\n(identical)", "1", "2"], fontsize=8)
    ax.set_ylim(0, 85)
    ax.set_ylabel("Responses (%)")
    ax.set_xlabel("Score range across three runs")
    ax.set_title("(a) Per-response variation", loc="left", fontweight="bold")
    ax.grid(axis="y", color=LIGHT_GREY, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.text(
        0.98, 0.95,
        f"Any change: {summary['band_change']*100:.1f}%\nGate: < 10%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        color=VERMILLION,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDF0EE", edgecolor=VERMILLION, lw=0.7),
    )

    ax = axes[1]
    scores = [0, 1, 2, 3, 4, 5]
    width = 0.26
    colors = ["#9ECAE1", "#4292C6", BLUE]
    for i, col in enumerate(["llm1", "llm2", "llm3"]):
        vals = df[col].to_numpy()
        props = [(vals == s).mean() * 100 for s in scores]
        ax.bar(np.array(scores) + (i - 1) * width, props, width=width,
               color=colors[i], label=f"Pass {i+1}", zorder=2)
    ax.set_xticks(scores)
    ax.set_xlabel("LLM score (0–5)")
    ax.set_ylabel("Responses (%)")
    ax.set_title("(b) Score distribution by pass", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=1, loc="upper left", fontsize=7.2)
    ax.grid(axis="y", color=LIGHT_GREY, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_stability", outdir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "analysis/data/marking_data.csv"))
    ap.add_argument(
        "--summary",
        default=str(ROOT / "research-framework/work/05_results/R-008/results_summary.json"),
    )
    ap.add_argument(
        "--table",
        default=str(ROOT / "research-framework/work/05_results/primary/tables/tab_agreement.tex"),
    )
    ap.add_argument(
        "--outdir",
        default=str(ROOT / "research-framework/work/07_figures"),
    )
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["m1", "m2", "llm1", "llm2", "llm3"]).reset_index(drop=True)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig_protocol(outdir)
    fig_agreement(df, outdir, Path(args.table))
    fig_bland_altman(df, summary, outdir)
    fig_subgroup(summary, outdir)
    fig_stability(df, summary, outdir)

    print(f"Wrote figures to {outdir}")
    for p in sorted(outdir.glob("*.pdf")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
