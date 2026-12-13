# LLM marking evaluation — replication materials

This repository contains the frozen prompt and rubric, the de-identified analysis
data, the scoring and analysis code, and the result files for a study that
evaluates a large language model (LLM) as a marker of short-answer computing
examinations against two human markers.

The study asks four questions:

1. How closely does the LLM agree with human markers in absolute terms, and how
   does that agreement compare with human–human agreement?
2. Is the LLM biased, and is it equivalent across response-length subgroups?
3. How stable are its marks across independent runs?
4. Which intended uses (feedback, moderation, sole summative marking) are
   supported by pre-specified decision gates?

The evaluation uses 360 responses sampled from the public Mohler Computer
Science short-answer grading dataset (81 questions, 12 examination papers, two
human markers). Each response was scored three times by
`opencode/deepseek-v4.1-flash-free` in independent sessions.

## Repository layout

```
analysis/
  data/                     analysis-ready data (see Data below)
  demo/                     synthetic data and outputs for a pipeline smoke test
  icc_utils.py              ICC(2,1) and quadratic-weighted kappa
  run_analysis.py           primary and sensitivity analyses
  robustness_checks.py      positive controls and cluster bootstrap (R-012)
src/
  config/                   frozen prompt, rubric, model configuration, manifest
  sample_mohler.py          stratified sampling from the Mohler dataset
  score_llm.py              batched scoring through the OpenCode CLI
  run_passes.py             launches the three independent scoring passes
  merge_marking_data.py     merges sample and passes into the analysis file
  compute_mde.py            minimum detectable effect for subgroup contrasts
  make_figures_07.py        manuscript figures
research-framework/work/05_results/
  T-02/                     pilot scores
  T-03/                     sample, three passes, logs, validation record
  primary/                  pre-specified analysis (R-004)
  R-008/                    corrected subgroup analysis (81 question groups)
  R-012/                    positive controls and cluster bootstrap
  sens_d020*/ sens_d030*/   equivalence-margin sensitivity analyses
  mde_table.json            minimum detectable effects
requirements.txt            pinned Python dependencies
```

## Data

`analysis/data/mohler_asag_cleaned_oe.parquet` is a cleaned copy of the
open-ended subset of the Mohler Computer Science short-answer grading dataset
(Mohler & Mihalcea, 2009), distributed publicly as
[`nkazi/MohlerASAG`](https://huggingface.co/datasets/nkazi/MohlerASAG) on Hugging
Face. The dataset contains 2,273 student responses to 81 questions across 12
examination papers, each marked by two human graders. It is public and
anonymised; no new human participants were recruited.

`analysis/data/marking_data.csv` is the analysis file: 360 responses with the
two human marks, three LLM marks, question identifier and length subgroup.
`analysis/data/marking_data_qid7.csv` is the same file with the corrected
seven-character question identifier used in R-008. Both are de-identified; the
only text they contain is the examination question, reference answer and student
answer from the public source dataset.

`research-framework/work/05_results/T-03/sample.csv` contains the sampled item
text needed to re-run the LLM scoring stage. Re-running that stage requires
access to a hosted model and will not reproduce the historical scores exactly.

The original dataset remains the property of its authors and is included here
for reproducibility under the terms of its public release. Please cite Mohler &
Mihalcea (2009) if you reuse it.

## Reproducing the analysis

Python 3.10+ is required.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run the primary analysis (reproduces `primary/results_summary.json`):

```bash
cd analysis
python run_analysis.py --data data/marking_data.csv \
  --out ../research-framework/work/05_results/primary \
  --delta 0.25 --noninf 0.05 --nboot 2000
```

Run the corrected subgroup analysis (81 question groups):

```bash
cd analysis
python run_analysis.py --data data/marking_data_qid7.csv \
  --out ../research-framework/work/05_results/R-008 \
  --delta 0.25 --noninf 0.05 --nboot 2000
```

Run the positive controls and cluster bootstrap:

```bash
python analysis/robustness_checks.py \
  --data analysis/data/marking_data_qid7.csv \
  --out research-framework/work/05_results/R-012 --nboot 2000
```

Run the pipeline smoke test on synthetic data (no model access needed):

```bash
python analysis/demo/make_demo_data.py
cd analysis
python run_analysis.py --data demo/demo_marking_SYNTHETIC.csv \
  --out demo/demo_output_SYNTHETIC --delta 0.25
```

### Re-running the LLM scoring stage

The scoring stage calls the OpenCode CLI, which must be installed and
authenticated. The model identifier and frozen configuration are in
`src/config/model_config.json`. The script resolves `opencode` from `PATH`; set
`OPENCODE_EXE` or pass `--exe` if it is installed elsewhere.

```bash
python src/sample_mohler.py          # regenerates T-03/sample.csv from the parquet
python src/run_passes.py             # three independent passes, batch size 30
python src/merge_marking_data.py     # writes analysis/data/marking_data.csv
```

Hosted models are not frozen artefacts. A re-run today may return different
marks, and the historical run-to-run agreement is itself one of the results.
The statistical results can be reproduced exactly from the deposited score
files; the LLM scores cannot be regenerated exactly.

## Decision gates

The gates were fixed before scoring and are summarised in the manuscript:

| Intended use | Conditions |
|---|---|
| Feedback only | ICC(2,1) and QWK against consensus at least 0.70 on the lower 95% bound |
| Second marker for moderation | Feedback gate, plus non-inferiority to human–human agreement (lower bound above −0.05), plus mean bias within ±0.25 points |
| Sole summative marker | Moderation gate, plus subgroup equivalence after Holm adjustment, plus run-to-run ICC at least 0.90 on the lower bound and fewer than 10% of responses changing band |

The 0.70 and 0.90 thresholds are applied to the lower 95% bound as a
conservative clarification of the pre-specified point-estimate rule; this is
disclosed in the manuscript. Sensitivity analyses at equivalence margins of
0.20 and 0.30 are included in `sens_d020*` and `sens_d030*`.

## Key results

- LLM–consensus agreement: ICC(2,1) = 0.624 [0.268, 0.786], QWK = 0.560
  [0.489, 0.623].
- Human–human agreement: ICC(2,1) = 0.482 [0.340, 0.592].
- Mean bias (LLM minus consensus): −0.765 points, 95% limits of agreement
  [−2.789, 1.260].
- Non-inferiority statistic: 0.072 [0.000, 0.141], lower bound above −0.05.
- Run-to-run ICC: 0.958; 27.8% of responses changed band across runs.
- Subgroup equivalence was not shown at δ = 0.25 after Holm adjustment.
- All three intended uses were rejected by the pre-specified gates.
- Positive controls: a single human marker against the two-marker consensus
  passed the agreement gates (marker 2: ICC 0.877 [0.810, 0.915], QWK 0.824),
  showing that the protocol can return a pass.

Full numbers and run identifiers are in `research-framework/work/05_results/`.

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`).
The data remain subject to the terms of the original Mohler ASAG release.
