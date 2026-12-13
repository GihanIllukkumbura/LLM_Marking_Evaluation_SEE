"""SYNTHETIC DATA to test the pipeline only (subgroup C is given a built-in -0.4 LLM bias). Never use in the manuscript."""
import numpy as np, pandas as pd
rng = np.random.default_rng(11); rows = []
for i in range(360):
    sg = rng.choice(["A", "B", "C"], p=[.65, .22, .13]); q = f"Q{rng.integers(1, 13)}"
    t = np.clip(rng.normal(3.0, 1.1), 0, 5); qe = rng.normal(0, .15)
    m1 = np.clip(t + rng.normal(0, .55), 0, 5); m2 = np.clip(t + rng.normal(0, .55), 0, 5)
    l = np.clip(t + qe + (-0.4 if sg == "C" else 0) + rng.normal(0, .5, 3), 0, 5)
    rows.append((f"R{i}", q, sg, round(m1, 1), round(m2, 1), *[round(x, 1) for x in l]))
pd.DataFrame(rows, columns=["response_id", "question_id", "subgroup", "m1", "m2", "llm1", "llm2", "llm3"]).to_csv("demo_marking_SYNTHETIC.csv", index=False)
