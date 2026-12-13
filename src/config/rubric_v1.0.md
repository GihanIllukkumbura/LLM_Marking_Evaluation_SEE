# Mohler ASAG Scoring Rubric — v1.0 (FROZEN 2026-12-12)

Use with `prompt_v1.0.md`. Scores are integers on a single 0–5 scale for every item.

| Score | Anchor |
|---|---|
| 0 | No relevant correct content: blank, "I don't know", or entirely off-topic. |
| 1 | Minimal: isolated correct fragment or mostly incorrect/irrelevant content. |
| 2 | Partial: some correct ideas, but significant omissions or conceptual errors. |
| 3 | Adequate: largely correct with minor omissions or minor errors. |
| 4 | Good: correct and reasonably complete relative to the reference answer. |
| 5 | Excellent: fully correct and complete relative to the reference answer. |

## Marking rules
1. Judge **conceptual correctness and completeness** only, against the reference answer.
2. Ignore spelling, grammar, capitalisation, and writing style.
3. Do not reward length per se; a long answer with errors is not a high score.
4. If the student answer contradicts the reference answer, cap the score at 2.
5. Use the full integer range; do not default to 3.

## Scale note
Original Mohler examinations E11–E12 were human-marked on 0–10. For this evaluation all
human scores are divided by 2 to place them on the same 0–5 metric used by E01–E10 and by
the LLM rubric above. The LLM always outputs 0–5.
