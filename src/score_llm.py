"""Score Mohler ASAG items with DeepSeek V4.1 Flash via `opencode run`.

Designed for resumable, batched, independent passes. Each batch is one fresh
OpenCode session; results are appended to the output CSV so a crash can resume.

Usage:
  python src/score_llm.py --data sample.csv --out scored_pass1.csv --batch-size 30

Output columns: response_id,llm_score,batch_id,model,attempt
"""
import argparse, json, os, re, shutil, subprocess, sys, time
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Use OPENCODE_EXE when the CLI is not on PATH, or pass --exe explicitly.
DEFAULT_EXE = (
    os.environ.get("OPENCODE_EXE")
    or shutil.which("opencode.exe")
    or shutil.which("opencode.cmd")
    or shutil.which("opencode")
    or "opencode"
)
MODEL_REF = "opencode/deepseek-v4.1-flash-free"

INSTRUCTIONS = """You are an experienced university computing educator marking short-answer examination responses in an undergraduate Data Structures course.
Mark strictly against the supplied reference answer and rubric. Do not use any tools. Return only the requested JSON.

Mark each item below using this 0-5 rubric:
0 = no relevant correct content / blank / off-topic
1 = minimal, mostly incorrect or irrelevant
2 = partial, some correct ideas but significant gaps or errors
3 = adequate, largely correct with minor omissions or errors
4 = good, correct and reasonably complete relative to the reference answer
5 = excellent, fully correct and complete relative to the reference answer
Rules: judge conceptual correctness and completeness only; ignore spelling and grammar; do not reward length; cap at 2 if the answer contradicts the reference; use the full range and do not default to 3.

Return ONLY one JSON object mapping every item_id to an integer 0-5, e.g. {"E01.Q01.A00": 3}. No prose, no code fences.

ITEMS:
"""


def extract_scores(text):
    """Pull id->score pairs from possibly noisy model output."""
    scores = {}
    # preferred: normal JSON object(s)
    for m in re.finditer(r'\{[^{}]*\}', text):
        blk = m.group(0)
        try:
            obj = json.loads(blk)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (int, float)):
                    scores[str(k)] = float(v)
                elif isinstance(v, str) and re.fullmatch(r'\s*\d+(?:\.\d+)?\s*', v):
                    scores[str(k)] = float(v)
    # fallback: "id": score anywhere (handles unbalanced braces / noise)
    for m in re.finditer(r'["\']?(E\d{2}\.Q\d{2}\.A\d{2})["\']?\s*[:=]\s*(\d+(?:\.\d+)?)', text):
        scores[m.group(1)] = float(m.group(2))
    return scores


def build_prompt(batch):
    lines = []
    for _, r in batch.iterrows():
        lines.append(
            f"item_id: {r['response_id']}\n"
            f"question: {r['question']}\n"
            f"reference_answer: {r['instructor_answer']}\n"
            f"student_answer: {r['student_answer']}\n"
        )
    return INSTRUCTIONS + "\n".join(lines)


def call_model(text, exe, timeout=900):
    tmp = os.path.join(os.environ.get("TEMP", "."), "opencode", f"grade_batch_{os.getpid()}.txt")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    env = dict(os.environ, NO_COLOR="1")
    cmd = [exe, "run", "--model", MODEL_REF, "--format", "json", "--file", tmp,
           "Grade every item in the attached file and return only the JSON object."]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout,
                       cwd=os.path.join(os.environ.get("TEMP", "."), "opencode"))
    texts = []
    for line in r.stdout.splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "text" and ev.get("part", {}).get("text"):
            texts.append(ev["part"]["text"])
    return "\n".join(texts), r.returncode, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--pass-id", default="pass")
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    if a.limit:
        df = df.head(a.limit).copy()

    done = {}
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        for _, r in prev.iterrows():
            done[str(r["response_id"])] = float(r["llm_score"])
        print(f"Resuming: {len(done)} already scored")

    rows = []
    todo = [r for _, r in df.iterrows() if r["response_id"] not in done]
    # keep original order, chunk
    batches = [todo[i:i + a.batch_size] for i in range(0, len(todo), a.batch_size)]
    print(f"{len(todo)} items in {len(batches)} batches (batch_size={a.batch_size})")
    unparsed_total = []
    for bi, chunk in enumerate(batches):
        b = pd.DataFrame(chunk)
        prompt = build_prompt(b)
        for attempt in (1, 2):
            t0 = time.time()
            try:
                text, rc, err = call_model(prompt, a.exe)
            except subprocess.TimeoutExpired:
                text, rc, err = "", -1, "timeout"
            sc = extract_scores(text)
            need = [rid for rid in b["response_id"] if rid not in sc]
            got = {rid: sc[rid] for rid in b["response_id"] if rid in sc}
            print(f"batch {bi+1}/{len(batches)} attempt {attempt}: got {len(got)}/{len(b)} "
                  f"rc={rc} {round(time.time()-t0,1)}s need={need[:8]}")
            for rid, v in got.items():
                rows.append(dict(response_id=rid, llm_score=float(min(5, max(0, round(v)))),
                                 batch_id=f"{a.pass_id}-b{bi+1:03d}", model=MODEL_REF, attempt=attempt))
            if not need:
                break
            # retry only the missing items
            missing_ids = set(need)
            b = b[b["response_id"].isin(missing_ids)]
            prompt = build_prompt(b)
        else:
            unparsed_total.extend(need)
        # persist after every batch (resume safety)
        pd.DataFrame(rows).drop_duplicates("response_id").to_csv(a.out, index=False)

    out = pd.DataFrame(rows).drop_duplicates("response_id")
    out.to_csv(a.out, index=False)
    print(f"Wrote {len(out)} scores to {a.out}; unparsed={len(unparsed_total)}")
    if unparsed_total:
        print("UNPARSED:", unparsed_total[:50])
        sys.exit(2)


if __name__ == "__main__":
    main()
