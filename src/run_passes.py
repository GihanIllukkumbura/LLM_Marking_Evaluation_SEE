"""Launch the three independent DeepSeek scoring passes in parallel and wait."""
import os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLE = os.path.join(ROOT, "research-framework", "work", "05_results", "T-03", "sample.csv")
OUTDIR = os.path.join(ROOT, "research-framework", "work", "05_results", "T-03")
PY = sys.executable

procs, logs = [], []
for p in (1, 2, 3):
    out = os.path.join(OUTDIR, f"pass{p}_scores.csv")
    log = open(os.path.join(OUTDIR, f"pass{p}.log"), "w", encoding="utf-8")
    cmd = [PY, os.path.join(ROOT, "src", "score_llm.py"),
           "--data", SAMPLE, "--out", out, "--batch-size", "30", "--pass-id", f"pass{p}"]
    print("START", " ".join(cmd), flush=True)
    procs.append((p, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
    logs.append(log)

t0 = time.time()
while True:
    alive = [p for p, pr in procs if pr.poll() is None]
    if not alive:
        break
    print(f"t={int(time.time()-t0)}s still running: {alive}", flush=True)
    time.sleep(60)

for p, pr in procs:
    print(f"pass{p} exit={pr.returncode}", flush=True)
for log in logs:
    log.close()
print("DONE", flush=True)
