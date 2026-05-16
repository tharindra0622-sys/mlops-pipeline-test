"""
trigger_runs.py
───────────────
Triggers 1,200 GitHub Actions MLOps pipeline runs.
Distribution: 65% success / 35% failure (realistic real-world ratio)
Expected output: ~10,000 step-level rows after collection.

Usage:
    python trigger_runs.py

Requirements:
    pip install requests
"""

import requests
import time
import random
from collections import Counter

# ── CONFIG ────────────────────────────────────────────────
TOKEN    = "your_github_token_here"
REPO     = "tharindra0622-sys/mlops-pipeline-test"
WORKFLOW = "mlops_pipeline.yml"
BRANCH   = "main"
DELAY_SECONDS = 2
# ─────────────────────────────────────────────────────────

URL = f"https://api.github.com/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches"
HEADERS = {
    "Authorization": f"token {TOKEN}",
    "Accept": "application/vnd.github.v3+json",
    "Content-Type": "application/json"
}

# ── RUN PLAN ──────────────────────────────────────────────
#
#  Total: 1,200 runs
#  ┌─────────────────────────────────────────────────┐
#  │  SUCCESS  780 runs  (65%)                        │
#  │  FAILURE  420 runs  (35%)                        │
#  │    ├── ingest     60 runs  (5%)                  │
#  │    ├── validate   60 runs  (5%)                  │
#  │    ├── feature    60 runs  (5%)                  │
#  │    ├── train      60 runs  (5%)                  │
#  │    ├── evaluate   60 runs  (5%)                  │
#  │    ├── register   60 runs  (5%)                  │
#  │    └── deploy     60 runs  (5%)                  │
#  └─────────────────────────────────────────────────┘

RUN_PLAN = [
    # ── SUCCESS RUNS (780 total) ──────────────────────────
    ("none", "rf",  260),
    ("none", "xgb", 260),
    ("none", "lr",  260),

    # ── FAILURE RUNS (420 total, 60 per stage) ───────────
    ("ingest",   "rf",  30), ("ingest",   "xgb", 20), ("ingest",   "lr", 10),
    ("validate", "rf",  30), ("validate", "xgb", 20), ("validate", "lr", 10),
    ("feature",  "rf",  30), ("feature",  "xgb", 20), ("feature",  "lr", 10),
    ("train",    "rf",  30), ("train",    "xgb", 20), ("train",    "lr", 10),
    ("evaluate", "rf",  30), ("evaluate", "xgb", 20), ("evaluate", "lr", 10),
    ("register", "rf",  30), ("register", "xgb", 20), ("register", "lr", 10),
    ("deploy",   "rf",  30), ("deploy",   "xgb", 20), ("deploy",   "lr", 10),
]

# Build and shuffle run list (realistic mixed order)
runs = []
for fail_stage, model_type, count in RUN_PLAN:
    for _ in range(count):
        runs.append({"fail_stage": fail_stage, "model_type": model_type})

random.seed(42)
random.shuffle(runs)

# ── SUMMARY ───────────────────────────────────────────────
success_runs = [r for r in runs if r["fail_stage"] == "none"]
failure_runs = [r for r in runs if r["fail_stage"] != "none"]

print("=" * 60)
print("MLOps Pipeline Run Trigger")
print("=" * 60)
print(f"Total runs:        {len(runs):,}")
print(f"Success runs:      {len(success_runs):,}  ({len(success_runs)/len(runs)*100:.0f}%)")
print(f"Failure runs:      {len(failure_runs):,}  ({len(failure_runs)/len(runs)*100:.0f}%)")
print(f"Expected rows:     ~{len(runs) * 9:,}")
print(f"Trigger time:      ~{len(runs) * DELAY_SECONDS / 60:.0f} min")
print(f"Actions minutes:   ~{len(runs) * 1} min (within free tier)")
print("-" * 60)
stage_counts = Counter(r["fail_stage"] for r in runs)
print("Breakdown by stage:")
for stage, count in sorted(stage_counts.items()):
    label = "SUCCESS" if stage == "none" else f"FAIL @ {stage}"
    bar   = "█" * (count // 10)
    print(f"  {label:<22} {count:4d}  {bar}")
print("=" * 60)
input("\nPress ENTER to start (Ctrl+C to cancel)...")

# ── TRIGGER ───────────────────────────────────────────────
triggered, errors = 0, 0

for i, run in enumerate(runs, 1):
    payload = {
        "ref": BRANCH,
        "inputs": {"fail_stage": run["fail_stage"], "model_type": run["model_type"]}
    }
    try:
        r = requests.post(URL, headers=HEADERS, json=payload, timeout=10)
        if r.status_code == 204:
            triggered += 1
            print(f"[{i:4d}/{len(runs)}] ✓ | stage={run['fail_stage']:<10} model={run['model_type']}")
        else:
            errors += 1
            print(f"[{i:4d}/{len(runs)}] ✗ | {r.status_code}: {r.text[:60]}")
    except Exception as e:
        errors += 1
        print(f"[{i:4d}/{len(runs)}] ✗ | ERROR: {e}")
    time.sleep(DELAY_SECONDS)

print("=" * 60)
print(f"Done! Triggered: {triggered} | Errors: {errors}")
print("Wait 15-20 min, then run: python collect_dataset.py")
print("=" * 60)
