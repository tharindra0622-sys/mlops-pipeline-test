"""
collect_dataset.py  (v2 — with ML metrics)
───────────────────────────────────────────
Collects step-level rows + ML metrics from MLOps pipeline runs.
Produces mlops_dataset_v2.csv with ~10,000 rows and 41 columns.

Usage:
    python collect_dataset.py

Requirements:
    pip install requests pandas
"""

import requests
import pandas as pd
import time
from datetime import datetime

# ── CONFIG ────────────────────────────────────────────────
TOKEN    = "your_github_token_here"
REPO     = "tharindra0622-sys/mlops-pipeline-test"
WORKFLOW = "mlops_pipeline.yml"
OUTPUT   = "mlops_dataset_v2.csv"
# ─────────────────────────────────────────────────────────

HEADERS = {
    "Authorization": f"token {TOKEN}",
    "Accept": "application/vnd.github.v3+json"
}

# MLOps stage name mapping
STAGE_MAP = {
    "Data Ingestion":      "ingest",
    "Data Validation":     "validate",
    "Feature Engineering": "feature",
    "Model Training":      "train",
    "Model Evaluation":    "evaluate",
    "Model Registration":  "register",
    "Model Deployment":    "deploy",
    "Checkout":            "setup",
    "Setup Python":        "setup",
    "Install Dependencies":"setup",
}

# All ML metric keys expected from logs
METRIC_KEYS = [
    "data_rows", "num_features", "ingest_duration_s",
    "null_count", "duplicate_count", "validation_passed",
    "feature_eng_duration_s", "scaled_features",
    "train_duration_s", "model_size_kb", "train_samples",
    "test_samples", "model_type_enc",
    "accuracy", "f1_score", "precision", "recall", "roc_auc",
    "meets_threshold", "model_registered", "registry_duration_s",
    "model_deployed", "deploy_duration_s",
]

def get_all_runs():
    all_runs, page = [], 1
    print("Fetching workflow runs...")
    while True:
        r = requests.get(
            f"https://api.github.com/repos/{REPO}/actions/runs",
            headers=HEADERS,
            params={"workflow_id": WORKFLOW, "per_page": 100, "page": page}
        )
        if r.status_code != 200:
            print(f"  Error: {r.status_code} — check your TOKEN")
            break
        data = r.json().get("workflow_runs", [])
        if not data:
            break
        all_runs.extend(data)
        print(f"  Page {page}: {len(data)} runs (total: {len(all_runs)})")
        page += 1
        time.sleep(0.5)
    return all_runs

def get_jobs(run_id):
    r = requests.get(
        f"https://api.github.com/repos/{REPO}/actions/runs/{run_id}/jobs",
        headers=HEADERS
    )
    return r.json().get("jobs", []) if r.status_code == 200 else []

def get_job_logs(job_id):
    """Fetch and parse METRIC lines from job logs."""
    r = requests.get(
        f"https://api.github.com/repos/{REPO}/actions/jobs/{job_id}/logs",
        headers=HEADERS,
        allow_redirects=True
    )
    metrics = {}
    if r.status_code == 200:
        for line in r.text.split('\n'):
            if 'METRIC ' in line:
                try:
                    part      = line.split('METRIC ')[1].strip()
                    key, val  = part.split('=')
                    metrics[key.strip()] = float(val.strip())
                except:
                    pass
    return metrics

def calc_duration(start, end):
    try:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        s   = datetime.strptime(start, fmt)
        e   = datetime.strptime(end,   fmt)
        return int((e - s).total_seconds())
    except:
        return None

def get_failed_step(steps):
    for step in steps:
        if step.get("conclusion") == "failure":
            return step.get("name", "unknown")
    return None

# ── MAIN ──────────────────────────────────────────────────
print("=" * 60)
print("MLOps Dataset Collector v2 (with ML metrics)")
print("=" * 60)

all_runs  = get_all_runs()
completed = [r for r in all_runs if r["status"] == "completed"]
print(f"\nTotal runs:     {len(all_runs)}")
print(f"Completed runs: {len(completed)}")

rows = []

for idx, run in enumerate(completed, 1):
    if idx % 50 == 0:
        print(f"  Processing run {idx}/{len(completed)}...")

    run_duration = calc_duration(
        run.get("created_at",""), run.get("updated_at",""))

    jobs = get_jobs(run["id"])

    for job in jobs:
        # ── Fetch ML metrics from logs ────────────────────
        job_metrics  = get_job_logs(job["id"])
        job_duration = calc_duration(
            job.get("started_at",""), job.get("completed_at",""))

        steps            = job.get("steps", [])
        failed_step_name = get_failed_step(steps)

        for step in steps:
            step_duration = calc_duration(
                step.get("started_at",""), step.get("completed_at",""))

            mlops_stage = STAGE_MAP.get(step["name"], "other")

            row = {
                # ── Identifiers ──────────────────────────
                "run_id":               run["id"],
                "run_number":           run["run_number"],
                "run_attempt":          run["run_attempt"],

                # ── Pipeline metadata ────────────────────
                "pipeline_type":        "MLOps",
                "workflow_name":        run.get("name", ""),
                "event":                run.get("event", ""),
                "head_branch":          run.get("head_branch", ""),

                # ── Run-level ────────────────────────────
                "run_conclusion":       run.get("conclusion", ""),
                "run_status":           run.get("status", ""),
                "run_duration_s":       run_duration,
                "created_at":           run.get("created_at", ""),
                "updated_at":           run.get("updated_at", ""),

                # ── Job-level ────────────────────────────
                "job_name":             job.get("name", ""),
                "job_conclusion":       job.get("conclusion", ""),
                "job_duration_s":       job_duration,

                # ── Step-level ───────────────────────────
                "step_number":          step.get("number"),
                "step_name":            step.get("name", ""),
                "step_conclusion":      step.get("conclusion", ""),
                "step_duration_s":      step_duration,
                "step_started_at":      step.get("started_at", ""),
                "step_completed_at":    step.get("completed_at", ""),

                # ── MLOps labels ─────────────────────────
                "mlops_stage":          mlops_stage,
                "failed_at_stage":      failed_step_name,
                "is_setup_step":        1 if mlops_stage == "setup" else 0,
                "is_mlops_step":        1 if mlops_stage != "setup" else 0,

                # ── ML Metrics (from logs) ────────────────
                "data_rows":            job_metrics.get("data_rows"),
                "num_features":         job_metrics.get("num_features"),
                "ingest_duration_s":    job_metrics.get("ingest_duration_s"),
                "null_count":           job_metrics.get("null_count"),
                "duplicate_count":      job_metrics.get("duplicate_count"),
                "validation_passed":    job_metrics.get("validation_passed"),
                "feature_eng_duration_s": job_metrics.get("feature_eng_duration_s"),
                "scaled_features":      job_metrics.get("scaled_features"),
                "train_duration_s":     job_metrics.get("train_duration_s"),
                "model_size_kb":        job_metrics.get("model_size_kb"),
                "train_samples":        job_metrics.get("train_samples"),
                "test_samples":         job_metrics.get("test_samples"),
                "model_type_enc":       job_metrics.get("model_type_enc"),
                "accuracy":             job_metrics.get("accuracy"),
                "f1_score":             job_metrics.get("f1_score"),
                "precision":            job_metrics.get("precision"),
                "recall":               job_metrics.get("recall"),
                "roc_auc":              job_metrics.get("roc_auc"),
                "meets_threshold":      job_metrics.get("meets_threshold"),
                "model_registered":     job_metrics.get("model_registered"),
                "registry_duration_s":  job_metrics.get("registry_duration_s"),
                "model_deployed":       job_metrics.get("model_deployed"),
                "deploy_duration_s":    job_metrics.get("deploy_duration_s"),

                # ── Target labels ────────────────────────
                "label":                1 if run.get("conclusion") == "failure" else 0,
                "step_failed":          1 if step.get("conclusion") == "failure" else 0,
            }
            rows.append(row)

    time.sleep(0.3)

# ── SAVE ──────────────────────────────────────────────────
df = pd.DataFrame(rows)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 60)
print(f"Dataset saved: {OUTPUT}")
print("=" * 60)
print(f"Total rows:      {len(df):,}")
print(f"Total runs:      {df['run_id'].nunique():,}")
print(f"Total columns:   {len(df.columns)}")

print(f"\nRun outcomes:")
print(df.drop_duplicates('run_id')['run_conclusion'].value_counts().to_string())

print(f"\nLabel balance:")
print(df.drop_duplicates('run_id')['label'].value_counts().to_string())

print(f"\nML Metrics coverage (non-null %):")
ml_cols = ["data_rows","accuracy","f1_score","train_duration_s","model_size_kb"]
for col in ml_cols:
    pct = df[col].notna().mean() * 100
    print(f"  {col:<25} {pct:.1f}%")

print("=" * 60)
