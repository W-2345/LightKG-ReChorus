"""Collect test metrics and efficiency data from ReChorus seed-2020 logs."""

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORK_LOG_ROOT = ROOT / "work" / "ReChorus1.0" / "log"
LOG_ROOT = WORK_LOG_ROOT if WORK_LOG_ROOT.exists() else ROOT / "log"
OUT = ROOT / "results" / "metrics.csv"
SEED_TAG = "__2020__"

METRIC_RE = re.compile(r"(HR|NDCG)@(\d+):([0-9.]+)")
EPOCH_RE = re.compile(
    r"(?:INFO:root:)?Epoch\s+\d+\s+loss=([0-9.eE+-]+)\s+\[([0-9.]+) s\]"
)
BEST_RE = re.compile(
    r"Best Iter\(dev\)=\s*(\d+).*?\[([0-9.]+) s\]"
)
PARAM_RE = re.compile(r"#params:\s*(\d+)")


def parse_log(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    test_lines = re.findall(r"Test After Training:\s*\(([^)]+)\)", text)
    if not test_lines:
        return None
    metrics = {
        f"{name}@{k}": float(value)
        for name, k, value in METRIC_RE.findall(test_lines[-1])
    }
    epoch_times = [float(seconds) for _, seconds in EPOCH_RE.findall(text)]
    best = BEST_RE.findall(text)
    params = PARAM_RE.findall(text)
    lower_path = str(path).lower()
    dataset = (
        "Grocery_and_Gourmet_Food"
        if "grocery_and_gourmet_food" in lower_path
        else "ml-1m"
    )
    model = (
        "LightKG_no_cos"
        if path.parent.name == "LightKG_no_cos"
        else path.parent.name
    )
    row = {
        "model": model,
        "dataset": dataset,
        "seed": 2020,
        "params": int(params[-1]) if params else "",
        "best_iter": int(best[-1][0]) if best else "",
        "epochs_logged": len(epoch_times),
        "avg_train_sec": (
            round(sum(epoch_times) / len(epoch_times), 3)
            if epoch_times
            else ""
        ),
        "total_train_eval_sec": (
            round(float(best[-1][1]), 2) if best else ""
        ),
        "test": test_lines[-1],
        "log_file": str(path.relative_to(ROOT)),
    }
    for key in ("HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20"):
        row[key] = metrics.get(key, "")
    return row


def main():
    rows = []
    for path in sorted(LOG_ROOT.rglob("*.txt")):
        if SEED_TAG not in path.name:
            continue
        row = parse_log(path)
        if row is not None:
            rows.append(row)

    order = {
        "LightKG": 0,
        "KDA": 1,
        "SLRCPlus": 2,
        "CFKG": 3,
    }
    rows.sort(
        key=lambda row: (
            row["dataset"],
            order.get(row["model"], 99),
            row["log_file"],
        )
    )

    fields = [
        "model",
        "dataset",
        "seed",
        "params",
        "best_iter",
        "epochs_logged",
        "avg_train_sec",
        "total_train_eval_sec",
        "HR@5",
        "NDCG@5",
        "HR@10",
        "NDCG@10",
        "HR@20",
        "NDCG@20",
        "test",
        "log_file",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            row["dataset"],
            row["model"],
            f"HR@10={row['HR@10']}",
            f"NDCG@10={row['NDCG@10']}",
            f"epoch_s={row['avg_train_sec']}",
        )
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
