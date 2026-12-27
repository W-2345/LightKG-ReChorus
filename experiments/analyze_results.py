"""Create Markdown summary tables and data-driven analysis notes."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.csv"
TABLE_OUT = ROOT / "results" / "summary_table.md"
ANALYSIS_OUT = ROOT / "results" / "analysis.md"

MODEL_ORDER = ["LightKG", "KDA", "SLRCPlus", "CFKG"]
DATASETS = ["Grocery_and_Gourmet_Food", "ml-1m"]


def load_rows():
    with METRICS.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in (
            "HR@10",
            "NDCG@10",
            "avg_train_sec",
            "params",
            "best_iter",
        ):
            row[key] = float(row[key]) if row[key] != "" else None
    return rows


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    rows = load_rows()
    lines = [
        "| 数据集 | 模型 | HR@10 | NDCG@10 | 参数量 | 平均训练秒/轮 | 最佳轮次 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        subset = {r["model"]: r for r in rows if r["dataset"] == dataset}
        for model in MODEL_ORDER:
            if model not in subset:
                continue
            row = subset[model]
            params_m = (
                f"{row['params'] / 1e6:.3f}M"
                if row["params"] is not None
                else "—"
            )
            lines.append(
                f"| {dataset} | {model} | {fmt(row['HR@10'])} | "
                f"{fmt(row['NDCG@10'])} | {params_m} | "
                f"{fmt(row['avg_train_sec'], 2)} | "
                f"{int(row['best_iter']) if row['best_iter'] is not None else '—'} |"
            )
    TABLE_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    analysis = ["# 自动汇总", ""]
    for dataset in DATASETS:
        subset = [
            r
            for r in rows
            if r["dataset"] == dataset and r["model"] in MODEL_ORDER
        ]
        if not subset:
            continue
        by_hr = max(subset, key=lambda r: r["HR@10"] or -1)
        by_ndcg = max(subset, key=lambda r: r["NDCG@10"] or -1)
        lightkg = next((r for r in subset if r["model"] == "LightKG"), None)
        analysis.append(f"## {dataset}")
        analysis.append(
            f"- HR@10 最高：{by_hr['model']} ({fmt(by_hr['HR@10'])})"
        )
        analysis.append(
            f"- NDCG@10 最高：{by_ndcg['model']} ({fmt(by_ndcg['NDCG@10'])})"
        )
        if lightkg is not None:
            analysis.append(
                f"- LightKG：HR@10={fmt(lightkg['HR@10'])}，"
                f"NDCG@10={fmt(lightkg['NDCG@10'])}，"
                f"平均 {fmt(lightkg['avg_train_sec'], 2)} 秒/轮"
            )
            for other in subset:
                if other["model"] == "LightKG":
                    continue
                speed_ratio = (
                    other["avg_train_sec"] / lightkg["avg_train_sec"]
                    if lightkg["avg_train_sec"]
                    else None
                )
                if speed_ratio:
                    analysis.append(
                        f"- LightKG 相对 {other['model']} 的训练速度倍率："
                        f"{speed_ratio:.2f}×"
                    )
        analysis.append("")
    ANALYSIS_OUT.write_text("\n".join(analysis), encoding="utf-8")
    print(TABLE_OUT)
    print(ANALYSIS_OUT)


if __name__ == "__main__":
    main()
