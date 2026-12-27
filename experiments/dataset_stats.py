"""Compute report statistics for the two ReChorus datasets."""

import ast
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORK_DATA = ROOT / "work" / "ReChorus1.0" / "data"
DATA = WORK_DATA if WORK_DATA.exists() else ROOT / "data"
OUT = ROOT / "results" / "dataset_stats.csv"


def read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def parse_list(value):
    if not value:
        return []
    return list(ast.literal_eval(value))


def stats_for(dataset):
    folder = DATA / dataset
    train = read_rows(folder / "train.csv")
    dev = read_rows(folder / "dev.csv")
    test = read_rows(folder / "test.csv")
    all_rows = train + dev + test
    users = {row["user_id"] for row in all_rows}
    items = {row["item_id"] for row in all_rows}

    with (folder / "item_meta.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        metadata = list(reader)
        columns = reader.fieldnames or []

    item_relations = [col for col in columns if col.startswith("r_")]
    attributes = [col for col in columns if col.startswith("i_")]
    triplets = 0
    for row in metadata:
        for relation in item_relations:
            triplets += len(parse_list(row[relation]))
        for attribute in attributes:
            if float(row[attribute]) != 0:
                triplets += 1

    return {
        "dataset": dataset,
        "train": len(train),
        "dev": len(dev),
        "test": len(test),
        "interactions": len(all_rows),
        "users": len(users),
        "items": len(items),
        "item_meta_rows": len(metadata),
        "item_relations": len(item_relations),
        "attributes": len(attributes),
        "kg_triplets_including_attrs": triplets,
    }


def main():
    rows = [
        stats_for("Grocery_and_Gourmet_Food"),
        stats_for("ml-1m"),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
