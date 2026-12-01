import argparse
import glob
import os

import pandas as pd

from summarize_classification import summarize

TABLES = {
    "test_accuracy": "accuracy",
    "test_balanced_accuracy": "balanced_accuracy",
    "test_auroc": "auroc",
}


def discover_datasets(results_root="./results"):
    datasets = []
    for path in sorted(glob.glob(os.path.join(results_root, "*"))):
        if os.path.isdir(os.path.join(path, "classification")):
            datasets.append(os.path.basename(path))
    return datasets


def build_table(summaries, metric):
    table = pd.DataFrame({dataset: summary[metric] for dataset, summary in summaries.items()})
    table.index.name = "method"
    return table.fillna("-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine per-dataset classification summaries into markdown tables."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="*",
        default=None,
        help="Datasets to include (default: all datasets with classification results)",
    )
    parser.add_argument("--out-dir", type=str, default="./results")
    args = parser.parse_args()

    datasets = args.datasets if args.datasets else discover_datasets()
    summaries = {dataset: summarize(dataset) for dataset in datasets}

    for metric, label in TABLES.items():
        table = build_table(summaries, metric)
        md = table.to_markdown()

        out_path = os.path.join(args.out_dir, f"summary_{label}.md")
        with open(out_path, "w") as f:
            f.write(md + "\n")

        print(f"## {label}\n")
        print(md)
        print(f"\nSaved to {out_path}\n")
