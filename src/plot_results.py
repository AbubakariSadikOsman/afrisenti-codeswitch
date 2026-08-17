"""
plot_results.py
----------------
Reads results/summary.csv (built up incrementally by evaluate_cs_gap.py) and
produces a grouped bar chart comparing monolingual vs. code-switched macro-F1
across runs (baseline vs. augmented, per language) -- the key figure for the
report's Solution and Evaluation section.

Usage:
    python src/plot_results.py --results_dir results --out results/cs_gap_chart.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out", default="results/cs_gap_chart.png")
    args = ap.parse_args()

    summary_path = os.path.join(args.results_dir, "summary.csv")
    df = pd.read_csv(summary_path)
    df = df.sort_values(["language", "run_name"])

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(df))
    width = 0.35

    ax.bar([i - width / 2 for i in x], df["monolingual_macro_f1"], width, label="Monolingual")
    ax.bar([i + width / 2 for i in x], df["code_switched_macro_f1"], width, label="Code-switched")

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["run_name"], rotation=30, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Monolingual vs. Code-Switched Macro-F1 by Run")
    ax.legend()
    ax.set_ylim(0, 1)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved chart to {args.out}")

    print("\nSummary table:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
