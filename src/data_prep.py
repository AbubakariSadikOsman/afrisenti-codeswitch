"""
data_prep.py
------------
Downloads the Twi (twi) and Nigerian Pidgin (pcm) subsets of AfriSenti
(Muhammad et al., 2023) from HuggingFace, applies the code-switch heuristic
labeller, and writes CSVs to `data/` for downstream training/evaluation
scripts.

Usage:
    python src/data_prep.py --language twi
    python src/data_prep.py --language pcm
    python src/data_prep.py --language both   # default
"""
import argparse
import os

import pandas as pd
from datasets import load_dataset

from codeswitch_label import label_dataframe

# "HausaNLP/AfriSenti-Twitter" is the original dataset script, which newer
# `datasets` versions reject. "masakhane/afrisenti" is the supported mirror of
# the same data and keeps the same configs ("twi", "pcm").
LEGACY_DATASET_ID = "HausaNLP/AfriSenti-Twitter"
DATASET_ID = "masakhane/afrisenti"
LABEL_MAP = {"positive": 2, "neutral": 1, "negative": 0}


def load_afrisenti_dataset(language: str):
    try:
        return load_dataset(LEGACY_DATASET_ID, language)
    except RuntimeError as exc:
        if "scripts are no longer supported" not in str(exc):
            raise
        print(
            f"Legacy dataset script rejected by datasets; falling back to {DATASET_ID}."
        )
        return load_dataset(DATASET_ID, language)


def prepare_language(language: str, out_dir: str):
    print(f"\n=== Loading AfriSenti/{language} from {DATASET_ID} ===")
    ds = load_afrisenti_dataset(language)

    os.makedirs(out_dir, exist_ok=True)
    for split in ["train", "validation", "test"]:
        df = ds[split].to_pandas()
        df["label_id"] = df["label"].map(LABEL_MAP)
        assert df["label_id"].isna().sum() == 0, "Unexpected label value found."

        df = label_dataframe(df, language, text_col="tweet")

        out_path = os.path.join(out_dir, f"{language}_{split}.csv")
        df.to_csv(out_path, index=False)

        dist = df["cs_label"].value_counts(normalize=True).mul(100).round(1)
        print(f"[{language}/{split}] n={len(df)}  CS-label distribution:")
        print(dist.to_string())

    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", choices=["twi", "pcm", "both"], default="both")
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    langs = ["twi", "pcm"] if args.language == "both" else [args.language]
    for lang in langs:
        prepare_language(lang, args.out_dir)

    print("\nDone. CSVs written to:", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
