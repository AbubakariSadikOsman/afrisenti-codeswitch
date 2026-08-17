"""
evaluate_cs_gap.py
-------------------
Core evaluation script. Loads a fine-tuned model, runs it on the AfriSenti
test split for a language, and reports accuracy / macro-F1 / weighted-F1 /
per-class F1 SEPARATELY for:
  - all test examples
  - "monolingual" examples only (cs_label in {monolingual_L1, monolingual_en})
  - "code_switched" examples only (cs_label == code_switched)

The headline number for the report is the GAP = monolingual macro-F1 minus
code-switched macro-F1. Run this once for the baseline model and once for
each augmented model, then compare the gaps with `plot_results.py`.

Usage:
    python src/evaluate_cs_gap.py --language twi --model_dir models/twi_baseline \
        --run_name twi_baseline

    python src/evaluate_cs_gap.py --language pcm --model_dir models/pcm_augmented_langtag \
        --run_name pcm_augmented_langtag --apply_lang_tag
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from augment import tag_language_switches
from train_utils import NUM_LABELS

LABEL_NAMES = ["negative", "neutral", "positive"]


def load_model(model_dir: str):
    """Load a fine-tuned model from `model_dir`. Transparently handles both
    a full fine-tuned checkpoint (from train_baseline.py / train_augmented.py
    with --use_lora not set) and a LoRA adapter checkpoint (--use_lora set),
    which `Trainer.save_model` on a PEFT model saves as an `adapter_config.json`
    + small adapter weight file rather than a full model checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    if os.path.exists(os.path.join(model_dir, "adapter_config.json")):
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_dir)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            peft_config.base_model_name_or_path, num_labels=NUM_LABELS
        )
        model = PeftModel.from_pretrained(base_model, model_dir)
        model = model.merge_and_unload()  # fold adapters into the base weights for fast inference
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


@torch.no_grad()
def predict(texts, tokenizer, model, device, batch_size: int = 32):
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        logits = model(**enc).logits
        preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
    return preds


def score_subset(df_subset: pd.DataFrame, preds_col: str = "pred"):
    if len(df_subset) == 0:
        return None
    y_true = df_subset["label_id"].astype(int).values
    y_pred = df_subset[preds_col].astype(int).values
    return {
        "n": int(len(df_subset)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "report": classification_report(y_true, y_pred, target_names=LABEL_NAMES,
                                          output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", required=True, choices=["twi", "pcm"])
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--run_name", required=True, help="e.g. twi_baseline, pcm_augmented_lexrep")
    ap.add_argument("--apply_lang_tag", action="store_true",
                     help="Set this if the model was trained with the lang_tag strategy, "
                          "so test inputs get the same preprocessing at inference time.")
    args = ap.parse_args()

    test_csv = os.path.join(args.data_dir, f"{args.language}_test.csv")
    df = pd.read_csv(test_csv)

    texts = df["tweet"].astype(str).tolist()
    if args.apply_lang_tag:
        texts = [tag_language_switches(t, args.language) for t in texts]

    tokenizer, model, device = load_model(args.model_dir)
    df["pred"] = predict(texts, tokenizer, model, device)

    monolingual_mask = df["cs_label"].isin(["monolingual_L1", "monolingual_en"])
    cs_mask = df["cs_label"] == "code_switched"

    results = {
        "run_name": args.run_name,
        "language": args.language,
        "model_dir": args.model_dir,
        "overall": score_subset(df),
        "monolingual": score_subset(df[monolingual_mask]),
        "code_switched": score_subset(df[cs_mask]),
    }

    if results["monolingual"] and results["code_switched"]:
        gap_macro_f1 = results["monolingual"]["macro_f1"] - results["code_switched"]["macro_f1"]
        gap_accuracy = results["monolingual"]["accuracy"] - results["code_switched"]["accuracy"]
        results["gap_macro_f1"] = gap_macro_f1
        results["gap_accuracy"] = gap_accuracy
        print(f"\n=== {args.run_name} ===")
        print(f"Monolingual  macro-F1: {results['monolingual']['macro_f1']:.4f}  "
              f"(n={results['monolingual']['n']})")
        print(f"CodeSwitched macro-F1: {results['code_switched']['macro_f1']:.4f}  "
              f"(n={results['code_switched']['n']})")
        print(f"GAP (monolingual - code-switched) macro-F1: {gap_macro_f1:.4f}")
        print(f"GAP (monolingual - code-switched) accuracy : {gap_accuracy:.4f}")
    else:
        print("WARNING: not enough monolingual and/or code-switched examples "
              "in the test set to compute a gap. Check cs_label distribution.")

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, f"{args.run_name}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")

    # Also append a compact row to a running CSV summary for easy comparison /
    # for plot_results.py.
    summary_row = {
        "run_name": args.run_name,
        "language": args.language,
        "overall_macro_f1": results["overall"]["macro_f1"] if results["overall"] else None,
        "monolingual_macro_f1": results["monolingual"]["macro_f1"] if results["monolingual"] else None,
        "code_switched_macro_f1": results["code_switched"]["macro_f1"] if results["code_switched"] else None,
        "gap_macro_f1": results.get("gap_macro_f1"),
        "monolingual_n": results["monolingual"]["n"] if results["monolingual"] else None,
        "code_switched_n": results["code_switched"]["n"] if results["code_switched"] else None,
    }
    summary_path = os.path.join(args.results_dir, "summary.csv")
    summary_df = pd.DataFrame([summary_row])
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        existing = existing[existing["run_name"] != args.run_name]  # replace if re-run
        summary_df = pd.concat([existing, summary_df], ignore_index=True)
    summary_df.to_csv(summary_path, index=False)
    print(f"Updated {summary_path}")


if __name__ == "__main__":
    main()
