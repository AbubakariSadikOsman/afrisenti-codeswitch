"""
train_augmented.py
-------------------
Fine-tunes the sentiment classifier on an AUGMENTED train split produced by
`augment.py` (either the lexical-replacement or lang-tag strategy). Uses the
exact same `train_model` routine as `train_baseline.py` so the only
difference between the baseline and augmented runs is the training data --
this keeps the comparison in `evaluate_cs_gap.py` fair.

Usage:
    python src/train_augmented.py --language twi --strategy lexical_replacement
    python src/train_augmented.py --language pcm --strategy lang_tag
"""
import argparse
import os

from train_utils import train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", required=True, choices=["twi", "pcm"])
    ap.add_argument("--strategy", required=True, choices=["lexical_replacement", "lang_tag"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--use_lora", action="store_true",
                     help="Train LoRA adapters instead of full fine-tuning (cheaper; see train_utils.py).")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--use_class_weights", action="store_true",
                     help="Reweight the loss by inverse class frequency to counter class imbalance.")
    args = ap.parse_args()

    suffix = "lexrep" if args.strategy == "lexical_replacement" else "langtag"
    train_csv = os.path.join(args.data_dir, f"{args.language}_train_augmented_{suffix}.csv")
    val_csv = os.path.join(args.data_dir, f"{args.language}_validation.csv")
    output_dir = args.output_dir or f"models/{args.language}_augmented_{suffix}"
    if args.use_lora:
        output_dir += "_lora"

    print(f"Training AUGMENTED ({args.strategy}) model for '{args.language}' -> {output_dir} "
          f"(use_lora={args.use_lora}, use_class_weights={args.use_class_weights})")
    train_model(train_csv, val_csv, output_dir, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr,
                use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout, use_class_weights=args.use_class_weights)


if __name__ == "__main__":
    main()
