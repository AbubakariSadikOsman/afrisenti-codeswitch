"""
train_baseline.py
------------------
Fine-tunes the baseline sentiment classifier on the ORIGINAL (un-augmented)
AfriSenti train split for a given language. This is the model whose
performance gap between monolingual and code-switched test examples we
measure in `evaluate_cs_gap.py`.

Usage:
    python src/train_baseline.py --language twi
    python src/train_baseline.py --language pcm
"""
import argparse
import os

from train_utils import train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", required=True, choices=["twi", "pcm"])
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

    train_csv = os.path.join(args.data_dir, f"{args.language}_train.csv")
    val_csv = os.path.join(args.data_dir, f"{args.language}_validation.csv")
    output_dir = args.output_dir or f"models/{args.language}_baseline"
    if args.use_lora:
        output_dir += "_lora"

    print(f"Training BASELINE model for '{args.language}' -> {output_dir} "
          f"(use_lora={args.use_lora}, use_class_weights={args.use_class_weights})")
    train_model(train_csv, val_csv, output_dir, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr,
                use_lora=args.use_lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout, use_class_weights=args.use_class_weights)


if __name__ == "__main__":
    main()
