# Code-Switching Sentiment Analysis on AfriSenti (Twi & Nigerian Pidgin)

ICS4554 Natural Language Processing — Final Project (Ashesi University)

## Problem

Sentiment classifiers for African languages are typically trained and
evaluated on monolingual text, but real African social-media text is
routinely **code-switched** (e.g. Twi-English "Twinglish", Nigerian
Pidgin-English). This project measures how much a fine-tuned sentiment
classifier's performance drops on code-switched vs. monolingual tweets in
the Twi (`twi`) and Nigerian Pidgin (`pcm`) subsets of
[AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti)
(Muhammad et al., 2023), and tests two lightweight fixes: synthetic
code-switch data augmentation and inline language-tag preprocessing.

## Repository layout

```
afrisenti-codeswitch/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── lexicons.py            # seed word lists used for CS heuristic
│   ├── codeswitch_label.py    # tweet -> {monolingual_L1, monolingual_en, code_switched}
│   ├── data_prep.py           # downloads AfriSenti + applies CS labelling
│   ├── train_utils.py         # shared HF Trainer fine-tuning code
│   ├── train_baseline.py      # fine-tune on original train split
│   ├── augment.py             # lexical-replacement & lang-tag augmentation
│   ├── train_augmented.py     # fine-tune on augmented train split
│   ├── evaluate_cs_gap.py     # monolingual vs. code-switched evaluation
│   └── plot_results.py        # bar chart comparing runs
├── data/        (created by data_prep.py; gitignored)
├── models/      (created by training scripts; gitignored)
└── results/     (created by evaluate_cs_gap.py / plot_results.py)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is strongly recommended (Google Colab / Kaggle both offer a free T4 GPU).
On CPU only, fine-tuning AfroXLMR-base is possible but slow — reduce
`--epochs` and/or `--batch_size` if needed.

## Reproducing the full pipeline

Run from the repository root (`afrisenti-codeswitch/`), with `src/` on the
path (each script does `cd src && python <script>.py ...`, or run with
`python -m` — see below).

```bash
cd src

# 1. Download AfriSenti (twi + pcm) and label every split with the
#    code-switch heuristic.
python data_prep.py --language both

# 2. Train baseline models (no CS-specific handling).
python train_baseline.py --language twi
python train_baseline.py --language pcm

# 3. Evaluate baselines, split by monolingual vs. code-switched test tweets.
python evaluate_cs_gap.py --language twi --model_dir ../models/twi_baseline --run_name twi_baseline
python evaluate_cs_gap.py --language pcm --model_dir ../models/pcm_baseline --run_name pcm_baseline

# 4. Build augmented training sets (pick one or both strategies per language).
python augment.py --language twi --strategy lexical_replacement
python augment.py --language pcm --strategy lexical_replacement
python augment.py --language twi --strategy lang_tag
python augment.py --language pcm --strategy lang_tag

# 5. Train + evaluate the augmented models.
python train_augmented.py --language twi --strategy lexical_replacement
python evaluate_cs_gap.py --language twi \
    --model_dir ../models/twi_augmented_lexrep --run_name twi_augmented_lexrep

python train_augmented.py --language twi --strategy lang_tag
python evaluate_cs_gap.py --language twi \
    --model_dir ../models/twi_augmented_langtag --run_name twi_augmented_langtag --apply_lang_tag

# (repeat the two blocks above for --language pcm)

# 6. Plot the monolingual-vs-code-switched comparison across all runs.
python plot_results.py --results_dir ../results --out ../results/cs_gap_chart.png
```

All paths above assume you run scripts from inside `src/`; data/models/results
are written one directory up. Adjust `--data_dir`/`--results_dir` if you
prefer to run from the repo root instead.

## Optional training extras

`train_baseline.py` and `train_augmented.py` both accept two independent,
optional flags on top of plain full fine-tuning:

- `--use_lora` (plus `--lora_r`, `--lora_alpha`, `--lora_dropout`): trains
  LoRA adapters on AfroXLMR's attention query/value projections instead of
  updating all ~278M parameters, mirroring the adapter-based approach used
  in the Masakhane-Afrisenti SemEval-2023 Task 12 submission. Much cheaper
  to train; output directories get a `_lora` suffix. `evaluate_cs_gap.py`
  detects and loads LoRA checkpoints automatically (no extra flag needed).
- `--use_class_weights`: reweights the training cross-entropy loss by
  inverse class frequency (computed from the training CSV) to counter
  AfriSenti's class imbalance, instead of the default unweighted loss.

Example:

```bash
python train_baseline.py --language twi --use_lora --use_class_weights
python evaluate_cs_gap.py --language twi \
    --model_dir ../models/twi_baseline_lora --run_name twi_baseline_lora
```

## Method summary (see report for full detail)

1. **Code-switch labelling** (`codeswitch_label.py`): since AfriSenti has no
   gold CS labels and there is no mature word-level LID tool for Twi/Pidgin,
   we use lexicon-membership voting over small hand-curated seed lists
   (`lexicons.py`) to bucket each tweet as monolingual-L1, monolingual-English,
   or code-switched. This is a heuristic — see the Limitations subsection of
   the report and the docstrings in `lexicons.py` / `codeswitch_label.py`.
2. **Baseline model**: `Davlan/afro-xlmr-base` fine-tuned for 3-way sentiment
   classification (negative/neutral/positive) on the standard AfriSenti train
   split, evaluated separately on the monolingual and code-switched subsets
   of the test split.
3. **Fixes**:
   - *Lexical-replacement augmentation*: synthesize additional code-switched
     training examples by swapping tokens with their translation-equivalent
     counterpart in the opposite language.
   - *Language-tag preprocessing*: insert inline `<L1>`/`<EN>` tags at
     detected switch points, for both training and test input.
4. **Evaluation**: accuracy, macro-F1, weighted-F1 and per-class F1, computed
   separately for monolingual and code-switched test subsets; the headline
   metric is the **gap** = monolingual macro-F1 − code-switched macro-F1,
   compared before and after each fix.

## Results

Numbers are generated by the pipeline above and written to `results/summary.csv`
and `results/cs_gap_chart.png`. **Fill in `REPORT_RESULTS.md` (or the report's
results table) after running the pipeline on your machine/Colab — this
project was developed without a live GPU sandbox, so the code is
run-verified for logic but the actual accuracy/F1 numbers must come from an
actual training run.**

## Citation

Dataset: Muhammad, S. H. et al. (2023). *AfriSenti: A Twitter Sentiment
Analysis Benchmark for African Languages*. arXiv:2302.08956.
Backbone model: Alabi, J. O. et al. (2022). *Adapting Pre-trained Language
Models to African Languages via Multilingual Adaptive Fine-Tuning*. COLING 2022.
