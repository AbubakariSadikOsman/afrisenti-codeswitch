"""
train_utils.py
---------------
Shared utilities for fine-tuning a transformer sentiment classifier on
AfriSenti data. Used by both `train_baseline.py` (trained on the original
AfriSenti train split) and `train_augmented.py` (trained on the
code-switch-augmented train split), so the two runs are identical except for
the training data -- this keeps the baseline/augmented comparison fair.

Backbone model: Davlan/afro-xlmr-base (Alabi et al., 2022, COLING;
"Adapting Pre-trained Language Models to African Languages via Multilingual
Adaptive Fine-Tuning"). AfroXLMR was chosen over vanilla XLM-R/mBERT because
it is adaptively fine-tuned specifically on African-language text (including
Twi) and has been shown in the AfriSenti/SemEval-2023 Task 12 shared task
system papers (e.g. HausaNLP, Masakhane-Afrisenti submissions) to
outperform generic multilingual encoders on this benchmark.

Two optional, independently-toggleable extras on top of plain fine-tuning:

  - LoRA / adapter fine-tuning (`use_lora=True`), via the `peft` library.
    Only a small set of low-rank update matrices in the attention layers
    (plus the randomly-initialised classification head) are trained; the
    rest of AfroXLMR's ~278M parameters stay frozen. This mirrors the
    adapter-based approach used in the Masakhane-Afrisenti SemEval-2023
    Task 12 submission, and is far cheaper to train than full fine-tuning.
  - Class-weighted loss (`use_class_weights=True`), which reweights the
    cross-entropy loss by inverse class frequency (computed from the
    training CSV) to counteract AfriSenti's class imbalance (the
    negative/neutral/positive split is rarely close to even).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "Davlan/afro-xlmr-base"
NUM_LABELS = 3  # negative=0, neutral=1, positive=2
MAX_LEN = 128

# AfroXLMR is a RoBERTa/XLM-R-architecture encoder, so its self-attention
# projections are named "query"/"value" (not e.g. "q_proj"/"v_proj" as in
# some other model families). These are the modules LoRA adapters attach to.
LORA_TARGET_MODULES = ["query", "value"]
# The classification head is randomly initialised for this task and must
# stay fully trainable even when everything else is frozen by LoRA.
LORA_MODULES_TO_SAVE = ["classifier"]


def load_csv_as_dataset(csv_path: str, text_col: str = "tweet", label_col: str = "label_id") -> Dataset:
    df = pd.read_csv(csv_path)
    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "labels"})
    df["labels"] = df["labels"].astype(int)
    return Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)


def build_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_dataset(ds: Dataset, tokenizer) -> Dataset:
    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)

    return ds.map(_tok, batched=True)


def compute_class_weights(train_csv: str, label_col: str = "label_id") -> torch.Tensor:
    """Inverse-frequency class weights (sklearn's 'balanced' scheme) computed
    from a training CSV, for use with WeightedLossTrainer."""
    labels = pd.read_csv(train_csv)[label_col].astype(int).values
    classes = np.array([0, 1, 2])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    print(f"Class weights (neg/neu/pos) from {train_csv}: {weights.round(3).tolist()}")
    return torch.tensor(weights, dtype=torch.float)


class WeightedLossTrainer(Trainer):
    """A Trainer that applies a class-weighted cross-entropy loss instead of
    the default (unweighted) loss, to counteract AfriSenti's class imbalance."""

    def __init__(self, *args, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, NUM_LABELS), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def apply_lora(model, r: int = 8, alpha: int = 16, dropout: float = 0.1):
    """Wrap `model` with LoRA adapters on its attention query/value
    projections, leaving the rest of AfroXLMR frozen. Requires `peft`
    (see requirements.txt)."""
    from peft import LoraConfig, TaskType, get_peft_model

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=LORA_MODULES_TO_SAVE,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    weighted_f1 = f1_score(labels, preds, average="weighted")
    precision, recall, f1_per_class, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1, 2], zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "f1_negative": f1_per_class[0],
        "f1_neutral": f1_per_class[1],
        "f1_positive": f1_per_class[2],
    }


def train_model(train_csv: str, val_csv: str, output_dir: str, epochs: int = 5,
                 batch_size: int = 16, lr: float = 2e-5, seed: int = 42,
                 use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 16,
                 lora_dropout: float = 0.1, use_class_weights: bool = False):
    """Fine-tune AfroXLMR for 3-way sentiment classification.

    use_lora: train LoRA adapters (query/value projections + classifier head)
        instead of full fine-tuning. Much cheaper; slightly lower ceiling.
    use_class_weights: reweight the training loss by inverse class frequency
        (computed from `train_csv`) instead of plain cross-entropy.
    """
    tokenizer = build_tokenizer()

    train_ds = tokenize_dataset(load_csv_as_dataset(train_csv), tokenizer)
    val_ds = tokenize_dataset(load_csv_as_dataset(val_csv), tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    if use_lora:
        model = apply_lora(model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # LoRA typically tolerates (and often prefers) a higher learning rate
    # than full fine-tuning, since far fewer parameters are being updated.
    effective_lr = lr * 10 if (use_lora and lr <= 2e-5) else lr

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=effective_lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=25,
        seed=seed,
        report_to=[],
        fp16=torch.cuda.is_available(),
    )

    trainer_cls = Trainer
    trainer_kwargs = {}
    if use_class_weights:
        trainer_cls = WeightedLossTrainer
        trainer_kwargs["class_weights"] = compute_class_weights(train_csv)

    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        **trainer_kwargs,
    )

    trainer.train()
    trainer.save_model(output_dir)  # for a LoRA run this saves only the (small) adapter weights
    tokenizer.save_pretrained(output_dir)

    val_metrics = trainer.evaluate()
    print("Final validation metrics:", val_metrics)
    return trainer, val_metrics
