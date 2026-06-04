import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


LABEL_ORDER = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text_combined"] = out["text_combined"].fillna("")
    out = out[out["sentiment"].isin(LABEL2ID.keys())]
    out["label"] = out["sentiment"].map(LABEL2ID)
    return out


def maybe_subsample(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(acc),
        "weighted_precision": float(precision_w),
        "weighted_recall": float(recall_w),
        "weighted_f1": float(f1_w),
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a multilingual transformer model for ABSA sentiment labels.")
    parser.add_argument("--train-path", default="data/train_mabsa.csv")
    parser.add_argument("--validation-path", default="data/validation_mabsa.csv")
    parser.add_argument("--test-path", default="data/test_mabsa.csv")
    parser.add_argument("--model-name", default="xlm-roberta-base")
    parser.add_argument("--output-dir", default="llm_absa_output")
    parser.add_argument("--metrics-path", default="llm_metrics.json")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-train-samples", type=int, default=120000)
    parser.add_argument("--max-validation-samples", type=int, default=30000)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision.")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 mixed precision (recommended for RTX 30/40 series).")
    parser.add_argument("--warmup-steps", type=int, default=500, help="Number of warmup steps.")
    parser.add_argument("--save-steps", type=int, default=2000, help="Save checkpoint every X steps.")
    parser.add_argument("--logging-steps", type=int, default=100, help="Log metrics every X steps.")
    parser.add_argument("--resume-from-checkpoint", action="store_true", help="Resume training from latest checkpoint in output-dir.")
    args = parser.parse_args()

    train_df = normalize_frame(pd.read_csv(args.train_path))
    val_df = normalize_frame(pd.read_csv(args.validation_path))
    test_df = normalize_frame(pd.read_csv(args.test_path))

    train_df = maybe_subsample(train_df, args.max_train_samples, args.seed)
    val_df = maybe_subsample(val_df, args.max_validation_samples, args.seed)
    if args.max_test_samples > 0:
        test_df = maybe_subsample(test_df, args.max_test_samples, args.seed)

    print(f"Training rows: {len(train_df)} | Validation rows: {len(val_df)}")
    print(f"Model: {args.model_name}")

    train_ds = Dataset.from_pandas(train_df[["text_combined", "label"]], preserve_index=False)
    val_ds = Dataset.from_pandas(val_df[["text_combined", "label"]], preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_ORDER),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    def tokenize_batch(batch):
        return tokenizer(batch["text_combined"], truncation=True, max_length=args.max_length)

    train_ds = train_ds.map(tokenize_batch, batched=True)
    val_ds = val_ds.map(tokenize_batch, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    use_bf16 = args.bf16 and torch.cuda.is_bf16_supported()
    use_fp16 = args.fp16 and not use_bf16
    print(f"Mixed Precision: bf16={use_bf16}, fp16={use_fp16}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        warmup_steps=args.warmup_steps,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
        fp16=use_fp16,
        bf16=use_bf16,
        save_total_limit=3,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    resume = args.resume_from_checkpoint
    if resume:
        # Check if there are actually checkpoints in the output_dir
        checkpoints = list(output_dir.glob("checkpoint-*"))
        if not checkpoints:
            print("No checkpoints found in output_dir. Starting from scratch.")
            resume = False

    trainer.train(resume_from_checkpoint=resume)
    metrics = trainer.evaluate()
    test_ds = Dataset.from_pandas(test_df[["text_combined", "label"]], preserve_index=False)
    test_ds = test_ds.map(tokenize_batch, batched=True)
    test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
    trainer.save_model(str(output_dir / "best_model"))

    cleaned_metrics = {k: float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else v for k, v in metrics.items()}
    cleaned_test_metrics = {
        k: float(v) if isinstance(v, (np.floating, np.float32, np.float64)) else v for k, v in test_metrics.items()
    }
    cleaned_metrics.update(cleaned_test_metrics)
    cleaned_metrics.update(
        {
            "model_name": args.model_name,
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "labels": LABEL_ORDER,
        }
    )

    with open(args.metrics_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_metrics, f, indent=2)

    print(f"Saved model to {output_dir / 'best_model'}")
    print(f"Saved metrics to {args.metrics_path}")


if __name__ == "__main__":
    main()
