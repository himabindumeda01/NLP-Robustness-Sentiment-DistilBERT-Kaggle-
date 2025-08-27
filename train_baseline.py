#!/usr/bin/env python
import argparse, os, re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)
import evaluate, json

def load_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(f"File not found: {p.resolve()}")
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.read_csv(p, encoding="latin-1")

def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    # Kaggle IMDB 50K reviews
    if "review" in cols and "sentiment" in cols:
        t = cols["review"]; s = cols["sentiment"]
        out = df[[t,s]].rename(columns={t:"text", s:"sentiment"})
        out["label"] = (out["sentiment"].astype(str).str.lower().str.strip()=="positive").astype(int)
        return out[["text","label"]].dropna()
    # IMDb Top 1000
    if "overview" in cols and "imdb_rating" in cols:
        t = cols["overview"]; r = cols["imdb_rating"]
        out = df[[t,r]].rename(columns={t:"text", r:"rating"}).dropna(subset=["text","rating"])
        out["label"] = (pd.to_numeric(out["rating"], errors="coerce").fillna(0) >= 7.0).astype(int)
        return out[["text","label"]]
    raise ValueError(f"Unsupported columns. Found: {list(df.columns)[:10]}")

def tokenize_batch(tokenizer, examples):
    return tokenizer(examples["text"], truncation=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True, help="Path to Kaggle CSV (imdb_top_1000.csv or IMDB Dataset.csv)")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_train", type=int, default=16)
    ap.add_argument("--batch_eval", type=int, default=32)
    ap.add_argument("--out_dir", default="nlp-robustness-sentiment")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir/"models"/"baseline").mkdir(parents=True, exist_ok=True)
    (out_dir/"data"/"splits").mkdir(parents=True, exist_ok=True)
    (out_dir/"results").mkdir(parents=True, exist_ok=True)

    raw = load_any(args.data_path)
    df = normalize_df(raw).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    val_df,   test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])

    # save splits for later scripts
    splits_dir = out_dir/"data"/"splits"
    train_df.to_csv(splits_dir/"train.csv", index=False)
    val_df.to_csv(splits_dir/"val.csv", index=False)
    test_df.to_csv(splits_dir/"test.csv", index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
        "test": Dataset.from_pandas(test_df, preserve_index=False),
    }).map(lambda x: tokenize_batch(tokenizer, x), batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)

    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": metric_acc.compute(predictions=preds, references=labels)["accuracy"],
                "f1": metric_f1.compute(predictions=preds, references=labels)["f1"]}

    # version-resilient TrainingArguments
    try:
        targs = TrainingArguments(
            output_dir=str(out_dir/"models"/"baseline"),
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=50,
            learning_rate=2e-5,
            per_device_train_batch_size=args.batch_train,
            per_device_eval_batch_size=args.batch_eval,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            report_to="none",
        )
    except TypeError:
        targs = TrainingArguments(
            output_dir=str(out_dir/"models"/"baseline"),
            learning_rate=2e-5,
            per_device_train_batch_size=args.batch_train,
            per_device_eval_batch_size=args.batch_eval,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            logging_steps=50,
        )

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=ds["train"], eval_dataset=ds["validation"],
        tokenizer=tokenizer, data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    trainer.train()
    test_metrics = trainer.evaluate(ds["test"])

    # save metrics
    metrics_path = out_dir/"results"/"baseline_metrics.json"
    with open(metrics_path, "w") as f: json.dump(test_metrics, f, indent=2)
    # save model
    trainer.save_model(out_dir/"models"/"baseline")
    tokenizer.save_pretrained(out_dir/"models"/"baseline")
    print("Saved:", metrics_path.resolve())

if __name__ == "__main__":
    main()
