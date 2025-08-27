#!/usr/bin/env python
import argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt, re, unicodedata, random
from pathlib import Path
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)
import evaluate, torch

# attack / defense (match evaluate_robustness.py)
def noisy_typo(text, p=0.06):
    chars = list(text); i = 0
    while i < len(chars)-1:
        if chars[i].isalpha() and chars[i+1].isalpha() and random.random() < p:
            if random.random() < 0.5:
                chars[i], chars[i+1] = chars[i+1], chars[i]; i += 2; continue
            else:
                chars[i] = ''
        i += 1
    return ''.join(chars)
def random_whitespace_noise(text, p=0.03):
    import re
    return re.sub(r"\s+", " ", "".join(ch + (" " if random.random()<p and ch.isalpha() else "") for ch in text))
def synonym_swap(text, p=0.08):
    # keep simple (no wordnet dependency for speed/portability)
    return text
def attack_pipeline(text):
    x = noisy_typo(text, p=0.06); x = random_whitespace_noise(x, p=0.03); x = synonym_swap(x, p=0.08); return x
def normalize_text(text):
    x = unicodedata.normalize("NFKD", text).encode("ascii","ignore").decode("ascii","ignore")
    x = x.lower(); x = re.sub(r"\s+", " ", x); x = re.sub(r"([!?.]){2,}", r"\1", x); x = re.sub(r"(.)\1{2,}", r"\1\1", x); return x.strip()

def tokenize_batch(tokenizer, examples):
    return tokenizer(examples["text"], truncation=True)

def eval_df(df_part, mdl, tokenizer, device):
    import numpy as np
    from transformers import PreTrainedModel
    texts = df_part["text"].tolist(); labels = df_part["label"].tolist()
    preds = []
    mdl.to(device).eval()
    for i in range(0, len(texts), 32):
        enc = tokenizer(texts[i:i+32], truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = mdl(**enc).logits
        preds.extend(torch.softmax(logits, dim=-1).argmax(dim=-1).cpu().numpy().tolist())
    acc = accuracy_score(labels, preds); f1 = f1_score(labels, preds)
    return acc, f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_dir", required=True, help="Path to baseline model dir")
    ap.add_argument("--splits_dir", required=True, help="Path to data/splits with train/val/test.csv")
    ap.add_argument("--out_model_dir", default="nlp-robustness-sentiment/models/adversarial")
    ap.add_argument("--results_dir", default="nlp-robustness-sentiment/robustness_results")
    ap.add_argument("--augment_k", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    Path(args.out_model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(Path(args.splits_dir)/"train.csv")
    val_df   = pd.read_csv(Path(args.splits_dir)/"val.csv")
    test_df  = pd.read_csv(Path(args.splits_dir)/"test.csv")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model_dir, num_labels=2)

    # augment subset with attacked samples
    k = min(args.augment_k, len(train_df))
    subset = train_df.sample(n=k, random_state=42).copy()
    subset["text"] = subset["text"].apply(attack_pipeline)
    aug_train = pd.concat([train_df, subset], ignore_index=True).sample(frac=1.0, random_state=42)

    ds_aug = DatasetDict({
        "train": Dataset.from_pandas(aug_train, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
    }).map(lambda x: tokenize_batch(tokenizer, x), batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    metric_acc = evaluate.load("accuracy"); metric_f1 = evaluate.load("f1")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": metric_acc.compute(predictions=preds, references=labels)["accuracy"],
                "f1": metric_f1.compute(predictions=preds, references=labels)["f1"]}

    try:
        targs = TrainingArguments(
            output_dir=args.out_model_dir,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=100,
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            report_to="none",
        )
    except TypeError:
        targs = TrainingArguments(
            output_dir=args.out_model_dir,
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            logging_steps=100,
        )

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=ds_aug["train"], eval_dataset=ds_aug["validation"],
        tokenizer=tokenizer, data_collator=data_collator, compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(args.out_model_dir); tokenizer.save_pretrained(args.out_model_dir)

    # evaluate adv model on clean/attacked/defended
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from sklearn.metrics import accuracy_score, f1_score

    def eval_part(df_part, title):
        from transformers import AutoModelForSequenceClassification
        mdl = AutoModelForSequenceClassification.from_pretrained(args.out_model_dir)
        acc, f1 = eval_df(df_part, mdl, tokenizer, device)
        print(f"{title}: acc={acc:.4f} f1={f1:.4f}")
        return acc, f1

    clean_acc, clean_f1 = eval_part(test_df, "ADV Test (clean)")
    attacked = test_df.copy(); attacked["text"] = attacked["text"].apply(attack_pipeline)
    atk_acc, atk_f1 = eval_part(attacked, "ADV Test (attacked)")
    defended = attacked.copy(); defended["text"] = defended["text"].apply(normalize_text)
    def_acc, def_f1 = eval_part(defended, "ADV Test (attacked+normalized)")

    import matplotlib.pyplot as plt
    import pandas as pd
    results_dir = Path(args.results_dir)
    pd.DataFrame({"scenario":["adv_clean","adv_attacked","adv_defended"],
                  "accuracy":[clean_acc, atk_acc, def_acc],
                  "f1":[clean_f1, atk_f1, def_f1]}).to_csv(results_dir/"metrics_adv_summary.csv", index=False)

    plt.figure(figsize=(6,4)); plt.bar(["Clean","Attacked","Attacked+Norm"], [clean_acc, atk_acc, def_acc]); plt.ylim(0,1); plt.title("Accuracy — adversarial FT"); plt.tight_layout(); plt.savefig(results_dir/"accuracy_bar_adv.png", dpi=200)
    plt.figure(figsize=(6,4)); plt.bar(["Clean","Attacked","Attacked+Norm"], [clean_f1, atk_f1, def_f1]); plt.ylim(0,1); plt.title("F1 — adversarial FT"); plt.tight_layout(); plt.savefig(results_dir/"f1_bar_adv.png", dpi=200)

    print("Saved:", (results_dir/"metrics_adv_summary.csv").resolve())

if __name__ == "__main__":
    main()
