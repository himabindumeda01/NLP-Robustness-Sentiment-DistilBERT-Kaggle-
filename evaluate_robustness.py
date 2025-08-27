#!/usr/bin/env python
import argparse, os, re, unicodedata, random, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
import nltk
from nltk.corpus import wordnet as wn
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ensure NLTK data
for pkg in ["punkt","wordnet","omw-1.4"]:
    try: nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        try: nltk.download(pkg, quiet=True)
        except: pass
try: nltk.data.find("tokenizers/punkt")
except LookupError:
    try: nltk.download("punkt", quiet=True)
    except: pass

HAS_PUNKT = True
try: nltk.data.find("tokenizers/punkt")
except LookupError: HAS_PUNKT = False
HAS_WORDNET = True
try: _ = wn.fileids()
except LookupError: HAS_WORDNET = False

def safe_word_tokenize(text):
    if HAS_PUNKT:
        try: return nltk.word_tokenize(text)
        except LookupError: pass
    return re.findall(r"[A-Za-z]+|[^A-Za-z\s]", text)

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
    return re.sub(r"\s+", " ", "".join(ch + (" " if random.random()<p and ch.isalpha() else "") for ch in text))

def synonym_swap(text, p=0.08):
    if not HAS_WORDNET: return text
    toks = safe_word_tokenize(text)
    out = []
    for tok in toks:
        if tok.isalpha() and len(tok)>3 and random.random()<p:
            try:
                syns = wn.synsets(tok)
                if syns and syns[0].lemmas():
                    lem = syns[0].lemmas()[0].name().replace("_"," ")
                    if lem.lower()!=tok.lower(): out.append(lem); continue
            except: pass
        out.append(tok)
    return " ".join(out)

def attack_pipeline(text):
    x = noisy_typo(text, p=0.06)
    x = random_whitespace_noise(x, p=0.03)
    x = synonym_swap(x, p=0.08)
    return x

def normalize_text(text):
    x = unicodedata.normalize("NFKD", text).encode("ascii","ignore").decode("ascii","ignore")
    x = x.lower()
    x = re.sub(r"\s+", " ", x)
    x = re.sub(r"([!?.]){2,}", r"\1", x)
    x = re.sub(r"(.)\1{2,}", r"\1\1", x)
    return x.strip()

def predict_texts(model, tokenizer, texts, batch_size=32, device="cpu"):
    import numpy as np, torch
    model.to(device).eval()
    all_preds, all_probs = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        all_probs.append(probs); all_preds.append(preds)
    return np.concatenate(all_preds), np.vstack(all_probs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Path to baseline model dir (from train_baseline.py)")
    ap.add_argument("--splits_dir", required=True, help="Path to data/splits with test.csv")
    ap.add_argument("--results_dir", default="nlp-robustness-sentiment/robustness_results")
    args = ap.parse_args()

    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(Path(args.splits_dir)/"test.csv")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # clean
    preds, _ = predict_texts(model, tokenizer, test_df["text"].tolist(), device=device)
    base_acc = accuracy_score(test_df["label"], preds); base_f1 = f1_score(test_df["label"], preds)

    # attacked
    attacked = test_df.copy(); attacked["text"] = attacked["text"].apply(attack_pipeline)
    preds, _ = predict_texts(model, tokenizer, attacked["text"].tolist(), device=device)
    atk_acc = accuracy_score(attacked["label"], preds); atk_f1 = f1_score(attacked["label"], preds)

    # defended
    defended = attacked.copy(); defended["text"] = defended["text"].apply(normalize_text)
    preds, _ = predict_texts(model, tokenizer, defended["text"].tolist(), device=device)
    def_acc = accuracy_score(defended["label"], preds); def_f1 = f1_score(defended["label"], preds)

    # save metrics
    dfm = pd.DataFrame({
        "scenario": ["clean","attacked","defended"],
        "accuracy": [base_acc, atk_acc, def_acc],
        "f1": [base_f1, atk_f1, def_f1],
    })
    dfm.to_csv(results_dir/"metrics_summary.csv", index=False)

    # plots
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6,4)); plt.bar(["Clean","Attacked","Attacked+Norm"], [base_acc, atk_acc, def_acc]); plt.ylim(0,1); plt.title("Accuracy under attacks"); plt.tight_layout(); plt.savefig(results_dir/"accuracy_bar.png", dpi=200)
    plt.figure(figsize=(6,4)); plt.bar(["Clean","Attacked","Attacked+Norm"], [base_f1, atk_f1, def_f1]); plt.ylim(0,1); plt.title("F1 under attacks"); plt.tight_layout(); plt.savefig(results_dir/"f1_bar.png", dpi=200)

    print("Saved:", (results_dir/"metrics_summary.csv").resolve())
    print("Saved:", (results_dir/"accuracy_bar.png").resolve())
    print("Saved:", (results_dir/"f1_bar.png").resolve())

if __name__ == "__main__":
    main()
