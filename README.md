# NLP Robustness — Sentiment (DistilBERT)

This project evaluates **adversarial robustness** of a DistilBERT sentiment classifier using a Kaggle dataset.  
It trains a baseline model, applies **word-level attacks** (typos, whitespace noise, simple synonym swaps), tests a **normalization defense**, and optionally performs **adversarial fine-tuning** (1 extra epoch on attacked samples). Results include accuracy/F1 on **clean**, **attacked**, and **defended** text.

## Dataset
Use a Kaggle file placed next to the notebook:
- **IMDb Top 1000** (`imdb_top_1000.csv`): uses `Overview` and `IMDB_Rating` → label = 1 if rating ≥ 7, else 0  
- (or) **IMDB 50K Reviews**: uses `review` + `sentiment` → label = 1 if positive, else 0

## What’s inside
- Training & evaluation cells (Jupyter)
- Attacks: typos, whitespace noise, synonym swap
- Defense: normalization (lowercasing, unicode/spacing cleanup, repetition collapse)
- Optional: adversarial fine-tuning (augmented training)
- Outputs in `results/`: `metrics_summary.csv`, `metrics_adv_summary.csv`, `accuracy_bar.png`, `f1_bar.png`, etc.

## Quick run (notebook)
1) Install deps (`requirements.txt`).
2) Set `DATA_PATH` to your Kaggle file (e.g., `imdb_top_1000.csv`).
3) Run cells top-to-bottom:
   - load → split → tokenize → **train baseline**
   - **attacks & defense** → save plots/CSVs to `results/`
   - (optional) **adversarial training** → updated plots/CSVs

## Notes
- This is a compact robustness demo; the attacks are lightweight but illustrative.
- You can swap models (e.g., `bert-base-uncased`) or increase epochs for stronger baselines.
