"""
=======================================================
  FILE: run_training.py
  PURPOSE: Entry point — run this file to train everything
=======================================================

📚 BEGINNER LESSON — Why a separate run file?
----------------------------------------------
In professional ML projects, we separate concerns:
  • data_preprocessing.py  → handles data cleaning
  • train_model.py         → handles model training + evaluation
  • run_training.py        → the "main" script that ties it all together
  • app.py                 → the web app (Streamlit)

This way, each file has ONE job. Easy to debug, maintain, and explain
in interviews!

HOW TO RUN:
  python run_training.py
"""

import os
import sys

# ── Make sure the script finds its sibling files ──────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from data_preprocessing import load_and_clean
from train_model        import train_all_models

# ────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — change paths here if needed
# ────────────────────────────────────────────────────────────────────────────
DATA_PATH  = 'train.csv'      # path to your CSV file
OUTPUT_DIR = 'outputs'        # folder where model + charts will be saved


def main():
    print("=" * 60)
    print("  AUTISM PREDICTION — ML TRAINING PIPELINE")
    print("=" * 60)

    # ── 1. Load & preprocess ──────────────────────────────────────────────
    print("\n📂 STEP 1: Loading and preprocessing data...")
    X, y = load_and_clean(DATA_PATH)
    print(f"   Features: {X.shape[1]} | Samples: {X.shape[0]}")

    # ── 2. Train all models and get results ───────────────────────────────
    print("\n🤖 STEP 2: Training models...")
    results, best = train_all_models(X, y, output_dir=OUTPUT_DIR)

    # ── 3. Print final summary table ──────────────────────────────────────
    print("\n📊 STEP 3: Final Results Summary")
    print("-" * 60)
    print(f"  {'Model':<20} {'Accuracy':>10} {'ROC-AUC':>10} {'F1':>8}")
    print("-" * 60)
    for r in results:
        marker = " ⭐" if r['name'] == best['name'] else ""
        print(f"  {r['name']:<20} {r['accuracy']:>10.4f} {r['roc_auc']:>10.4f} {r['f1']:>8.4f}{marker}")
    print("-" * 60)

    print(f"\n✅ Pipeline complete!")
    print(f"   Best model  : {best['name']}")
    print(f"   Saved to    : {OUTPUT_DIR}/best_model.pkl")
    print(f"   Charts saved: {OUTPUT_DIR}/")
    print(f"\n🚀 Next step: run  →  streamlit run app.py")


if __name__ == '__main__':
    main()
