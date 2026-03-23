"""
=======================================================
  FILE: train_model.py
  PURPOSE: Train ML models, evaluate, save the best one
=======================================================

📚 BEGINNER LESSON — The ML Training Process
---------------------------------------------
Training = showing the model lots of examples so it learns patterns.

Our pipeline:
  1. Split data → Train set (80%) + Test set (20%)
  2. Handle class imbalance → oversample minority class
  3. Train 3 models: Decision Tree, Random Forest
  4. Evaluate each with multiple metrics
  5. Save the best model to disk as a .pkl file
"""

import numpy as np
import pandas as pd
import pickle
import os
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (for saving files)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (accuracy_score, confusion_matrix,
                                      classification_report, roc_auc_score,
                                      roc_curve)
from sklearn.utils            import resample

# ── Try importing XGBoost (optional) ──────────────────────────────────────
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed — skipping it. Install with: pip install xgboost")


# ────────────────────────────────────────────────────────────────────────────
def handle_imbalance(X_train, y_train):
    """
    📚 LESSON — Class Imbalance
    ----------------------------
    Our dataset has 639 'no ASD' vs 161 'ASD' cases.
    If we train on this as-is, the model learns to just say "no ASD" 
    all the time and gets ~80% accuracy — but misses all real ASD cases!

    Fix → Oversampling: duplicate minority class rows until balanced.
    (This is a simplified version of SMOTE — same idea, no extra library)
    """
    df = pd.concat([X_train, y_train], axis=1)
    majority = df[df['Class/ASD'] == 0]
    minority = df[df['Class/ASD'] == 1]

    minority_upsampled = resample(
        minority,
        replace=True,                    # sample WITH replacement
        n_samples=len(majority),         # match majority class size
        random_state=42
    )
    df_balanced = pd.concat([majority, minority_upsampled])
    X_bal = df_balanced.drop(columns=['Class/ASD'])
    y_bal = df_balanced['Class/ASD']

    print(f"[INFO] After balancing: {dict(y_bal.value_counts())}")
    return X_bal, y_bal


# ────────────────────────────────────────────────────────────────────────────
def evaluate_model(name, model, X_test, y_test):
    """
    📚 LESSON — Evaluation Metrics
    --------------------------------
    Accuracy alone is misleading for imbalanced data.
    We also use:

    • Precision  → Of all predicted ASD, how many actually have ASD?
    • Recall     → Of all actual ASD cases, how many did we catch?
    • F1 Score   → Balance between precision and recall
    • ROC-AUC    → How well does the model separate the two classes?
                   1.0 = perfect, 0.5 = random guessing
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]   # probability of ASD=1

    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n{'='*50}")
    print(f"  Model: {name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Precision : {report['1']['precision']:.4f}")
    print(f"  Recall    : {report['1']['recall']:.4f}")
    print(f"  F1 Score  : {report['1']['f1-score']:.4f}")

    return {
        'name': name, 'model': model,
        'accuracy': acc, 'roc_auc': auc,
        'precision': report['1']['precision'],
        'recall': report['1']['recall'],
        'f1': report['1']['f1-score'],
        'y_pred': y_pred, 'y_prob': y_prob
    }


# ────────────────────────────────────────────────────────────────────────────
def train_all_models(X, y, output_dir='.'):
    """
    Main training function — runs the full pipeline.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1: Train / Test Split ─────────────────────────────────────────
    # 📚 LESSON: We NEVER train and test on the same data.
    # It's like giving students the answer key before the exam.
    # test_size=0.2 → 20% of data held out for testing
    # random_state=42 → makes the split reproducible (same split every run)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)}, Test size: {len(X_test)}")

    # ── Step 2: Handle class imbalance (only on training data!) ───────────
    # ⚠️ IMPORTANT: We balance ONLY the train set.
    # The test set must stay real/untouched to simulate real-world data.
    X_train_bal, y_train_bal = handle_imbalance(X_train, y_train)

    # ── Step 3: Define models ──────────────────────────────────────────────
    # 📚 LESSON — Our 3 models:
    #
    # DecisionTreeClassifier:
    #   Makes decisions like a flowchart (if A1=1 AND age>10 → ASD)
    #   Simple but can overfit (memorize training data)
    #
    # RandomForestClassifier:
    #   Builds MANY decision trees and votes on the answer
    #   More robust, handles noise well — usually best performer
    #
    # XGBClassifier (if available):
    #   Builds trees sequentially, each fixing the previous one's mistakes
    #   State-of-the-art for tabular data

    models = {
        'Decision Tree':  DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest':  RandomForestClassifier(n_estimators=100, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(
            n_estimators=100, random_state=42,
            eval_metric='logloss', use_label_encoder=False
        )

    # ── Step 4: Train & Evaluate each model ───────────────────────────────
    results = []
    for name, model in models.items():
        print(f"\n[INFO] Training {name}...")
        model.fit(X_train_bal, y_train_bal)
        result = evaluate_model(name, model, X_test, y_test)
        results.append(result)

    # ── Step 5: Cross-Validation on best model ────────────────────────────
    # 📚 LESSON — Cross Validation
    # Instead of one train/test split, we split 5 different ways
    # and average the scores. Gives a more reliable performance estimate.
    print("\n[INFO] Running 5-Fold Cross Validation on Random Forest...")
    rf = models['Random Forest']
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
    print(f"  CV ROC-AUC scores: {cv_scores.round(4)}")
    print(f"  Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Step 6: Generate charts ────────────────────────────────────────────
    _plot_model_comparison(results, output_dir)
    _plot_confusion_matrix(results, X_test, y_test, output_dir)
    _plot_roc_curves(results, X_test, y_test, output_dir)
    _plot_feature_importance(models['Random Forest'], X.columns, output_dir)

    # ── Step 7: Save the best model ────────────────────────────────────────
    # 📚 LESSON — pickle saves a Python object to a file
    # Later, we can load it with pickle.load() and use it directly
    # without re-training. This is how models go to production!
    best = max(results, key=lambda r: r['roc_auc'])
    model_path = os.path.join(output_dir, 'best_model.pkl')
    feature_path = os.path.join(output_dir, 'feature_names.pkl')

    with open(model_path, 'wb') as f:
        pickle.dump(best['model'], f)
    with open(feature_path, 'wb') as f:
        pickle.dump(X.columns.tolist(), f)

    print(f"\n[INFO] ✅ Best model: {best['name']} (ROC-AUC={best['roc_auc']:.4f})")
    print(f"[INFO] Saved to: {model_path}")

    return results, best


# ────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ────────────────────────────────────────────────────────────────────────────

def _plot_model_comparison(results, output_dir):
    """Bar chart comparing all models across 4 metrics."""
    metrics = ['accuracy', 'roc_auc', 'precision', 'recall', 'f1']
    names   = [r['name'] for r in results]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, r in enumerate(results):
        vals = [r[m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=r['name'])

    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_ylabel('Score')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=150)
    plt.close()
    print("[INFO] Saved: model_comparison.png")


def _plot_confusion_matrix(results, X_test, y_test, output_dir):
    """Confusion matrix for each model."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        cm = confusion_matrix(y_test, r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No ASD', 'ASD'],
                    yticklabels=['No ASD', 'ASD'])
        ax.set_title(f"{r['name']}\nAccuracy: {r['accuracy']:.3f}", fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    # 📚 LESSON — Reading a Confusion Matrix:
    #   Top-left  (TN): Correctly said "No ASD"
    #   Top-right (FP): Wrongly said "ASD" — false alarm
    #   Bottom-left(FN): Missed a real ASD case — DANGEROUS!
    #   Bottom-right(TP): Correctly identified ASD

    plt.suptitle('Confusion Matrices\n(Bottom-left = missed ASD cases — we want this LOW)',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=150)
    plt.close()
    print("[INFO] Saved: confusion_matrices.png")


def _plot_roc_curves(results, X_test, y_test, output_dir):
    """ROC curves for all models on one chart."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        ax.plot(fpr, tpr, lw=2, label=f"{r['name']} (AUC={r['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Guess (AUC=0.5)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves\n(Higher & more left = better)', fontweight='bold')
    ax.legend(loc='lower right')

    # 📚 LESSON — ROC Curve:
    # X-axis = false alarm rate (how often we wrongly say ASD)
    # Y-axis = true detection rate (how often we correctly catch ASD)
    # We want: low false alarms + high detection → curve hugs top-left corner
    # AUC = Area Under Curve. Perfect=1.0, Random=0.5

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=150)
    plt.close()
    print("[INFO] Saved: roc_curves.png")


def _plot_feature_importance(rf_model, feature_names, output_dir):
    """Horizontal bar chart of top 15 most important features."""
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    top15 = importances.sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(9, 6))
    top15.plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title('Top 15 Feature Importances (Random Forest)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance Score')

    # 📚 LESSON — Feature Importance:
    # Tells us WHICH inputs the model relies on most.
    # High importance = that feature is very useful for predicting ASD.
    # A1–A10 scores are behavioral questions — if they dominate, it means
    # behavior matters more than demographics for ASD prediction.

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=150)
    plt.close()
    print("[INFO] Saved: feature_importance.png")
