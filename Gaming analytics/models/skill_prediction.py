"""
Module 2 — Skill Level Prediction
Classifies each player as Beginner / Intermediate / Skilled / Elite
using Random Forest and XGBoost with full evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score,
                             RocCurveDisplay)
from sklearn.multiclass import OneVsRestClassifier
import joblib, os, warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

OUTPUT_DIR = "outputs/skill_prediction"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES = ["avg_kd", "avg_accuracy", "avg_session", "win_rate",
            "avg_damage", "avg_hs_rate", "avg_kills",
            "avg_deaths", "avg_assists", "avg_loss_streak"]
TARGET   = "skill_label"
CLASSES  = ["Beginner", "Intermediate", "Skilled", "Elite"]


# ─── 1. Load data ─────────────────────────────────────────────────────────────
def load_data(path="data/player_stats.csv"):
    df = pd.read_csv(path)
    X  = df[FEATURES].fillna(0)
    y  = df[TARGET]
    le = LabelEncoder()
    le.fit(CLASSES)
    y_enc = le.transform(y)
    joblib.dump(le, f"{OUTPUT_DIR}/label_encoder.pkl")
    return X, y, y_enc, le


# ─── 2. Build models ──────────────────────────────────────────────────────────
def build_models():
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, verbosity=0)
    return models


# ─── 3. Cross-validation comparison ──────────────────────────────────────────
def compare_models(models, X, y_enc):
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print("\n   Cross-validation (5-fold):")
    for name, model in models.items():
        scores = cross_val_score(model, X, y_enc, cv=cv, scoring="f1_macro", n_jobs=-1)
        results[name] = scores
        print(f"   {name:<22}  F1 macro: {scores.mean():.4f} ± {scores.std():.4f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([results[n] for n in results], labels=list(results.keys()), patch_artist=True,
               boxprops=dict(facecolor="#4C72B0", alpha=0.6))
    ax.set_title("Model Comparison — 5-Fold F1 Macro", fontsize=13, fontweight="bold")
    ax.set_ylabel("F1 Macro Score")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/model_comparison.png", dpi=150)
    plt.close()
    print("   💾 model_comparison.png saved")
    return results


# ─── 4. Train best model & evaluate ──────────────────────────────────────────
def train_and_evaluate(models, X, y_enc, le):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=42)

    best_name = "XGBoost" if HAS_XGB else "Random Forest"
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)

    # ── Classification report ─────────────────────────────────────────────────
    report = classification_report(y_test, y_pred,
                                   target_names=le.classes_, output_dict=True)
    report_df = pd.DataFrame(report).T
    print(f"\n   {best_name} — Test Set Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    print("   💾 confusion_matrix.png saved")

    # ── Feature importance ────────────────────────────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        imp.plot(kind="barh", ax=ax, color="#4C72B0", edgecolor="white")
        ax.set_title("Feature Importances — Skill Prediction", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150)
        plt.close()
        print("   💾 feature_importance.png saved")

    # ── ROC (One-vs-Rest) ─────────────────────────────────────────────────────
    ovr = OneVsRestClassifier(models["Random Forest"])
    ovr.fit(X_train, y_train)
    y_prob_ovr = ovr.predict_proba(X_test)
    from sklearn.preprocessing import label_binarize
    y_test_bin = label_binarize(y_test, classes=range(len(le.classes_)))

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (cls, color) in enumerate(zip(le.classes_, colors)):
        RocCurveDisplay.from_predictions(y_test_bin[:, i], y_prob_ovr[:, i],
                                         name=cls, color=color, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_title("ROC Curves — Skill Prediction (OvR)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=150)
    plt.close()
    print("   💾 roc_curves.png saved")

    joblib.dump(best_model, f"{OUTPUT_DIR}/skill_model.pkl")
    return best_model, le


# ─── Main ─────────────────────────────────────────────────────────────────────
def run():
    print("\n🟠 MODULE 2 — Skill Level Prediction")
    X, y, y_enc, le = load_data()
    models = build_models()
    compare_models(models, X, y_enc)
    model, le = train_and_evaluate(models, X, y_enc, le)
    print("   ✅ Skill prediction complete — results in outputs/skill_prediction/")
    return model, le


if __name__ == "__main__":
    run()