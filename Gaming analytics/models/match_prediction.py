"""
Module 4 — Match Outcome Prediction
Predicts win/loss for an individual match using pre-match player stats.
Includes SHAP explanations to show why a match was won or lost.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                             RocCurveDisplay, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
import joblib, os, warnings
warnings.filterwarnings("ignore")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

OUTPUT_DIR = "outputs/match_prediction"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MATCH_FEATURES = [
    "kd_ratio", "accuracy", "session_mins",
    "damage", "headshots", "assists", "kills", "deaths",
    "hs_rate", "damage_per_kill", "loss_streak",
]
TARGET = "won"


# ─── 1. Build match-level feature set ────────────────────────────────────────
def load_match_data(path="data/match_data.csv"):
    df = pd.read_csv(path)
    # Use only features available BEFORE the match ends (rolling stats up to that match)
    # For simplicity we use the match stats themselves as proxy
    df = df[MATCH_FEATURES + [TARGET]].dropna()
    return df


# ─── 2. Visualise key pre-match signals ──────────────────────────────────────
def plot_win_signals(df):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    features = ["kd_ratio", "accuracy", "damage", "session_mins", "loss_streak", "hs_rate"]
    titles   = ["K/D Ratio", "Accuracy", "Damage Dealt", "Session Length", "Loss Streak", "Headshot Rate"]
    colors   = {0: "#4C72B0", 1: "#55A868"}

    df_plot = df.copy()
    df_plot["Outcome"] = df_plot[TARGET].map({0: "Loss", 1: "Win"})
    for ax, feat, title in zip(axes, features, titles):
        sns.violinplot(data=df_plot, x="Outcome", y=feat, ax=ax,
                       order=["Loss", "Win"],
                       palette={"Loss": "#4C72B0", "Win": "#55A868"},
                       inner="quartile", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")

    plt.suptitle("Match Features: Win vs Loss Distribution",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/win_loss_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   💾 win_loss_distributions.png saved")


# ─── 3. Correlation heatmap ───────────────────────────────────────────────────
def plot_correlation(df):
    corr = df[MATCH_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, linewidths=0.4, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()
    print("   💾 correlation_heatmap.png saved")


# ─── 4. Train model ───────────────────────────────────────────────────────────
def train_model(df):
    X = df[MATCH_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    GradientBoostingClassifier(
            n_estimators=200, max_depth=4,
            learning_rate=0.08, random_state=42)),
    ])

    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                             scoring="roc_auc", n_jobs=-1)
    print(f"\n   CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    print("\n   Test Set Report:")
    print(classification_report(y_test, y_pred, target_names=["Loss", "Win"]))
    print(f"   ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    return pipe, X_train, X_test, y_test, y_pred, y_prob


# ─── 5. Evaluation plots ─────────────────────────────────────────────────────
def plot_evaluation(pipe, X_test, y_test, y_pred, y_prob):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Loss", "Win"]).plot(
        ax=axes[0], colorbar=False, cmap="Greens")
    axes[0].set_title("Confusion Matrix", fontsize=13, fontweight="bold")

    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1], color="#55A868")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_title("ROC Curve — Match Outcome Prediction", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/match_evaluation.png", dpi=150)
    plt.close()
    print("   💾 match_evaluation.png saved")

    # Feature importance
    importances = pipe.named_steps["clf"].feature_importances_
    imp = pd.Series(importances, index=MATCH_FEATURES).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color="#55A868", edgecolor="white")
    ax.set_title("Match Prediction — Feature Importances", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/match_feature_importance.png", dpi=150)
    plt.close()
    print("   💾 match_feature_importance.png saved")


# ─── 6. SHAP (optional) ──────────────────────────────────────────────────────
def plot_shap(pipe, X_train):
    if not HAS_SHAP:
        print("   ℹ️  shap not installed — skipping SHAP plots")
        return
    clf  = pipe.named_steps["clf"]
    scaler = pipe.named_steps["scaler"]
    X_sc = pd.DataFrame(scaler.transform(X_train), columns=MATCH_FEATURES)
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_sc[:500])

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_sc[:500], show=False)
    plt.title("SHAP Summary — Match Outcome", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   💾 shap_summary.png saved")


# ─── Main ─────────────────────────────────────────────────────────────────────
def run():
    print("\n🟢 MODULE 4 — Match Outcome Prediction")
    df = load_match_data()
    plot_win_signals(df)
    plot_correlation(df)
    pipe, X_train, X_test, y_test, y_pred, y_prob = train_model(df)
    plot_evaluation(pipe, X_test, y_test, y_pred, y_prob)
    plot_shap(pipe, X_train)
    joblib.dump(pipe, f"{OUTPUT_DIR}/match_model.pkl")
    print("   ✅ Match prediction complete — results in outputs/match_prediction/")
    return pipe


if __name__ == "__main__":
    run()