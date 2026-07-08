import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve,
                              mean_absolute_error)
import xgboost as xgb
import lightgbm as lgb

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"
os.makedirs(SCORES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)


def load_data():
    df     = pd.read_csv(f"{SCORES}/supplier_ml_ranked.csv")
    static = pd.read_csv(f"{SCORES}/supplier_static.csv")

    print(f"  ML ranked columns  : {list(df.columns[:8])}...")
    print(f"  Static columns     : {list(static.columns)}")

    # Merge static to get risk_score and failure_probability
    keep = ["supplier_id", "risk_score", "failure_probability"]
    keep = [c for c in keep if c in static.columns]
    df   = df.merge(static[keep], on="supplier_id",
                    how="left", suffixes=("", "_static"))

    # Use _static version if original missing
    for col in ["risk_score", "failure_probability"]:
        static_col = f"{col}_static"
        if static_col in df.columns:
            df[col] = df[col].combine_first(df[static_col])
            df.drop(columns=[static_col], inplace=True)

    # Generate risk_class from risk_score (always available)
    if "risk_score" in df.columns:
        df["risk_class"] = pd.cut(
            df["risk_score"],
            bins   = [0, 0.25, 0.50, 0.75, 1.01],
            labels = ["low", "medium", "high", "critical"]
        ).astype(str)
    else:
        # Fallback — generate from failure_probability
        df["risk_class"] = pd.cut(
            df["failure_probability"],
            bins   = [0, 0.25, 0.50, 0.75, 1.01],
            labels = ["low", "medium", "high", "critical"]
        ).astype(str)

    print(f"  Risk class dist    :\n"
          f"{df['risk_class'].value_counts().to_string()}")
    return df


def get_features(df):
    feat_cols = [
        "quality_score", "otd_rate", "unit_cost_norm", "risk_score",
        "esg_score", "financial_stability", "defect_rate", "return_rate",
        "failure_probability", "q_trend", "otd_trend", "q_volatility",
        "otd_volatility", "q_consistency", "otd_consistency",
        "recovery_speed", "n_disruptions", "n_recoveries",
        "q_momentum", "otd_momentum"
    ]
    available = [c for c in feat_cols if c in df.columns]
    print(f"  Features used      : {len(available)}")
    return df[available].fillna(0), available


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — Supplier Risk Scoring  (Day 5)")
    print("=" * 60)

    df = load_data()
    X_df, feat_cols = get_features(df)
    scaler = StandardScaler()
    X      = scaler.fit_transform(X_df)

    # Binary: high+critical=1, low+medium=0
    df["risk_binary"] = df["risk_class"].isin(
        ["high", "critical"]).astype(int)
    y_binary = df["risk_binary"].values

    # Multi-class
    le      = LabelEncoder()
    y_multi = le.fit_transform(df["risk_class"])

    print(f"\nRisk class distribution:")
    print(df["risk_class"].value_counts().to_string())
    print(f"\nHigh+Critical risk : {y_binary.sum()} "
          f"({y_binary.mean():.1%})")

    # ── Binary classifiers ────────────────────────────────────────
    print("\n[1] Binary Risk Classification")
    print(f"{'Model':20s} | {'AUC':>6} | {'Acc':>6}")
    print("-" * 40)

    classifiers = {
        "Logistic Reg"  : LogisticRegression(
            max_iter=1000, random_state=42),
        "Random Forest" : RandomForestClassifier(
            n_estimators=200, random_state=42),
        "XGBoost"       : xgb.XGBClassifier(
            n_estimators=200, random_state=42,
            eval_metric="logloss", verbosity=0),
        "LightGBM"      : lgb.LGBMClassifier(
            n_estimators=200, random_state=42, verbose=-1),
    }

    skf         = StratifiedKFold(n_splits=5, shuffle=True,
                                   random_state=42)
    clf_results = {}

    for name, clf in classifiers.items():
        auc = cross_val_score(clf, X, y_binary, cv=skf,
                               scoring="roc_auc").mean()
        acc = cross_val_score(clf, X, y_binary, cv=skf,
                               scoring="accuracy").mean()
        clf.fit(X, y_binary)
        clf_results[name] = {
            "clf": clf,
            "auc": round(auc, 4),
            "acc": round(acc, 4)
        }
        print(f"{name:20s} | {auc:>6.4f} | {acc:>6.4f}")

    best_name = max(clf_results,
                    key=lambda k: clf_results[k]["auc"])
    best_clf  = clf_results[best_name]["clf"]
    print(f"\nBest: {best_name} "
          f"(AUC={clf_results[best_name]['auc']:.4f})")

    # Risk probabilities
    if hasattr(best_clf, "predict_proba"):
        risk_proba = best_clf.predict_proba(X)[:, 1]
    else:
        risk_proba = best_clf.decision_function(X)

    df["risk_probability"] = risk_proba.round(4)
    df["risk_predicted"]   = best_clf.predict(X)
    df["risk_tier"]        = pd.cut(
        df["risk_probability"],
        bins   = [0, 0.25, 0.5, 0.75, 1.01],
        labels = ["Safe", "Moderate", "High", "Critical"]
    )

    print(f"\nPredicted risk tier:")
    print(df["risk_tier"].value_counts().sort_index().to_string())

    # ── Multi-class ───────────────────────────────────────────────
    print("\n[2] Multi-class Risk Classification")
    mc_clf = lgb.LGBMClassifier(
        n_estimators=200, random_state=42, verbose=-1)
    mc_acc = cross_val_score(mc_clf, X, y_multi,
                              cv=5, scoring="accuracy").mean()
    mc_clf.fit(X, y_multi)
    print(f"  LightGBM accuracy: {mc_acc:.4f}")

    # ── Failure prediction ────────────────────────────────────────
    print("\n[3] Failure Probability Regression")
    if "failure_probability" in df.columns:
        from sklearn.ensemble import GradientBoostingRegressor
        y_fail     = df["failure_probability"].fillna(0).values
        fail_model = lgb.LGBMRegressor(
            n_estimators=200, random_state=42, verbose=-1)
        fail_r2    = cross_val_score(
            fail_model, X, y_fail,
            cv=5, scoring="r2").mean()
        fail_model.fit(X, y_fail)
        fail_pred  = fail_model.predict(X)
        fail_mae   = mean_absolute_error(y_fail, fail_pred)
        df["failure_pred"] = fail_pred.round(4)
        print(f"  R²  : {fail_r2:.4f}")
        print(f"  MAE : {fail_mae:.4f}")
    else:
        print("  failure_probability not available — skipping")

    # ── Save ──────────────────────────────────────────────────────
    df.to_csv(f"{SCORES}/supplier_risk_scored.csv", index=False)

    risk_summary = pd.DataFrame([{
        "model"   : n,
        "auc"     : r["auc"],
        "accuracy": r["acc"]
    } for n, r in clf_results.items()])
    risk_summary.to_csv(f"{SCORES}/risk_model_results.csv",
                         index=False)

    # ── Plots ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ROC curves
    for name, res in clf_results.items():
        clf = res["clf"]
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X)[:, 1]
        else:
            proba = clf.decision_function(X)
        fpr, tpr, _ = roc_curve(y_binary, proba)
        axes[0].plot(fpr, tpr, linewidth=1.5,
                     label=f"{name} ({res['auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curves")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    # Risk probability distribution
    for cls in ["low", "medium", "high", "critical"]:
        sub = df[df["risk_class"] == cls]["risk_probability"]
        if len(sub) > 0:
            axes[1].hist(sub.values, bins=20,
                          alpha=0.6, label=cls)
    axes[1].set_xlabel("Predicted Risk Probability")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Risk Probability by Class")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Confusion matrix
    cm = confusion_matrix(y_binary, df["risk_predicted"])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Low Risk", "High Risk"])
    axes[2].set_yticklabels(["Low Risk", "High Risk"])
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, cm[i, j],
                          ha="center", va="center",
                          fontsize=14, fontweight="bold")
    axes[2].set_title("Confusion Matrix")
    plt.colorbar(im, ax=axes[2])

    plt.suptitle("Phase 5 — Supplier Risk Scoring", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/risk_analysis.png", dpi=150)
    plt.close()

    print(f"\nSaved: figs/risk_analysis.png")
    print(f"Saved: supplier_risk_scored.csv")
    print(f"Saved: risk_model_results.csv")
    print("Day 5 complete!")