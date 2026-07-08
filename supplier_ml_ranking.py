import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"

def load_scored():
    return pd.read_csv(f"{SCORES}/supplier_scored.csv")

def get_features(df):
    feat_cols = [
        "quality_score","otd_rate","unit_cost_norm","risk_score",
        "esg_score","innovation_score","financial_stability",
        "capacity_utilization","lead_time_days","defect_rate",
        "return_rate","years_in_business","certifications",
        "failure_probability",
        "q_trend","otd_trend","cost_trend",
        "q_volatility","otd_volatility",
        "q_momentum","otd_momentum",
        "q_consistency","otd_consistency",
        "recovery_speed","q_mean","otd_mean","cost_mean",
        "q_min","otd_min","n_disruptions","n_recoveries"
    ]
    available = [c for c in feat_cols if c in df.columns]
    return df[available], available

def train_evaluate(name, model, X, y, cv=5):
    kf      = KFold(n_splits=cv, shuffle=True, random_state=42)
    cv_r2   = cross_val_score(model, X, y, cv=kf,
                               scoring="r2")
    cv_rmse = np.sqrt(-cross_val_score(model, X, y, cv=kf,
                       scoring="neg_mean_squared_error"))
    model.fit(X, y)
    y_pred  = model.predict(X)
    return {
        "model"     : model,
        "cv_r2_mean": round(cv_r2.mean(), 4),
        "cv_r2_std" : round(cv_r2.std(),  4),
        "cv_rmse"   : round(cv_rmse.mean(),4),
        "train_r2"  : round(r2_score(y, y_pred), 4),
        "train_rmse": round(np.sqrt(mean_squared_error(y, y_pred)), 4)
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — ML Ranking Models  (Day 4)")
    print("=" * 60)

    df      = load_scored()
    X_df, feat_cols = get_features(df)
    y       = df["composite_score"].values

    scaler  = StandardScaler()
    X       = scaler.fit_transform(X_df)

    models = {
        "Ridge"          : Ridge(alpha=1.0),
        "Random Forest"  : RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boost" : GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=5, random_state=42),
        "XGBoost"        : xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=6, random_state=42, verbosity=0),
        "LightGBM"       : lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.05,
            num_leaves=31, random_state=42, verbose=-1),
    }

    results = {}
    print(f"\n{'Model':20s} | {'CV R²':>8} | {'CV RMSE':>8} | {'Train R²':>8}")
    print("-" * 55)

    for name, model in models.items():
        res = train_evaluate(name, model, X, y)
        results[name] = res
        print(f"{name:20s} | {res['cv_r2_mean']:>8.4f} | "
              f"{res['cv_rmse']:>8.4f} | {res['train_r2']:>8.4f}")

    # Best model
    best_name = max(results, key=lambda k: results[k]["cv_r2_mean"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} "
          f"(CV R²={results[best_name]['cv_r2_mean']:.4f})")

    # Feature importance
    print("\nComputing feature importance...")
    if hasattr(best_model, "feature_importances_"):
        imp = best_model.feature_importances_
    else:
        perm = permutation_importance(
            best_model, X, y, n_repeats=10, random_state=42)
        imp = perm.importances_mean

    feat_imp = pd.DataFrame({
        "feature"   : feat_cols,
        "importance": imp
    }).sort_values("importance", ascending=False)

    print("\nTop 15 features:")
    print(feat_imp.head(15).to_string(index=False))

    # Ensemble prediction
    print("\nComputing ensemble ranking...")
    preds = np.column_stack([
        results[n]["model"].predict(X) for n in models
    ])
    ensemble_score = preds.mean(axis=1)
    df["ml_score"]      = ensemble_score.round(4)
    df["ml_rank"]       = pd.Series(ensemble_score).rank(
        ascending=False).astype(int)

    print("\nTop 10 by ML ensemble:")
    print(df.nsmallest(10, "ml_rank")[
        ["supplier_id","ml_score","ml_rank",
         "composite_rank","archetype","tier"]
    ].to_string(index=False))

    # Save
    summary = pd.DataFrame([{
        "model"     : n,
        "cv_r2"     : r["cv_r2_mean"],
        "cv_rmse"   : r["cv_rmse"],
        "train_r2"  : r["train_r2"]
    } for n, r in results.items()])
    summary.to_csv(f"{SCORES}/ml_model_results.csv",   index=False)
    feat_imp.to_csv(f"{SCORES}/feature_importance.csv", index=False)
    df.to_csv(f"{SCORES}/supplier_ml_ranked.csv",       index=False)

    # Plot 1: Model comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(summary["model"], summary["cv_r2"],
                 color="steelblue", edgecolor="white")
    axes[0].set_title("CV R² — All Models")
    axes[0].set_ylabel("R²")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(summary["model"], summary["cv_rmse"],
                 color="coral", edgecolor="white")
    axes[1].set_title("CV RMSE — All Models")
    axes[1].set_ylabel("RMSE")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, alpha=0.3, axis="y")

    top15 = feat_imp.head(15)
    axes[2].barh(top15["feature"][::-1],
                  top15["importance"][::-1],
                  color="teal", edgecolor="white")
    axes[2].set_title(f"Feature Importance\n({best_name})")
    axes[2].grid(True, alpha=0.3, axis="x")

    plt.suptitle("Phase 5 — ML Ranking Models", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/ml_ranking.png", dpi=150)
    plt.close()
    print(f"\nSaved: figs/ml_ranking.png")

    # Plot 2: Predicted vs actual
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y, ensemble_score, alpha=0.4,
               color="steelblue", s=20)
    ax.plot([y.min(), y.max()],
            [y.min(), y.max()], "r--", linewidth=2)
    ax.set_xlabel("Actual Composite Score")
    ax.set_ylabel("Ensemble Predicted Score")
    ax.set_title("Ensemble: Predicted vs Actual")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/ensemble_predicted.png", dpi=150)
    plt.close()
    print(f"Saved: figs/ensemble_predicted.png")

    print("\nSaved: ml_model_results.csv")
    print("Saved: feature_importance.csv")
    print("Saved: supplier_ml_ranked.csv")
    print("Day 4 complete!")