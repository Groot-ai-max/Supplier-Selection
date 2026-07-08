import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"
os.makedirs(SCORES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)


def load_all():
    portfolio = pd.read_csv(f"{SCORES}/supplier_portfolio_scored.csv")
    mcdm      = pd.read_csv(f"{SCORES}/supplier_mcdm.csv")
    ml        = pd.read_csv(f"{SCORES}/ml_model_results.csv")
    risk      = pd.read_csv(f"{SCORES}/risk_model_results.csv")
    feat_imp  = pd.read_csv(f"{SCORES}/feature_importance.csv")
    network   = pd.read_csv(f"{SCORES}/supplier_network_analysis.csv")
    return portfolio, mcdm, ml, risk, feat_imp, network


def rank_correlation(r1, r2):
    from scipy.stats import spearmanr
    merged = r1.merge(r2, on="supplier_id")
    corr, p = spearmanr(merged.iloc[:, 1], merged.iloc[:, 2])
    return round(corr, 4), round(p, 6)


def compute_shap(df):
    """Compute SHAP values for XGBoost model"""
    feat_cols = [
        "quality_score","otd_rate","unit_cost_norm","risk_score",
        "esg_score","financial_stability","defect_rate",
        "failure_probability","q_trend","otd_trend",
        "q_volatility","q_consistency","otd_consistency",
        "recovery_speed","n_disruptions","q_momentum"
    ]
    available = [c for c in feat_cols if c in df.columns]
    X_df      = df[available].fillna(0)
    y         = df["composite_score"].values

    scaler = StandardScaler()
    X      = scaler.fit_transform(X_df)
    X_df_sc= pd.DataFrame(X, columns=available)

    model  = xgb.XGBRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=6, random_state=42, verbosity=0)
    model.fit(X_df_sc, y)

    explainer  = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df_sc)

    return shap_values, X_df_sc, available, model


if __name__ == "__main__":
    print("=" * 65)
    print("Phase 5 — Final Benchmark + SHAP  (Day 8)")
    print("=" * 65)

    portfolio, mcdm, ml_res, risk_res, feat_imp, network = load_all()

    # ── 1. Rank correlation analysis ─────────────────────────────
    print("\n[1] Rank Correlation Analysis")
    print("-" * 45)

    comp_ranks   = portfolio[["supplier_id","composite_rank"]]
    topsis_ranks = mcdm[["supplier_id","topsis_rank"]]
    vikor_ranks  = mcdm[["supplier_id","vikor_rank"]]
    ml_ranks     = portfolio[["supplier_id","ml_rank"]] \
        if "ml_rank" in portfolio.columns \
        else portfolio[["supplier_id","portfolio_rank"]].rename(
            columns={"portfolio_rank":"ml_rank"})
    port_ranks   = portfolio[["supplier_id","portfolio_rank"]]

    pairs = [
        ("Composite vs TOPSIS",   comp_ranks,   topsis_ranks),
        ("Composite vs VIKOR",    comp_ranks,   vikor_ranks),
        ("Composite vs ML",       comp_ranks,   ml_ranks),
        ("TOPSIS vs VIKOR",       topsis_ranks, vikor_ranks),
        ("ML vs Portfolio",       ml_ranks,     port_ranks),
    ]

    corr_rows = []
    for name, r1, r2 in pairs:
        c, p = rank_correlation(r1, r2)
        print(f"  {name:30s}: r={c:.4f}  p={p:.4f}")
        corr_rows.append({"comparison": name,
                           "correlation": c, "p_value": p})
    corr_df = pd.DataFrame(corr_rows)

    # ── 2. Method agreement — top 20 ─────────────────────────────
    print("\n[2] Top-20 Agreement Analysis")
    print("-" * 45)

    top20_comp   = set(comp_ranks.nsmallest(20,"composite_rank")["supplier_id"])
    top20_topsis = set(topsis_ranks.nsmallest(20,"topsis_rank")["supplier_id"])
    top20_vikor  = set(vikor_ranks.nsmallest(20,"vikor_rank")["supplier_id"])
    top20_port   = set(port_ranks.nsmallest(20,"portfolio_rank")["supplier_id"])

    print(f"  Composite ∩ TOPSIS  : {len(top20_comp & top20_topsis)}/20")
    print(f"  Composite ∩ VIKOR   : {len(top20_comp & top20_vikor)}/20")
    print(f"  Composite ∩ Portfolio: {len(top20_comp & top20_port)}/20")
    print(f"  All 4 agree         : "
          f"{len(top20_comp & top20_topsis & top20_vikor & top20_port)}/20")

    consensus = top20_comp & top20_topsis & top20_vikor & top20_port
    print(f"\n  Consensus top suppliers: {sorted(consensus)}")

    # ── 3. ML model summary ───────────────────────────────────────
    print("\n[3] ML Model Performance")
    print("-" * 45)
    print(ml_res.to_string(index=False))

    print("\n[4] Risk Model Performance")
    print("-" * 45)
    print(risk_res.to_string(index=False))

    # ── 4. SHAP analysis ─────────────────────────────────────────
    print("\n[5] SHAP Explainability Analysis")
    print("-" * 45)
    shap_vals, X_sc, feat_names, xgb_model = compute_shap(portfolio)

    mean_shap = np.abs(shap_vals).mean(axis=0)
    shap_imp  = pd.DataFrame({
        "feature"    : feat_names,
        "shap_value" : mean_shap
    }).sort_values("shap_value", ascending=False)

    print("  Top 10 features by SHAP:")
    print(shap_imp.head(10).to_string(index=False))

    # ── 5. Network summary ────────────────────────────────────────
    print("\n[6] Network Analysis Summary")
    print("-" * 45)
    print(f"  Total suppliers    : {len(network)}")
    print(f"  Bottleneck nodes   : "
          f"{network['is_bottleneck'].sum()}")
    print(f"  Critical nodes     : "
          f"{network['is_critical_node'].sum()}")
    if "community" in network.columns:
        print(f"  Communities        : "
              f"{network['community'].nunique()}")

    # ── 6. Portfolio summary ──────────────────────────────────────
    print("\n[7] Portfolio Optimization Summary")
    print("-" * 45)
    dual = pd.read_csv(f"{SCORES}/dual_sourcing_results.csv")
    best = dual.iloc[0]
    print(f"  Best dual sourcing :")
    print(f"    Suppliers      : {best['suppliers']}")
    print(f"    Weights        : {best['weights']}")
    print(f"    Portfolio score: {best['portfolio_score']:.4f}")
    print(f"    Portfolio risk : {best['portfolio_risk']:.4f}")

    # ── Save final tables ─────────────────────────────────────────
    corr_df.to_csv(f"{SCORES}/rank_correlations.csv",    index=False)
    shap_imp.to_csv(f"{SCORES}/shap_importance.csv",     index=False)

    final_ranking = portfolio[[
        "supplier_id","archetype","tier",
        "composite_score","composite_rank",
        "portfolio_score","portfolio_rank",
        "risk_probability","risk_tier"
    ]].sort_values("portfolio_rank")
    final_ranking.to_csv(f"{SCORES}/phase5_final_results.csv",
                          index=False)

    # ── Publication plots ─────────────────────────────────────────
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                             hspace=0.4, wspace=0.35)

    # Plot 1: Rank correlation heatmap
    ax1    = fig.add_subplot(gs[0, 0])
    methods= ["Composite","TOPSIS","VIKOR","ML","Portfolio"]
    n_m    = len(methods)
    corr_m = np.eye(n_m)
    lookup = {
        ("Composite","TOPSIS")   : corr_df.iloc[0]["correlation"],
        ("Composite","VIKOR")    : corr_df.iloc[1]["correlation"],
        ("Composite","ML")       : corr_df.iloc[2]["correlation"],
        ("TOPSIS","VIKOR")       : corr_df.iloc[3]["correlation"],
        ("ML","Portfolio")       : corr_df.iloc[4]["correlation"],
    }
    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            key  = (m1, m2)
            key2 = (m2, m1)
            if key in lookup:
                corr_m[i,j] = corr_m[j,i] = lookup[key]
    im = ax1.imshow(corr_m, cmap="RdYlGn",
                     vmin=-1, vmax=1)
    ax1.set_xticks(range(n_m))
    ax1.set_yticks(range(n_m))
    ax1.set_xticklabels(methods, rotation=30, fontsize=8)
    ax1.set_yticklabels(methods, fontsize=8)
    for i in range(n_m):
        for j in range(n_m):
            ax1.text(j, i, f"{corr_m[i,j]:.2f}",
                      ha="center", va="center",
                      fontsize=8, fontweight="bold")
    plt.colorbar(im, ax=ax1)
    ax1.set_title("Rank Correlation Matrix", fontsize=10)

    # Plot 2: SHAP summary
    ax2 = fig.add_subplot(gs[0, 1])
    top10_shap = shap_imp.head(10)
    ax2.barh(top10_shap["feature"][::-1],
              top10_shap["shap_value"][::-1],
              color="steelblue", edgecolor="white")
    ax2.set_title("SHAP Feature Importance\n(XGBoost)", fontsize=10)
    ax2.set_xlabel("Mean |SHAP value|")
    ax2.grid(True, alpha=0.3, axis="x")

    # Plot 3: Risk tier distribution
    ax3 = fig.add_subplot(gs[0, 2])
    if "risk_tier" in portfolio.columns:
        rt = portfolio["risk_tier"].value_counts().sort_index()
        colors3 = {"Safe":"#1D9E75","Moderate":"#EF9F27",
                    "High":"#E24B4A","Critical":"#7F77DD"}
        ax3.bar(rt.index, rt.values,
                 color=[colors3.get(x,"gray") for x in rt.index],
                 edgecolor="white")
        ax3.set_title("Risk Tier Distribution", fontsize=10)
        ax3.set_ylabel("Count")
        ax3.grid(True, alpha=0.3, axis="y")

    # Plot 4: Composite vs Portfolio score
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(portfolio["composite_score"],
                 portfolio["portfolio_score"],
                 c=portfolio["risk_probability"].fillna(0.5),
                 cmap="RdYlGn_r", alpha=0.5, s=20)
    ax4.set_xlabel("Composite Score")
    ax4.set_ylabel("Portfolio Score")
    ax4.set_title("Composite vs Portfolio Score\n(color=risk)",
                   fontsize=10)
    ax4.grid(True, alpha=0.3)

    # Plot 5: Tier vs archetype
    ax5 = fig.add_subplot(gs[1, 1])
    if "tier" in portfolio.columns:
        cross = pd.crosstab(portfolio["archetype"],
                             portfolio["tier"])
        cross.plot(kind="bar", ax=ax5, edgecolor="white",
                    colormap="RdYlGn")
        ax5.set_title("Archetype vs Tier", fontsize=10)
        ax5.set_xlabel("Archetype")
        ax5.tick_params(axis="x", rotation=30)
        ax5.legend(title="Tier", fontsize=7)
        ax5.grid(True, alpha=0.3, axis="y")

    # Plot 6: Top 15 suppliers final
    ax6 = fig.add_subplot(gs[1, 2])
    top15 = portfolio.nsmallest(15, "portfolio_rank")
    colors6 = ["#1D9E75" if t=="A" else "#EF9F27"
                if t=="B" else "#E24B4A"
                for t in top15["tier"].fillna("C")]
    ax6.barh(range(len(top15)),
              top15["portfolio_score"].values[::-1],
              color=colors6[::-1], edgecolor="white")
    ax6.set_yticks(range(len(top15)))
    ax6.set_yticklabels(
        [f"S{sid}" for sid in top15["supplier_id"].values[::-1]],
        fontsize=8)
    ax6.set_title("Top 15 Suppliers\n(Portfolio Score)", fontsize=10)
    ax6.set_xlabel("Portfolio Score")
    ax6.grid(True, alpha=0.3, axis="x")

    plt.suptitle(
        "Phase 5 — Complete Supplier Selection Framework",
        fontsize=14, fontweight="bold")
    plt.savefig(f"{FIGS}/phase5_final_comparison.png",
                 dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: figs/phase5_final_comparison.png")

    # SHAP beeswarm plot
    try:
        fig2, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(shap_vals, X_sc,
                           feature_names=feat_names,
                           show=False, max_display=15)
        plt.title("SHAP Summary — Supplier Score Drivers",
                   fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{FIGS}/shap_summary.png",
                     dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: figs/shap_summary.png")
    except Exception as e:
        print(f"SHAP plot skipped: {e}")

    print("\n" + "=" * 65)
    print("PHASE 5 COMPLETE!")
    print("=" * 65)
    print(f"  Methods compared   : 5 (Composite, TOPSIS, VIKOR, ML, Portfolio)")
    print(f"  Suppliers ranked   : {len(portfolio)}")
    print(f"  Features used      : {len(feat_names)}")
    print(f"  Best ML R²         : {ml_res['cv_r2'].max():.4f}")
    print(f"  Best Risk AUC      : {risk_res['auc'].max():.4f}")
    print(f"  Top supplier       : "
          f"{portfolio.nsmallest(1,'portfolio_rank')['supplier_id'].values[0]}")
    print(f"  Best dual sourcing : suppliers "
          f"{dual.iloc[0]['suppliers']}")
    print(f"\nSaved: phase5_final_results.csv")
    print("=" * 65)
    print("\n🎉 ALL 5 PHASES COMPLETE — PROJECT FINISHED!")