import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.optimize import linprog, minimize
from itertools import combinations

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"
os.makedirs(SCORES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)


def load_data():
    scored  = pd.read_csv(f"{SCORES}/supplier_risk_scored.csv")
    network = pd.read_csv(f"{SCORES}/supplier_network_analysis.csv")
    mcdm    = pd.read_csv(f"{SCORES}/supplier_mcdm.csv")

    # Merge all scores
    df = scored.merge(
        network[["supplier_id","pagerank","betweenness",
                  "community","is_bottleneck"]],
        on="supplier_id", how="left"
    )
    df = df.merge(
        mcdm[["supplier_id","topsis_score","vikor_score"]],
        on="supplier_id", how="left"
    )
    return df


def compute_portfolio_score(df):
    """
    Unified score combining ML + MCDM + Network + Risk
    """
    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    # Components
    ml_sc      = norm(df["composite_score"])
    topsis_sc  = norm(df["topsis_score"].fillna(0.5))
    risk_sc    = 1 - norm(df["risk_probability"].fillna(0.5))
    network_sc = 1 - norm(df["pagerank"].fillna(0))  # low PageRank = less dependent
    fail_sc    = 1 - norm(df["failure_probability"].fillna(0.5))

    # Weighted portfolio score
    portfolio_score = (
        0.30 * ml_sc     +
        0.25 * topsis_sc +
        0.20 * risk_sc   +
        0.15 * fail_sc   +
        0.10 * network_sc
    )

    df["portfolio_score"] = portfolio_score.round(4)
    df["portfolio_rank"]  = portfolio_score.rank(
        ascending=False).astype(int)
    return df


def dual_sourcing_optimization(df, n_suppliers=2,
                                budget=1.0, risk_threshold=0.4,
                                n_candidates=30):
    """
    Find optimal dual sourcing combination.
    Maximize: portfolio score
    Subject to: avg risk <= threshold, within budget
    """
    candidates = df.nlargest(n_candidates, "portfolio_score").copy()
    candidates = candidates.reset_index(drop=True)

    best_score  = -np.inf
    best_combo  = None
    best_alloc  = None
    results     = []

    for combo in combinations(range(len(candidates)), n_suppliers):
        sups = candidates.iloc[list(combo)]

        # Constraints
        avg_risk = sups["risk_probability"].fillna(0.5).mean()
        if avg_risk > risk_threshold:
            continue

        # Optimize allocation weights
        scores = sups["portfolio_score"].values
        costs  = sups["unit_cost_norm"].fillna(0.5).values

        # Simple weighted allocation inversely proportional to cost
        weights = (1 - costs) / (1 - costs).sum()
        weights = np.clip(weights, 0.2, 0.8)  # min 20% each
        weights = weights / weights.sum()

        # Portfolio objective
        portfolio_obj = (scores * weights).sum()
        portfolio_risk = (sups["risk_probability"].fillna(
            0.5).values * weights).sum()

        results.append({
            "combo"         : combo,
            "suppliers"     : sups["supplier_id"].tolist(),
            "weights"       : weights.round(3).tolist(),
            "portfolio_score": round(portfolio_obj, 4),
            "portfolio_risk" : round(portfolio_risk, 4),
            "avg_cost"      : round((costs * weights).sum(), 4)
        })

        if portfolio_obj > best_score:
            best_score = portfolio_obj
            best_combo = sups["supplier_id"].tolist()
            best_alloc = weights

    results_df = pd.DataFrame(results).sort_values(
        "portfolio_score", ascending=False)
    return results_df, best_combo, best_alloc


def triple_sourcing_optimization(df, n_candidates=20,
                                  risk_threshold=0.4):
    """Triple sourcing — 3 supplier optimal mix"""
    candidates = df.nlargest(n_candidates, "portfolio_score").copy()
    candidates = candidates.reset_index(drop=True)

    best_score = -np.inf
    best_result = None
    results = []

    for combo in combinations(range(len(candidates)), 3):
        sups = candidates.iloc[list(combo)]
        avg_risk = sups["risk_probability"].fillna(0.5).mean()
        if avg_risk > risk_threshold:
            continue

        scores  = sups["portfolio_score"].values
        costs   = sups["unit_cost_norm"].fillna(0.5).values
        weights = (1 - costs) / (1 - costs).sum()
        weights = np.clip(weights, 0.15, 0.60)
        weights = weights / weights.sum()

        obj = (scores * weights).sum()
        results.append({
            "suppliers"      : sups["supplier_id"].tolist(),
            "weights"        : weights.round(3).tolist(),
            "portfolio_score": round(obj, 4),
            "portfolio_risk" : round((sups["risk_probability"].fillna(
                0.5).values * weights).sum(), 4)
        })

        if obj > best_score:
            best_score  = obj
            best_result = results[-1]

    return pd.DataFrame(results).sort_values(
        "portfolio_score", ascending=False), best_result


def pareto_frontier(df, n_points=50):
    """
    Generate Pareto frontier: cost vs risk tradeoff
    for different supplier portfolio configurations
    """
    candidates = df.nlargest(50, "portfolio_score").copy()
    frontier   = []

    for _ in range(n_points):
        n_sup = np.random.randint(1, 5)
        idx   = np.random.choice(len(candidates), n_sup, replace=False)
        sups  = candidates.iloc[idx]
        w     = np.random.dirichlet(np.ones(n_sup))

        frontier.append({
            "avg_cost"      : float((sups["unit_cost_norm"].fillna(
                0.5).values * w).sum()),
            "avg_risk"      : float((sups["risk_probability"].fillna(
                0.5).values * w).sum()),
            "portfolio_score": float((sups["portfolio_score"].values
                                       * w).sum()),
            "n_suppliers"   : n_sup
        })

    return pd.DataFrame(frontier)


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — Portfolio Optimization  (Day 7)")
    print("=" * 60)

    df = load_data()
    print(f"\nSuppliers loaded: {len(df)}")

    # Compute unified portfolio score
    print("\nComputing portfolio scores...")
    df = compute_portfolio_score(df)

    print(f"\nTop 10 by portfolio score:")
    print(df.nsmallest(10, "portfolio_rank")[
        ["supplier_id","portfolio_score","portfolio_rank",
         "composite_score","risk_probability","archetype"]
    ].to_string(index=False))

    # Dual sourcing
    print("\n[1] Dual Sourcing Optimization...")
    dual_results, best_dual, dual_weights = dual_sourcing_optimization(
        df, n_suppliers=2, risk_threshold=0.4, n_candidates=30)

    print(f"  Combinations evaluated: {len(dual_results)}")
    print(f"  Best dual suppliers   : {best_dual}")
    print(f"  Allocation weights    : {dual_weights.round(3)}")
    print(f"  Portfolio score       : "
          f"{dual_results.iloc[0]['portfolio_score']:.4f}")
    print(f"  Portfolio risk        : "
          f"{dual_results.iloc[0]['portfolio_risk']:.4f}")

    # Triple sourcing
    print("\n[2] Triple Sourcing Optimization...")
    triple_results, best_triple = triple_sourcing_optimization(
        df, n_candidates=20, risk_threshold=0.4)

    if best_triple:
        print(f"  Best triple suppliers : {best_triple['suppliers']}")
        print(f"  Allocation weights    : {best_triple['weights']}")
        print(f"  Portfolio score       : "
              f"{best_triple['portfolio_score']:.4f}")
        print(f"  Portfolio risk        : "
              f"{best_triple['portfolio_risk']:.4f}")

    # Pareto frontier
    print("\n[3] Pareto Frontier Analysis...")
    pareto = pareto_frontier(df, n_points=200)
    print(f"  Points generated: {len(pareto)}")
    print(f"  Cost range      : "
          f"{pareto['avg_cost'].min():.3f} — "
          f"{pareto['avg_cost'].max():.3f}")
    print(f"  Risk range      : "
          f"{pareto['avg_risk'].min():.3f} — "
          f"{pareto['avg_risk'].max():.3f}")

    # Save
    df.to_csv(f"{SCORES}/supplier_portfolio_scored.csv", index=False)
    dual_results.head(20).to_csv(
        f"{SCORES}/dual_sourcing_results.csv", index=False)
    pareto.to_csv(f"{SCORES}/pareto_frontier.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Portfolio score distribution
    axes[0].hist(df["portfolio_score"], bins=30,
                  color="steelblue", edgecolor="white")
    axes[0].set_title("Portfolio Score Distribution")
    axes[0].set_xlabel("Score")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Pareto frontier
    sc = axes[1].scatter(
        pareto["avg_cost"],
        pareto["avg_risk"],
        c     = pareto["portfolio_score"],
        cmap  = "RdYlGn",
        alpha = 0.6, s=40
    )
    plt.colorbar(sc, ax=axes[1], label="Portfolio Score")

    # Mark best dual
    if best_dual:
        best_sups = df[df["supplier_id"].isin(best_dual)]
        bc = (best_sups["unit_cost_norm"].fillna(0.5) *
               np.array(dual_weights)).sum()
        br = (best_sups["risk_probability"].fillna(0.5) *
               np.array(dual_weights)).sum()
        axes[1].scatter(bc, br, color="red", s=200,
                         marker="*", zorder=5,
                         label="Best dual")
        axes[1].legend(fontsize=8)

    axes[1].set_xlabel("Avg Cost")
    axes[1].set_ylabel("Avg Risk")
    axes[1].set_title("Pareto Frontier\n(Cost vs Risk)")
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Dual sourcing top 10
    top10_dual = dual_results.head(10)
    labels     = [f"S{r['suppliers'][0]}&S{r['suppliers'][1]}"
                   for _, r in top10_dual.iterrows()]
    axes[2].barh(labels[::-1],
                  top10_dual["portfolio_score"].values[::-1],
                  color="teal", edgecolor="white")
    axes[2].set_title("Top 10 Dual Sourcing Combos")
    axes[2].set_xlabel("Portfolio Score")
    axes[2].grid(True, alpha=0.3, axis="x")

    plt.suptitle("Phase 5 — Portfolio Optimization", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/portfolio_optimization.png", dpi=150)
    plt.close()
    print(f"\nSaved: figs/portfolio_optimization.png")
    print("Saved: supplier_portfolio_scored.csv")
    print("Saved: dual_sourcing_results.csv")
    print("Saved: pareto_frontier.csv")
    print("Day 7 complete!")