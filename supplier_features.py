import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy import stats

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"

def load_data():
    static   = pd.read_csv(f"{SCORES}/supplier_static.csv")
    temporal = pd.read_csv(f"{SCORES}/supplier_temporal.csv")
    labels   = pd.read_csv(f"{SCORES}/supplier_labels.csv")
    return static, temporal, labels

def compute_temporal_features(temporal_df):
    results = []
    for sup_id, grp in temporal_df.groupby("supplier_id"):
        grp = grp.sort_values("period")
        q   = grp["quality_score"].values
        otd = grp["otd_rate"].values
        cost= grp["unit_cost"].values
        t   = np.arange(len(q))

        q_slope,   *_ = stats.linregress(t, q)
        otd_slope, *_ = stats.linregress(t, otd)
        cost_slope,*_ = stats.linregress(t, cost)

        h = max(6, len(q)//2)
        q_momentum   = q[-h:].mean()   - q[:-h].mean()
        otd_momentum = otd[-h:].mean() - otd[:-h].mean()

        disruptions = grp["disruption_event"].values
        recoveries  = grp["recovery_event"].values
        rec_speed   = 0.0
        if disruptions.sum() > 0:
            dis_idx = np.where(disruptions)[0]
            rec_idx = np.where(recoveries)[0]
            speeds  = []
            for di in dis_idx:
                after = rec_idx[rec_idx > di]
                if len(after) > 0:
                    speeds.append(after[0] - di)
            rec_speed = np.mean(speeds) if speeds else 12.0

        results.append({
            "supplier_id"    : sup_id,
            "q_trend"        : round(float(q_slope),   6),
            "otd_trend"      : round(float(otd_slope), 6),
            "cost_trend"     : round(float(cost_slope),6),
            "q_volatility"   : round(q.std(),   4),
            "otd_volatility" : round(otd.std(), 4),
            "q_momentum"     : round(q_momentum,   4),
            "otd_momentum"   : round(otd_momentum, 4),
            "q_consistency"  : round((q   >= 0.7).mean(), 4),
            "otd_consistency": round((otd >= 0.8).mean(), 4),
            "recovery_speed" : round(rec_speed, 2),
            "q_mean"         : round(q.mean(),   4),
            "otd_mean"       : round(otd.mean(), 4),
            "cost_mean"      : round(cost.mean(),4),
            "q_min"          : round(q.min(),    4),
            "otd_min"        : round(otd.min(),  4),
            "n_disruptions"  : int(disruptions.sum()),
            "n_recoveries"   : int(recoveries.sum()),
        })
    return pd.DataFrame(results)

def compute_composite_scores(static, temp_feats):
    merged = static.merge(temp_feats, on="supplier_id")

    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    composite = (
        0.20 * norm(merged["q_mean"])              +
        0.18 * norm(merged["otd_mean"])             +
        0.15 * (1 - norm(merged["cost_mean"]))      +
        0.15 * (1 - norm(merged["risk_score"]))     +
        0.10 * norm(merged["esg_score"])            +
        0.10 * norm(merged["q_trend"] +
                     merged["otd_trend"])            +
        0.07 * norm(merged["q_consistency"] +
                     merged["otd_consistency"])      +
        0.05 * (1 - norm(merged["recovery_speed"]))
    )

    merged["composite_score"] = composite.round(4)
    merged["composite_rank"]  = composite.rank(
        ascending=False).astype(int)

    pct = composite.rank(pct=True)
    merged["tier"] = pd.cut(
        pct, bins=[0,0.25,0.50,0.75,1.0],
        labels=["D","C","B","A"])
    return merged


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — Feature Engineering  (Day 2)")
    print("=" * 60)

    static, temporal, labels = load_data()
    print(f"\nStatic shape  : {static.shape}")
    print(f"Temporal shape: {temporal.shape}")

    print("\nComputing temporal features...")
    temp_feats = compute_temporal_features(temporal)
    print(f"Temporal features shape: {temp_feats.shape}")

    print("\nComputing composite scores...")
    scored = compute_composite_scores(static, temp_feats)
    print(f"\nTop 10 suppliers:")
    print(scored.nsmallest(10,"composite_rank")[
        ["supplier_id","composite_score","composite_rank",
         "tier","archetype"]].to_string(index=False))

    print(f"\nTier distribution:")
    print(scored["tier"].value_counts().sort_index().to_string())

    # Save
    temp_feats.to_csv(f"{SCORES}/temporal_features.csv", index=False)
    scored.to_csv(    f"{SCORES}/supplier_scored.csv",   index=False)
    print(f"\nSaved: temporal_features.csv")
    print(f"Saved: supplier_scored.csv")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].hist(scored["composite_score"], bins=30,
                  color="steelblue", edgecolor="white")
    axes[0].set_title("Composite Score Distribution")
    axes[0].set_xlabel("Score")
    axes[0].grid(True, alpha=0.3)

    tier_counts = scored["tier"].value_counts().sort_index()
    axes[1].bar(tier_counts.index, tier_counts.values,
                 color=["#E24B4A","#EF9F27","#378ADD","#1D9E75"],
                 edgecolor="white")
    axes[1].set_title("Supplier Tier Distribution")
    axes[1].grid(True, alpha=0.3, axis="y")

    axes[2].scatter(temp_feats["q_trend"],
                     temp_feats["otd_trend"],
                     c=temp_feats["n_disruptions"],
                     cmap="RdYlGn_r", alpha=0.6, s=30)
    axes[2].axhline(0, color="gray", linestyle="--", alpha=0.5)
    axes[2].axvline(0, color="gray", linestyle="--", alpha=0.5)
    axes[2].set_xlabel("Quality Trend")
    axes[2].set_ylabel("OTD Trend")
    axes[2].set_title("Temporal Trends")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Phase 5 — Feature Engineering", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/feature_engineering.png", dpi=150)
    plt.close()
    print(f"Saved: figs/feature_engineering.png")
    print("\nDay 2 complete!")