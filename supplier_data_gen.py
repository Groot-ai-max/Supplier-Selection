import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ── Paths ────────────────────────────────────────────────────────
ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"
os.makedirs(SCORES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)

np.random.seed(42)

N_SUPPLIERS = 500
N_PERIODS   = 36  # 3 years monthly

# ── Supplier archetypes ──────────────────────────────────────────
ARCHETYPES = {
    "reliable"   : {"quality": (0.85,0.05), "otd": (0.90,0.04),
                    "cost": (0.6,0.08),  "risk": (0.15,0.05)},
    "budget"     : {"quality": (0.65,0.08), "otd": (0.70,0.08),
                    "cost": (0.3,0.08),  "risk": (0.35,0.08)},
    "premium"    : {"quality": (0.92,0.04), "otd": (0.93,0.03),
                    "cost": (0.85,0.07), "risk": (0.10,0.04)},
    "risky"      : {"quality": (0.60,0.12), "otd": (0.65,0.12),
                    "cost": (0.4,0.10),  "risk": (0.65,0.10)},
    "declining"  : {"quality": (0.70,0.10), "otd": (0.72,0.10),
                    "cost": (0.5,0.08),  "risk": (0.45,0.10)},
    "new_entrant": {"quality": (0.72,0.10), "otd": (0.68,0.12),
                    "cost": (0.45,0.10), "risk": (0.40,0.10)},
    "sustainable": {"quality": (0.80,0.06), "otd": (0.83,0.06),
                    "cost": (0.70,0.08), "risk": (0.20,0.06)},
}

def clip01(x):
    return np.clip(x, 0.01, 1.0)

# ── Generate static profiles ─────────────────────────────────────
def generate_static():
    rows = []
    arch_names = list(ARCHETYPES.keys())
    probs      = [0.20, 0.18, 0.18, 0.15, 0.11, 0.10, 0.08]

    for i in range(N_SUPPLIERS):
        arch = np.random.choice(arch_names, p=probs)
        p    = ARCHETYPES[arch]

        quality = clip01(np.random.normal(*p["quality"]))
        otd     = clip01(np.random.normal(*p["otd"]))
        cost    = clip01(np.random.normal(*p["cost"]))
        risk    = clip01(np.random.normal(*p["risk"]))

        rows.append({
            "supplier_id"         : i,
            "archetype"           : arch,
            "quality_score"       : round(quality, 4),
            "otd_rate"            : round(otd, 4),
            "unit_cost_norm"      : round(cost, 4),
            "risk_score"          : round(risk, 4),
            "esg_score"           : round(clip01(np.random.normal(0.6,0.2)), 4),
            "innovation_score"    : round(clip01(np.random.normal(0.5,0.2)), 4),
            "financial_stability" : round(clip01(np.random.normal(0.65,0.15)), 4),
            "capacity_utilization": round(clip01(np.random.normal(0.70,0.15)), 4),
            "lead_time_days"      : max(1, int(np.random.normal(14,5))),
            "defect_rate"         : round(clip01(np.random.normal(0.05,0.03)), 4),
            "return_rate"         : round(clip01(np.random.normal(0.03,0.02)), 4),
            "years_in_business"   : max(1, int(np.random.normal(12,6))),
            "certifications"      : np.random.randint(0, 5),
            "geo_region"          : np.random.choice(
                ["Asia","Europe","Americas","Africa"], p=[0.4,0.3,0.2,0.1]),
            "supplier_size"       : np.random.choice(
                ["small","medium","large"], p=[0.3,0.4,0.3]),
            "failure_probability" : round(clip01(risk * 0.6 +
                                   np.random.normal(0,0.05)), 4),
        })

    df = pd.DataFrame(rows)
    df["risk_class"] = pd.cut(
        df["risk_score"],
        bins=[0,0.25,0.50,0.75,1.01],
        labels=["low","medium","high","critical"]
    )
    return df

# ── Generate temporal data ───────────────────────────────────────
def generate_temporal(static_df):
    rows = []
    for _, sup in static_df.iterrows():
        sid  = sup["supplier_id"]
        base_q   = sup["quality_score"]
        base_otd = sup["otd_rate"]
        base_cost= sup["unit_cost_norm"]
        arch     = sup["archetype"]

        # Trend direction
        trend = -0.002 if arch == "declining" else \
                 0.002 if arch == "new_entrant" else 0.0

        for t in range(N_PERIODS):
            # Seasonal effect
            seasonal = 1 + 0.05 * np.sin(2 * np.pi * t / 12)

            # Random disruption
            disruption = np.random.random() < 0.04
            recovery   = False
            dis_factor = 1.0
            if disruption:
                dis_factor = np.random.uniform(0.6, 0.85)
            elif t > 0:
                recovery   = np.random.random() < 0.3

            q    = clip01(base_q   + trend*t +
                           np.random.normal(0, 0.03) * seasonal * dis_factor)
            otd  = clip01(base_otd + trend*t +
                           np.random.normal(0, 0.04) * seasonal * dis_factor)
            cost = clip01(base_cost +
                           np.random.normal(0, 0.02) +
                           0.001 * t)  # slight cost inflation

            rows.append({
                "supplier_id"      : sid,
                "period"           : t,
                "quality_score"    : round(q,    4),
                "otd_rate"         : round(otd,  4),
                "unit_cost"        : round(cost, 4),
                "disruption_event" : int(disruption),
                "recovery_event"   : int(recovery),
                "demand_volume"    : max(0, int(np.random.normal(1000,300))),
                "complaints"       : max(0, int(np.random.poisson(2))),
                "on_time_qty"      : max(0, int(np.random.normal(950,100))),
            })

    return pd.DataFrame(rows)

# ── Generate supplier network ─────────────────────────────────────
def generate_network(static_df):
    edges = []
    ids   = static_df["supplier_id"].tolist()
    for i in ids:
        n_links = np.random.poisson(4)
        targets = np.random.choice(
            [j for j in ids if j != i],
            size=min(n_links, len(ids)-1),
            replace=False
        )
        for j in targets:
            edges.append({
                "source"  : i,
                "target"  : j,
                "weight"  : round(np.random.uniform(0.1, 1.0), 3),
                "rel_type": np.random.choice(
                    ["sub","partner","competitor"], p=[0.5,0.3,0.2])
            })
    return pd.DataFrame(edges).drop_duplicates(
        subset=["source","target"])

# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — Supplier Data Generation  (Day 1)")
    print("=" * 60)
    print(f"  Suppliers    : {N_SUPPLIERS}")
    print(f"  Time periods : {N_PERIODS} months")
    print(f"  Archetypes   : {len(ARCHETYPES)}")

    print("\nGenerating static supplier profiles...")
    static = generate_static()
    print(f"  Shape: {static.shape}")

    print("Generating temporal performance data...")
    temporal = generate_temporal(static)
    print(f"  Shape: {temporal.shape}")

    print("Generating supplier network...")
    network = generate_network(static)
    print(f"  Edges: {len(network)}")

    # Labels for ML
    labels = static[["supplier_id","archetype",
                      "risk_class","failure_probability",
                      "risk_score","quality_score"]].copy()

    # Save all
    static.to_csv(  f"{SCORES}/supplier_static.csv",   index=False)
    temporal.to_csv(f"{SCORES}/supplier_temporal.csv", index=False)
    network.to_csv( f"{SCORES}/supplier_network.csv",  index=False)
    labels.to_csv(  f"{SCORES}/supplier_labels.csv",   index=False)

    print(f"\n  Saved: supplier_static.csv   ({len(static)} rows)")
    print(f"  Saved: supplier_temporal.csv ({len(temporal)} rows)")
    print(f"  Saved: supplier_network.csv  ({len(network)} rows)")
    print(f"  Saved: supplier_labels.csv   ({len(labels)} rows)")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    static["risk_class"].value_counts().sort_index().plot.bar(
        ax=axes[0], color=["#1D9E75","#EF9F27","#E24B4A","#7F77DD"],
        edgecolor="white")
    axes[0].set_title("Risk Class Distribution")
    axes[0].set_xlabel("Risk Class")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].scatter(static["quality_score"], static["otd_rate"],
                     c=static["risk_score"], cmap="RdYlGn_r",
                     alpha=0.5, s=20)
    axes[1].set_xlabel("Quality Score")
    axes[1].set_ylabel("OTD Rate")
    axes[1].set_title("Quality vs OTD (color=risk)")
    axes[1].grid(True, alpha=0.3)

    static["archetype"].value_counts().plot.barh(
        ax=axes[2], color="steelblue", edgecolor="white")
    axes[2].set_title("Archetype Distribution")
    axes[2].grid(True, alpha=0.3, axis="x")

    plt.suptitle("Phase 5 — Supplier Dataset Overview", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/supplier_dataset_overview.png", dpi=150)
    plt.close()
    print(f"\nSaved: figs/supplier_dataset_overview.png")
    print("Day 1 complete!")