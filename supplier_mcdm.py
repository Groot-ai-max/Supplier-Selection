import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"

# ── AHP Weight Calculation ───────────────────────────────────────
def ahp_weights(criteria_names):
    """
    AHP pairwise comparison matrix.
    Based on expert judgments from literature.
    Scale: 1=equal, 3=moderate, 5=strong, 7=very strong, 9=extreme
    """
    n = len(criteria_names)
    # Pairwise matrix — expert judgments
    matrix = np.array([
        [1,   3,   3,   5,   5,   7,   7,   9  ],  # quality
        [1/3, 1,   1,   3,   3,   5,   5,   7  ],  # otd
        [1/3, 1,   1,   3,   3,   5,   5,   7  ],  # cost
        [1/5, 1/3, 1/3, 1,   1,   3,   3,   5  ],  # risk
        [1/5, 1/3, 1/3, 1,   1,   3,   3,   5  ],  # esg
        [1/7, 1/5, 1/5, 1/3, 1/3, 1,   1,   3  ],  # trend
        [1/7, 1/5, 1/5, 1/3, 1/3, 1,   1,   3  ],  # consistency
        [1/9, 1/7, 1/7, 1/5, 1/5, 1/3, 1/3, 1  ],  # recovery
    ], dtype=float)

    # Normalize columns
    col_sum = matrix.sum(axis=0)
    norm    = matrix / col_sum

    # Weights = row means
    weights = norm.mean(axis=1)

    # Consistency ratio
    lam_max = (matrix @ weights / weights).mean()
    ci      = (lam_max - n) / (n - 1)
    ri_vals = {1:0, 2:0, 3:0.58, 4:0.9, 5:1.12,
                6:1.24, 7:1.32, 8:1.41, 9:1.45}
    ri  = ri_vals.get(n, 1.41)
    cr  = ci / ri if ri > 0 else 0

    return weights, cr

# ── Fuzzy AHP ────────────────────────────────────────────────────
def fuzzy_ahp_weights(criteria_names):
    """
    Fuzzy AHP using triangular fuzzy numbers (l, m, u).
    Handles uncertainty in expert judgments.
    """
    n = len(criteria_names)
    # Fuzzy pairwise: (lower, mid, upper)
    fuzzy_matrix = [
        [(1,1,1),   (2,3,4),   (2,3,4),   (4,5,6),   (4,5,6),   (6,7,8),   (6,7,8),   (8,9,9)],
        [(1/4,1/3,1/2),(1,1,1),(1,1,1),   (2,3,4),   (2,3,4),   (4,5,6),   (4,5,6),   (6,7,8)],
        [(1/4,1/3,1/2),(1,1,1),(1,1,1),   (2,3,4),   (2,3,4),   (4,5,6),   (4,5,6),   (6,7,8)],
        [(1/6,1/5,1/4),(1/4,1/3,1/2),(1/4,1/3,1/2),(1,1,1),(1,1,1),(2,3,4),(2,3,4),(4,5,6)],
        [(1/6,1/5,1/4),(1/4,1/3,1/2),(1/4,1/3,1/2),(1,1,1),(1,1,1),(2,3,4),(2,3,4),(4,5,6)],
        [(1/8,1/7,1/6),(1/6,1/5,1/4),(1/6,1/5,1/4),(1/4,1/3,1/2),(1/4,1/3,1/2),(1,1,1),(1,1,1),(2,3,4)],
        [(1/8,1/7,1/6),(1/6,1/5,1/4),(1/6,1/5,1/4),(1/4,1/3,1/2),(1/4,1/3,1/2),(1,1,1),(1,1,1),(2,3,4)],
        [(1/9,1/9,1/8),(1/8,1/7,1/6),(1/8,1/7,1/6),(1/6,1/5,1/4),(1/6,1/5,1/4),(1/4,1/3,1/2),(1/4,1/3,1/2),(1,1,1)],
    ]

    # Geometric mean of fuzzy rows
    fuzzy_weights = []
    for row in fuzzy_matrix:
        l = np.prod([x[0] for x in row]) ** (1/n)
        m = np.prod([x[1] for x in row]) ** (1/n)
        u = np.prod([x[2] for x in row]) ** (1/n)
        fuzzy_weights.append((l, m, u))

    # Defuzzify using centroid
    weights = np.array([(l+m+u)/3 for l,m,u in fuzzy_weights])
    weights = weights / weights.sum()
    return weights

# ── TOPSIS ───────────────────────────────────────────────────────
def topsis(df, criteria, weights, benefit_flags):
    """
    TOPSIS — Technique for Order Preference by Similarity
    to Ideal Solution.
    benefit_flags: True = higher is better, False = lower is better
    """
    X = df[criteria].values.astype(float)

    # Normalize
    norm_denom = np.sqrt((X**2).sum(axis=0))
    R          = X / (norm_denom + 1e-8)

    # Weighted normalized
    V = R * weights

    # Ideal and anti-ideal
    ideal      = np.where(benefit_flags, V.max(0), V.min(0))
    anti_ideal = np.where(benefit_flags, V.min(0), V.max(0))

    # Distances
    d_pos = np.sqrt(((V - ideal)**2).sum(axis=1))
    d_neg = np.sqrt(((V - anti_ideal)**2).sum(axis=1))

    # Closeness
    score = d_neg / (d_pos + d_neg + 1e-8)
    return score

# ── VIKOR ────────────────────────────────────────────────────────
def vikor(df, criteria, weights, benefit_flags, v=0.5):
    """
    VIKOR — Multi-criteria optimization and compromise ranking.
    v = weight of strategy of maximum group utility (default 0.5)
    """
    X     = df[criteria].values.astype(float)
    f_best = np.where(benefit_flags, X.max(0), X.min(0))
    f_worst= np.where(benefit_flags, X.min(0), X.max(0))

    diff   = np.abs(f_best - f_worst) + 1e-8

    # Normalized distances
    S = np.sum(weights * np.abs(X - f_best) / diff, axis=1)
    R = np.max(weights * np.abs(X - f_best) / diff, axis=1)

    S_best, S_worst = S.min(), S.max()
    R_best, R_worst = R.min(), R.max()

    Q = (v*(S - S_best)/(S_worst - S_best + 1e-8) +
         (1-v)*(R - R_best)/(R_worst - R_best + 1e-8))

    return Q  # lower Q = better


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — MCDM Methods  (Day 3)")
    print("=" * 60)

    scored = pd.read_csv(f"{SCORES}/supplier_scored.csv")

    # Criteria and flags
    criteria = ["q_mean","otd_mean","cost_mean","risk_score",
                "esg_score","q_trend","q_consistency","recovery_speed"]
    benefit  = np.array([True, True, False, False,
                          True, True, True,  False])
    c_names  = ["Quality","OTD","Cost","Risk",
                 "ESG","Trend","Consistency","Recovery"]

    # ── AHP weights ──────────────────────────────────────────────
    print("\n[1] AHP Weights")
    ahp_w, cr = ahp_weights(c_names)
    print(f"  Consistency Ratio: {cr:.4f} "
          f"({'OK' if cr < 0.1 else 'INCONSISTENT'})")
    for name, w in zip(c_names, ahp_w):
        print(f"  {name:15s}: {w:.4f}")

    # ── Fuzzy AHP weights ────────────────────────────────────────
    print("\n[2] Fuzzy AHP Weights")
    fahp_w = fuzzy_ahp_weights(c_names)
    for name, w in zip(c_names, fahp_w):
        print(f"  {name:15s}: {w:.4f}")

    # ── TOPSIS ranking ───────────────────────────────────────────
    print("\n[3] TOPSIS Ranking")
    scored["topsis_score"] = topsis(scored, criteria, ahp_w, benefit)
    scored["topsis_rank"]  = scored["topsis_score"].rank(
        ascending=False).astype(int)
    top10_t = scored.nsmallest(10, "topsis_rank")[
        ["supplier_id","topsis_score","topsis_rank","archetype","tier"]]
    print(top10_t.to_string(index=False))

    # ── Fuzzy TOPSIS ranking ─────────────────────────────────────
    print("\n[4] Fuzzy TOPSIS Ranking")
    scored["ftopsis_score"] = topsis(scored, criteria, fahp_w, benefit)
    scored["ftopsis_rank"]  = scored["ftopsis_score"].rank(
        ascending=False).astype(int)
    top10_ft = scored.nsmallest(10, "ftopsis_rank")[
        ["supplier_id","ftopsis_score","ftopsis_rank","archetype","tier"]]
    print(top10_ft.to_string(index=False))

    # ── VIKOR ranking ────────────────────────────────────────────
    print("\n[5] VIKOR Ranking")
    scored["vikor_score"] = vikor(scored, criteria, ahp_w, benefit)
    scored["vikor_rank"]  = scored["vikor_score"].rank(
        ascending=True).astype(int)
    top10_v = scored.nsmallest(10, "vikor_rank")[
        ["supplier_id","vikor_score","vikor_rank","archetype","tier"]]
    print(top10_v.to_string(index=False))

    # ── Rank correlation ─────────────────────────────────────────
    from scipy.stats import spearmanr
    r1, p1 = spearmanr(scored["topsis_rank"], scored["vikor_rank"])
    r2, p2 = spearmanr(scored["topsis_rank"], scored["ftopsis_rank"])
    print(f"\nRank correlation:")
    print(f"  TOPSIS vs VIKOR       : r={r1:.4f} p={p1:.4f}")
    print(f"  TOPSIS vs Fuzzy TOPSIS: r={r2:.4f} p={p2:.4f}")

    # Save
    scored.to_csv(f"{SCORES}/supplier_mcdm.csv", index=False)
    print(f"\nSaved: supplier_mcdm.csv")

    # ── Weight comparison plot ───────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    x = np.arange(len(c_names))
    w = 0.35
    axes[0].bar(x - w/2, ahp_w,  w, label="AHP",
                 color="steelblue", edgecolor="white")
    axes[0].bar(x + w/2, fahp_w, w, label="Fuzzy AHP",
                 color="teal", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(c_names, rotation=30, ha="right")
    axes[0].set_title("AHP vs Fuzzy AHP Weights")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].scatter(scored["topsis_rank"], scored["vikor_rank"],
                     alpha=0.4, color="coral", s=20)
    axes[1].set_xlabel("TOPSIS Rank")
    axes[1].set_ylabel("VIKOR Rank")
    axes[1].set_title(f"TOPSIS vs VIKOR (r={r1:.3f})")
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(scored["topsis_score"],
                     scored["composite_score"],
                     alpha=0.4, color="purple", s=20)
    axes[2].set_xlabel("TOPSIS Score")
    axes[2].set_ylabel("Composite Score")
    axes[2].set_title("TOPSIS vs Composite")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Phase 5 — MCDM Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/mcdm_analysis.png", dpi=150)
    plt.close()
    print(f"Saved: figs/mcdm_analysis.png")
    print("\nDay 3 complete!")