import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import networkx as nx
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.preprocessing import StandardScaler

ROOT   = r"G:\RESEARCH\supply_chain_project\#5 Supplier Selection"
SCORES = rf"{ROOT}\results\model_scores"
FIGS   = rf"{ROOT}\results\figs"
os.makedirs(SCORES, exist_ok=True)
os.makedirs(FIGS,   exist_ok=True)


def load_data():
    network = pd.read_csv(f"{SCORES}/supplier_network.csv")
    scored  = pd.read_csv(f"{SCORES}/supplier_risk_scored.csv")
    return network, scored


def build_graph(network_df):
    G = nx.DiGraph()
    for _, row in network_df.iterrows():
        G.add_edge(
            int(row["source"]),
            int(row["target"]),
            weight   = float(row["weight"]),
            rel_type = str(row["rel_type"])
        )
    return G


def compute_centrality(G):
    """Compute all centrality measures"""
    print("  Computing centrality measures...")
    degree_c    = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G, normalized=True)
    closeness   = nx.closeness_centrality(G)
    try:
        pagerank = nx.pagerank(G, alpha=0.85, max_iter=200)
    except:
        pagerank = {n: 1/len(G) for n in G.nodes()}
    try:
        in_degree  = nx.in_degree_centrality(G)
        out_degree = nx.out_degree_centrality(G)
    except:
        in_degree  = degree_c
        out_degree = degree_c

    rows = []
    for node in G.nodes():
        rows.append({
            "supplier_id"  : node,
            "degree_cent"  : round(degree_c.get(node, 0),    4),
            "betweenness"  : round(betweenness.get(node, 0), 4),
            "closeness"    : round(closeness.get(node, 0),   4),
            "pagerank"     : round(pagerank.get(node, 0),    6),
            "in_degree"    : round(in_degree.get(node, 0),   4),
            "out_degree"   : round(out_degree.get(node, 0),  4),
            "n_neighbors"  : G.degree(node)
        })
    return pd.DataFrame(rows)


def detect_communities(G, n_clusters=5):
    """Spectral clustering on adjacency matrix"""
    print(f"  Detecting {n_clusters} communities...")
    nodes  = list(G.nodes())
    adj    = nx.to_numpy_array(G, nodelist=nodes)

    # Add small noise for stability
    adj   += np.eye(len(nodes)) * 0.01

    try:
        sc     = SpectralClustering(
            n_clusters    = n_clusters,
            affinity      = "precomputed",
            random_state  = 42,
            n_init        = 10
        )
        labels = sc.fit_predict(adj)
    except:
        km     = KMeans(n_clusters=n_clusters, random_state=42)
        labels = km.fit_predict(adj)

    return pd.DataFrame({
        "supplier_id": nodes,
        "community"  : labels
    })


def compute_resilience_score(G, scored_df):
    """
    Supplier network resilience:
    - Suppliers with high betweenness are bottlenecks (risky)
    - Suppliers with many connections are critical nodes
    - Isolated suppliers are independent (safer)
    """
    centrality = compute_centrality(G)
    merged     = centrality.merge(
        scored_df[["supplier_id","risk_score",
                    "composite_score","archetype"]],
        on="supplier_id", how="left"
    )

    # Network risk = high centrality + high risk_score
    scaler  = StandardScaler()
    cent_sc = scaler.fit_transform(
        merged[["betweenness","pagerank","degree_cent"]].fillna(0))
    network_risk = cent_sc.mean(axis=1)

    merged["network_risk"]       = network_risk.round(4)
    merged["is_bottleneck"]      = (
        merged["betweenness"] > merged["betweenness"].quantile(0.9)
    ).astype(int)
    merged["is_critical_node"]   = (
        merged["degree_cent"] > merged["degree_cent"].quantile(0.9)
    ).astype(int)
    merged["network_resilience"] = (
        1 - merged["network_risk"].clip(
            merged["network_risk"].min(),
            merged["network_risk"].max())
    ).round(4)

    return merged, centrality


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 5 — Supplier Network Analysis  (Day 6)")
    print("=" * 60)

    network_df, scored = load_data()
    print(f"\nNetwork edges : {len(network_df)}")
    print(f"Suppliers     : {len(scored)}")

    # Build graph
    print("\nBuilding supplier network graph...")
    G = build_graph(network_df)
    print(f"  Nodes : {G.number_of_nodes()}")
    print(f"  Edges : {G.number_of_edges()}")
    print(f"  Density     : {nx.density(G):.4f}")
    print(f"  Is connected: {nx.is_weakly_connected(G)}")

    # Centrality
    print("\nComputing network metrics...")
    resilience_df, centrality_df = compute_resilience_score(G, scored)

    print(f"\nTop 10 by PageRank (most influential):")
    top_pr = resilience_df.nlargest(10, "pagerank")[
        ["supplier_id","pagerank","betweenness",
         "degree_cent","archetype","is_bottleneck"]]
    print(top_pr.to_string(index=False))

    print(f"\nBottleneck suppliers: {resilience_df['is_bottleneck'].sum()}")
    print(f"Critical nodes      : {resilience_df['is_critical_node'].sum()}")

    # Community detection
    print("\nDetecting supplier communities...")
    communities = detect_communities(G, n_clusters=5)
    print(f"  Community sizes:")
    print(communities["community"].value_counts().sort_index().to_string())

    # Merge all
    final = resilience_df.merge(communities, on="supplier_id", how="left")

    # Save
    final.to_csv(f"{SCORES}/supplier_network_analysis.csv", index=False)
    centrality_df.to_csv(f"{SCORES}/supplier_centrality.csv", index=False)
    communities.to_csv(f"{SCORES}/supplier_communities.csv",  index=False)
    print(f"\nSaved: supplier_network_analysis.csv")
    print(f"Saved: supplier_centrality.csv")
    print(f"Saved: supplier_communities.csv")

    # ── Plots ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Degree distribution
    degrees = [d for _, d in G.degree()]
    axes[0].hist(degrees, bins=30,
                  color="steelblue", edgecolor="white")
    axes[0].set_xlabel("Degree")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Degree Distribution")
    axes[0].grid(True, alpha=0.3)

    # Plot 2: PageRank vs Risk Score
    axes[1].scatter(
        resilience_df["pagerank"],
        resilience_df["risk_score"].fillna(0.5),
        c    = resilience_df["is_bottleneck"],
        cmap = "RdYlGn_r",
        alpha= 0.6, s=30
    )
    axes[1].set_xlabel("PageRank")
    axes[1].set_ylabel("Risk Score")
    axes[1].set_title("PageRank vs Risk\n(red=bottleneck)")
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Community distribution
    comm_counts = communities["community"].value_counts().sort_index()
    axes[2].bar(
        [f"C{i}" for i in comm_counts.index],
        comm_counts.values,
        color="teal", edgecolor="white"
    )
    axes[2].set_xlabel("Community")
    axes[2].set_ylabel("Suppliers")
    axes[2].set_title("Community Sizes")
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.suptitle("Phase 5 — Supplier Network Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIGS}/network_analysis.png", dpi=150)
    plt.close()
    print(f"Saved: figs/network_analysis.png")

    # Plot 4: Small subgraph visualization
    fig, ax = plt.subplots(figsize=(10, 8))
    top_nodes = list(resilience_df.nlargest(50, "pagerank")["supplier_id"])
    subG      = G.subgraph(top_nodes)
    pos       = nx.spring_layout(subG, seed=42, k=0.5)

    pr_vals   = [resilience_df.loc[
        resilience_df["supplier_id"]==n, "pagerank"
    ].values[0] if n in resilience_df["supplier_id"].values
     else 0.001 for n in subG.nodes()]
    pr_norm   = np.array(pr_vals)
    pr_norm   = (pr_norm - pr_norm.min()) / (
        pr_norm.max() - pr_norm.min() + 1e-8) * 1000 + 50

    nx.draw_networkx(
        subG, pos, ax=ax,
        node_size  = pr_norm,
        node_color = pr_vals,
        cmap       = "RdYlGn_r",
        with_labels= False,
        arrows     = True,
        edge_color = "gray",
        alpha      = 0.7,
        width      = 0.5,
        arrowsize  = 8
    )
    ax.set_title("Top 50 Suppliers by PageRank\n"
                  "(node size = PageRank, color = risk)",
                  fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{FIGS}/supplier_network_graph.png", dpi=150)
    plt.close()
    print(f"Saved: figs/supplier_network_graph.png")
    print("Day 6 complete!")