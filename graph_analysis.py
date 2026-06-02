"""
graph_analysis.py
─────────────────
Builds a transaction graph from transactions.csv and detects
suspicious patterns using graph algorithms.

WHAT WE BUILD:
  - A directed graph: nodes = accounts, edges = money transfers
  - Each edge has a weight = total amount transferred

ALGORITHMS WE RUN:
  1. PageRank          → finds accounts that many others point TO
                         (high PageRank = money collector = suspicious)
  2. In-degree /
     Out-degree        → star pattern detection
                         (many senders → one receiver = mule collecting)
  3. Strongly Connected
     Components (SCC)  → cycle detection
                         (Mule1→Mule2→Mule3→Mule1 = money laundering loop)
  4. Passthrough nodes → accounts where in-flow ≈ out-flow in the graph
                         (receives then immediately forwards = mule)
  5. Community detection (Louvain) → finds tightly-knit groups
                         (mule rings operate as clusters)

OUTPUT:
  data/graph_scores.csv  → graph risk score (0–100) per account
  data/final_scores.csv  → combined ML + graph score
"""

import pandas as pd
import numpy as np
import networkx as nx
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")
accounts  = pd.read_csv("data/accounts.csv")
txns      = pd.read_csv("data/transactions.csv")
ml_scores = pd.read_csv("data/risk_scores.csv")

print(f"   Accounts:     {len(accounts):,}")
print(f"   Transactions: {len(txns):,}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Build the directed graph
#
# DiGraph = Directed Graph (edges have direction: A→B is different from B→A)
# We aggregate multiple transfers between same pair into one weighted edge.
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding transaction graph...")

# Aggregate: if ACC001 sent to ACC002 five times, make one edge with
# weight = total amount and tx_count = number of transfers
edge_data = (
    txns.groupby(["sender", "receiver"])
    .agg(
        total_amount = ("amount", "sum"),
        tx_count     = ("amount", "count"),
        avg_amount   = ("amount", "mean"),
    )
    .reset_index()
)

G = nx.DiGraph()

# Add all accounts as nodes first (even those with zero transactions)
for acc_id in accounts["account_id"]:
    G.add_node(acc_id)

# Add edges with attributes
for _, row in edge_data.iterrows():
    G.add_edge(
        row["sender"],
        row["receiver"],
        weight       = row["total_amount"],
        tx_count     = row["tx_count"],
        avg_amount   = row["avg_amount"],
    )

print(f"   Graph nodes: {G.number_of_nodes():,}")
print(f"   Graph edges: {G.number_of_edges():,}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Compute graph features per node (account)
# ─────────────────────────────────────────────────────────────────────────────
print("\nComputing graph features...")

all_nodes = list(accounts["account_id"])

# ── 3a. PageRank ──────────────────────────────────────────────────────────────
# PageRank score: how important is this node?
# In a money network, high PageRank = lots of money flows TOWARD this account
# Mules that collect from many people get high PageRank.
print("   Running PageRank...")
pagerank = nx.pagerank(G, alpha=0.85, weight="weight")

# ── 3b. In-degree and Out-degree ──────────────────────────────────────────────
# in_degree  = how many UNIQUE accounts send money TO this account
# out_degree = how many UNIQUE accounts this account sends money TO
# Star mule: in_degree is very high (many senders), out_degree is low (1–2 receivers)
in_degree  = dict(G.in_degree())
out_degree = dict(G.out_degree())

# Weighted versions: total money IN and total money OUT via graph edges
in_weight  = {node: sum(d["weight"] for _, _, d in G.in_edges(node,  data=True))
              for node in G.nodes()}
out_weight = {node: sum(d["weight"] for _, _, d in G.out_edges(node, data=True))
              for node in G.nodes()}

# ── 3c. Graph passthrough ratio ───────────────────────────────────────────────
# Same idea as ML passthrough but calculated from the graph structure.
# If money_out / money_in is close to 1.0, the account is forwarding everything.
graph_passthrough = {}
for node in G.nodes():
    money_in  = in_weight.get(node, 0)
    money_out = out_weight.get(node, 0)
    if money_in > 0:
        graph_passthrough[node] = min(money_out / money_in, 2.0)
    else:
        graph_passthrough[node] = 0.0

# ── 3d. Strongly Connected Components (cycle detection) ──────────────────────
# SCC = a group of nodes where you can get from ANY node to ANY other node
# following the direction of edges. In a money graph this means a cycle:
#   Mule1 → Mule2 → Mule3 → Mule1
# Accounts in non-trivial SCCs (size > 1) are in a cycle — very suspicious.
print("   Detecting cycles (SCCs)...")
sccs = list(nx.strongly_connected_components(G))
node_scc_size = {}
for scc in sccs:
    for node in scc:
        node_scc_size[node] = len(scc)

# ── 3e. Shortest path hub score ───────────────────────────────────────────────
# Betweenness centrality: how often does this node sit on the shortest path
# between two OTHER nodes? High betweenness = money passes THROUGH this account
# = classic mule behaviour.
# NOTE: full betweenness is slow on 10k nodes, so we sample 500 nodes.
print("   Computing betweenness centrality (sampled)...")
betweenness = nx.betweenness_centrality(G, k=500, weight="weight", normalized=True)

# ── 3f. Neighbour mule contamination ─────────────────────────────────────────
# If your direct neighbours (senders to you, receivers from you) are mules,
# you are more likely to be a mule too. We use the ML labels for this.
mule_set = set(accounts[accounts["is_mule"] == 1]["account_id"])

def neighbour_mule_ratio(node):
    neighbours = set(G.predecessors(node)) | set(G.successors(node))
    if not neighbours:
        return 0.0
    mule_neighbours = len(neighbours & mule_set)
    return mule_neighbours / len(neighbours)

print("   Computing neighbour mule ratios...")
neighbour_mule = {node: neighbour_mule_ratio(node) for node in G.nodes()}

# ── 3g. Community detection (Louvain) ────────────────────────────────────────
# Louvain finds tightly-knit clusters of accounts.
# Mule rings tend to form small, dense clusters.
# We compute: community size (small dense = suspicious) and
#             fraction of mules in the same community.
print("   Running community detection (Louvain)...")
try:
    import community.community_louvain as community_louvain
    # Louvain needs undirected graph
    G_undirected = G.to_undirected()
    partition    = community_louvain.best_partition(G_undirected, weight="weight")

    # Group accounts by community
    from collections import defaultdict
    community_members = defaultdict(list)
    for node, comm_id in partition.items():
        community_members[comm_id].append(node)

    # For each node: what fraction of its community are known mules?
    community_mule_density = {}
    community_size_map     = {}
    for node, comm_id in partition.items():
        members      = community_members[comm_id]
        mule_count   = sum(1 for m in members if m in mule_set)
        community_mule_density[node] = mule_count / len(members)
        community_size_map[node]     = len(members)

    louvain_available = True
    print("   Louvain community detection done")

except ImportError:
    # Fallback if louvain not available
    print("   Louvain not available, skipping community features")
    louvain_available = False
    partition                = {node: 0 for node in G.nodes()}
    community_mule_density   = {node: 0.0 for node in G.nodes()}
    community_size_map       = {node: 0 for node in G.nodes()}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Assemble graph features into a dataframe
# ─────────────────────────────────────────────────────────────────────────────
print("\nAssembling graph feature table...")

graph_features = pd.DataFrame({
    "account_id":             all_nodes,
    "pagerank":               [pagerank.get(n, 0)              for n in all_nodes],
    "in_degree":              [in_degree.get(n, 0)             for n in all_nodes],
    "out_degree":             [out_degree.get(n, 0)            for n in all_nodes],
    "in_weight":              [in_weight.get(n, 0)             for n in all_nodes],
    "out_weight":             [out_weight.get(n, 0)            for n in all_nodes],
    "graph_passthrough":      [graph_passthrough.get(n, 0)     for n in all_nodes],
    "scc_size":               [node_scc_size.get(n, 1)         for n in all_nodes],
    "betweenness":            [betweenness.get(n, 0)           for n in all_nodes],
    "neighbour_mule_ratio":   [neighbour_mule.get(n, 0)        for n in all_nodes],
    "community_mule_density": [community_mule_density.get(n,0) for n in all_nodes],
    "community_size":         [community_size_map.get(n, 0)    for n in all_nodes],
})

print(f"   Graph feature table: {graph_features.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Compute a graph risk score (0–100) per account
#
# We don't train a second model here. Instead we build a weighted formula
# using the graph signals. Each signal is normalised to 0–1 first.
# ─────────────────────────────────────────────────────────────────────────────
print("Computing graph risk scores...")

def normalize(series):
    """Rescale any series to 0–1 range."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - mn) / (mx - mn)

gf = graph_features.copy()

# Normalize each signal
gf["n_pagerank"]           = normalize(gf["pagerank"])
gf["n_in_degree"]          = normalize(gf["in_degree"])
gf["n_graph_passthrough"]  = normalize(gf["graph_passthrough"])
gf["n_betweenness"]        = normalize(gf["betweenness"])
gf["n_neighbour_mule"]     = normalize(gf["neighbour_mule_ratio"])
gf["n_community_density"]  = normalize(gf["community_mule_density"])
gf["n_scc"]                = (gf["scc_size"] > 1).astype(float)  # 1 if in a cycle

# Weighted combination — weights chosen based on how strong each signal is
# for mule detection. Adjust these if you want to tune the model.
WEIGHTS = {
    "n_pagerank":          0.15,   # being a money hub
    "n_in_degree":         0.15,   # many senders → you (star pattern)
    "n_graph_passthrough": 0.20,   # forwarding everything out
    "n_betweenness":       0.15,   # sitting in the middle of chains
    "n_neighbour_mule":    0.20,   # connected to known mules
    "n_community_density": 0.10,   # in a mule-heavy community
    "n_scc":               0.05,   # part of a cycle
}

gf["graph_score_raw"] = sum(
    gf[col] * w for col, w in WEIGHTS.items()
)

# Scale to 0–100
gf["graph_risk_score"] = (normalize(gf["graph_score_raw"]) * 100).round(1)

graph_scores = gf[["account_id", "graph_risk_score"]].copy()
graph_scores.to_csv("data/graph_scores.csv", index=False)
print("   Graph scores saved → data/graph_scores.csv")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Combine ML score + Graph score → Final composite risk score
#
# Final = 60% ML score + 40% graph score
# ML score is more precise (trained on labels).
# Graph score adds network context ML can't see.
# ─────────────────────────────────────────────────────────────────────────────
print("\nMerging ML score + graph score into final composite score...")

final = (
    ml_scores[["account_id", "risk_score", "is_mule"]]
    .merge(graph_scores, on="account_id", how="left")
)
final["graph_risk_score"] = final["graph_risk_score"].fillna(0)

final["final_risk_score"] = (
    0.6 * final["risk_score"] + 0.4 * final["graph_risk_score"]
).round(1)

final["risk_level"] = pd.cut(
    final["final_risk_score"],
    bins   = [0, 30, 70, 100],
    labels = ["LOW", "MEDIUM", "HIGH"],
)

final.to_csv("data/final_scores.csv", index=False)
print("   Final scores saved → data/final_scores.csv")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Print summary + top flagged accounts
# ─────────────────────────────────────────────────────────────────────────────
print("\n── GRAPH ANALYSIS SUMMARY ──────────────────────────")

total     = len(final)
high_risk = (final["risk_level"] == "HIGH").sum()
mid_risk  = (final["risk_level"] == "MEDIUM").sum()
low_risk  = (final["risk_level"] == "LOW").sum()
mules_in_high = final[
    (final["risk_level"] == "HIGH") & (final["is_mule"] == 1)
].shape[0]
total_mules = final["is_mule"].sum()

print(f"  Total accounts:    {total:,}")
print(f"  HIGH risk:         {high_risk:,}  ({high_risk/total*100:.1f}%)")
print(f"  MEDIUM risk:       {mid_risk:,}  ({mid_risk/total*100:.1f}%)")
print(f"  LOW risk:          {low_risk:,}  ({low_risk/total*100:.1f}%)")
print(f"  Mules caught in HIGH bucket: {mules_in_high}/{total_mules} "
      f"({mules_in_high/total_mules*100:.1f}%)")

print("\n── CYCLE DETECTION ─────────────────────────────────")
cycle_nodes = gf[gf["scc_size"] > 1]
if len(cycle_nodes) > 0:
    print(f"  Accounts in money cycles: {len(cycle_nodes)}")
    mule_cycle = cycle_nodes[
        cycle_nodes["account_id"].isin(mule_set)
    ]
    print(f"  Of which are known mules: {len(mule_cycle)}")
else:
    print("  No cycles detected in this dataset")


print("\n── TOP 10 FINAL RISK ACCOUNTS ──────────────────────")
top10 = final.nlargest(10, "final_risk_score")[
    ["account_id", "risk_score", "graph_risk_score", "final_risk_score", "is_mule"]
]
top10.columns = ["Account", "ML Score", "Graph Score", "Final Score", "Actual Mule"]
print(top10.to_string(index=False))
print("────────────────────────────────────────────────────")
print("\nDay 2 complete! Files ready for Day 3 (FastAPI backend).")