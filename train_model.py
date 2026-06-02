"""
train_model.py
──────────────
Reads the CSVs from generate_data.py, engineers features per account,
trains an XGBoost classifier, then prints SHAP explanations.

FEATURES WE ENGINEER (the "suspicious signals"):
  1. account_age_days         → new accounts = suspicious
  2. total_received           → total money received
  3. total_sent               → total money sent
  4. passthrough_ratio        → sent / received  (mules forward almost everything)
  5. num_unique_senders       → many senders to one account = star pattern
  6. num_unique_receivers     → one account sending to many = smurfing
  7. tx_count                 → total number of transactions
  8. avg_tx_amount            → large averages = suspicious
  9. max_tx_amount            → very large single transfer
  10. tx_velocity             → transactions per day (high = suspicious)
  11. large_tx_ratio          → % of transactions over 50k
  12. small_tx_ratio          → % of transactions under 5k (smurfing)
"""

import pandas as pd
import numpy as np
import shap
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

REFERENCE_DATE = datetime(2024, 4, 1)   # "today" in our simulation

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")
accounts = pd.read_csv("data/accounts.csv")
txns     = pd.read_csv("data/transactions.csv")

accounts["open_date"] = pd.to_datetime(accounts["open_date"])
txns["timestamp"]     = pd.to_datetime(txns["timestamp"])

print(f"   Accounts: {len(accounts):,}")
print(f"   Transactions: {len(txns):,}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Feature engineering
# For each account, compute behavioural stats from their transactions
# ─────────────────────────────────────────────────────────────────────────────
print("Engineering features...")

# Split transactions into "sent" and "received" views
sent_txns = txns.rename(columns={"sender": "account_id"})
recv_txns = txns.rename(columns={"receiver": "account_id"})

# Stats when this account is the SENDER
sent_stats = sent_txns.groupby("account_id").agg(
    total_sent          = ("amount", "sum"),
    num_unique_receivers= ("receiver", "nunique"),
    num_sent_txns       = ("amount", "count"),
    max_sent_amount     = ("amount", "max"),
).reset_index()

# Stats when this account is the RECEIVER
recv_stats = recv_txns.groupby("account_id").agg(
    total_received      = ("amount", "sum"),
    num_unique_senders  = ("sender", "nunique"),
    num_recv_txns       = ("amount", "count"),
    avg_recv_amount     = ("amount", "mean"),
).reset_index()

# Large vs small transaction ratios
sent_txns_copy = sent_txns.copy()
sent_txns_copy["is_large"] = (sent_txns_copy["amount"] > 50_000).astype(int)
sent_txns_copy["is_small"] = (sent_txns_copy["amount"] < 5_000).astype(int)

ratio_stats = sent_txns_copy.groupby("account_id").agg(
    large_tx_ratio = ("is_large", "mean"),
    small_tx_ratio = ("is_small", "mean"),
).reset_index()

# Merge everything into one features table
features = accounts[["account_id", "open_date", "is_mule"]].copy()
features = features.merge(sent_stats, on="account_id", how="left")
features = features.merge(recv_stats, on="account_id", how="left")
features = features.merge(ratio_stats, on="account_id", how="left")

# Fill accounts that had zero transactions
features = features.fillna(0)

# Derived features
features["account_age_days"] = (
    REFERENCE_DATE - features["open_date"]
).dt.days

features["tx_count"] = features["num_sent_txns"] + features["num_recv_txns"]

features["passthrough_ratio"] = np.where(
    features["total_received"] > 0,
    features["total_sent"] / features["total_received"],
    0
)
# Cap passthrough at 2.0 to avoid extreme outliers
features["passthrough_ratio"] = features["passthrough_ratio"].clip(0, 2)

features["tx_velocity"] = np.where(
    features["account_age_days"] > 0,
    features["tx_count"] / features["account_age_days"],
    features["tx_count"]
)

features["avg_tx_amount"] = features["avg_recv_amount"]
features["max_tx_amount"] = features["max_sent_amount"]

print(f"   Feature table: {features.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Train / test split
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "account_age_days",
    "total_received",
    "total_sent",
    "passthrough_ratio",
    "num_unique_senders",
    "num_unique_receivers",
    "tx_count",
    "avg_tx_amount",
    "max_tx_amount",
    "tx_velocity",
    "large_tx_ratio",
    "small_tx_ratio",
]

X = features[FEATURE_COLS]
y = features["is_mule"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"   Mules in train: {y_train.sum()}  |  Mules in test: {y_test.sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Train XGBoost
# scale_pos_weight handles class imbalance (95 normal : 5 mule)
# ─────────────────────────────────────────────────────────────────────────────
print("Training XGBoost model...")

scale = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators      = 300,
    max_depth         = 6,
    learning_rate     = 0.05,
    scale_pos_weight  = scale,   # compensate for class imbalance
    use_label_encoder = False,
    eval_metric       = "logloss",
    random_state      = 42,
)
model.fit(X_train, y_train)

# Save model
model.save_model("models/xgb_model.json")
print("   Model saved to models/xgb_model.json")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Evaluate
# ─────────────────────────────────────────────────────────────────────────────
print("\n── MODEL PERFORMANCE ───────────────────────────────")
y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, target_names=["Normal", "Mule"]))
print(f"ROC-AUC score: {roc_auc_score(y_test, y_pred_prob):.4f}")
print("────────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Risk scores (0–100) for ALL accounts
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating risk scores for all accounts...")

all_probs = model.predict_proba(X)[:, 1]
features["risk_score"] = (all_probs * 100).round(1)

risk_output = features[["account_id", "risk_score", "is_mule"]].copy()
risk_output["risk_label"] = pd.cut(
    risk_output["risk_score"],
    bins  = [0, 30, 70, 100],
    labels= ["LOW", "MEDIUM", "HIGH"],
)
risk_output.to_csv("data/risk_scores.csv", index=False)
print("   Risk scores saved to data/risk_scores.csv")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — SHAP explanations
# SHAP tells you WHY each account got its risk score
# ─────────────────────────────────────────────────────────────────────────────
print("Computing SHAP values (explainability)...")

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Save SHAP for the test set
shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLS)
shap_df.to_csv("models/shap_values.csv", index=False)
print("   SHAP values saved to models/shap_values.csv")

# Print top 5 flagged accounts with explanation
print("\n── TOP 5 HIGHEST RISK ACCOUNTS ─────────────────────")
top5 = risk_output.nlargest(5, "risk_score")
for _, row in top5.iterrows():
    acc_idx  = features[features["account_id"] == row["account_id"]].index[0]
    acc_shap = explainer.shap_values(X.iloc[[acc_idx]])[0]
    top_feat = sorted(
        zip(FEATURE_COLS, acc_shap),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]
    reason = ", ".join([f"{f} ({'+' if v>0 else ''}{v:.2f})" for f, v in top_feat])
    mule_tag = " ← ACTUAL MULE" if row["is_mule"] == 1 else ""
    print(f"  {row['account_id']}  risk={row['risk_score']:.1f}/100{mule_tag}")
    print(f"    Top reasons: {reason}")
print("────────────────────────────────────────────────────")
print("\nDay 1 complete! Files ready for Day 2 (graph analysis).")