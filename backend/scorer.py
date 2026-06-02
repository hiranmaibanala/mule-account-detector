"""
scorer.py
─────────
Loads the trained XGBoost model + all pre-computed scores.
Exposes one function: score_account(account_id) → risk dict.

This is the brain that main.py calls every time a request comes in.
"""

import pandas as pd
import numpy as np
import shap
from xgboost import XGBClassifier

# ── Load everything once at startup (not on every request) ───────────────────
print("  Loading model and data into memory...")

# Trained model
MODEL = XGBClassifier()
MODEL.load_model("models/xgb_model.json")

# Pre-computed scores from Day 1 + Day 2
FINAL_SCORES = pd.read_csv("data/final_scores.csv")
ACCOUNTS     = pd.read_csv("data/accounts.csv")
TRANSACTIONS = pd.read_csv("data/transactions.csv")

# SHAP explainer
EXPLAINER = shap.TreeExplainer(MODEL)

# Feature columns (must match Day 1 exactly)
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

# ── Build a feature row for any account on the fly ───────────────────────────
from datetime import datetime
REFERENCE_DATE = datetime(2024, 4, 1)

def build_features(account_id: str) -> pd.DataFrame:
    """Compute the 12 ML features for a given account from transactions."""
    sent = TRANSACTIONS[TRANSACTIONS["sender"]   == account_id]
    recv = TRANSACTIONS[TRANSACTIONS["receiver"] == account_id]

    acc_row  = ACCOUNTS[ACCOUNTS["account_id"] == account_id]
    open_date = pd.to_datetime(acc_row["open_date"].values[0]) if len(acc_row) > 0 else datetime(2024, 1, 1)
    age_days  = max((REFERENCE_DATE - open_date).days, 1)

    total_sent     = sent["amount"].sum()
    total_received = recv["amount"].sum()
    tx_count       = len(sent) + len(recv)

    passthrough = min(total_sent / total_received, 2.0) if total_received > 0 else 0.0
    velocity    = tx_count / age_days

    large_ratio = (sent["amount"] > 50_000).mean() if len(sent) > 0 else 0.0
    small_ratio = (sent["amount"] <  5_000).mean() if len(sent) > 0 else 0.0

    return pd.DataFrame([{
        "account_age_days":     age_days,
        "total_received":       total_received,
        "total_sent":           total_sent,
        "passthrough_ratio":    passthrough,
        "num_unique_senders":   recv["sender"].nunique()   if len(recv) > 0 else 0,
        "num_unique_receivers": sent["receiver"].nunique() if len(sent) > 0 else 0,
        "tx_count":             tx_count,
        "avg_tx_amount":        recv["amount"].mean() if len(recv) > 0 else 0.0,
        "max_tx_amount":        sent["amount"].max()  if len(sent) > 0 else 0.0,
        "tx_velocity":          velocity,
        "large_tx_ratio":       large_ratio,
        "small_tx_ratio":       small_ratio,
    }])


def _human_reason(feature: str, shap_val: float, feat_val: float) -> str:
    """Turn a feature name + SHAP value into a plain English sentence."""
    direction = "high" if shap_val > 0 else "low"
    templates = {
        "passthrough_ratio":    f"Forwards {feat_val*100:.0f}% of received money out (passthrough ratio {direction})",
        "account_age_days":     f"Account only {int(feat_val)} days old (very new account)",
        "num_unique_senders":   f"Receives money from {int(feat_val)} different senders (star pattern)",
        "tx_velocity":          f"Averaging {feat_val:.1f} transactions per day (unusually {direction} velocity)",
        "total_received":       f"Total received ₹{feat_val:,.0f} ({direction} inflow)",
        "total_sent":           f"Total sent ₹{feat_val:,.0f} ({direction} outflow)",
        "large_tx_ratio":       f"{feat_val*100:.0f}% of transactions are above ₹50,000 ({direction})",
        "small_tx_ratio":       f"{feat_val*100:.0f}% of transactions are below ₹5,000 — smurfing pattern",
        "num_unique_receivers": f"Sends money to {int(feat_val)} different receivers ({direction})",
        "tx_count":             f"Total of {int(feat_val)} transactions ({direction} activity)",
        "avg_tx_amount":        f"Average transaction amount ₹{feat_val:,.0f} ({direction})",
        "max_tx_amount":        f"Largest single transaction ₹{feat_val:,.0f}",
    }
    return templates.get(feature, f"{feature} = {feat_val:.2f} (SHAP: {shap_val:+.2f})")


# ── Main scoring function ─────────────────────────────────────────────────────

def score_account(account_id: str) -> dict:
    """
    Given an account_id, return a full risk assessment dict.
    Uses pre-computed final_score if available,
    falls back to live ML scoring for unknown accounts.
    """
    # Look up pre-computed score first
    row = FINAL_SCORES[FINAL_SCORES["account_id"] == account_id]

    if len(row) > 0:
        row         = row.iloc[0]
        ml_score    = float(row["risk_score"])
        graph_score = float(row["graph_risk_score"])
        final_score = float(row["final_risk_score"])
        risk_level  = str(row["risk_level"])
    else:
        # Unknown account: compute ML score on the fly, no graph score
        feats       = build_features(account_id)
        prob        = MODEL.predict_proba(feats)[0][1]
        ml_score    = round(prob * 100, 1)
        graph_score = 0.0
        final_score = ml_score
        risk_level  = "HIGH" if final_score > 70 else ("MEDIUM" if final_score > 30 else "LOW")

    # SHAP reasons
    feats      = build_features(account_id)
    shap_vals  = EXPLAINER.shap_values(feats)[0]
    feat_vals  = feats.iloc[0].to_dict()

    # Top 3 features by absolute SHAP value
    top3 = sorted(
        zip(FEATURE_COLS, shap_vals, [feat_vals[f] for f in FEATURE_COLS]),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    reasons = [_human_reason(f, sv, fv) for f, sv, fv in top3 if abs(sv) > 0.01]

    # Action recommendation
    if final_score >= 70:
        action = "BLOCK"
    elif final_score >= 30:
        action = "REVIEW"
    else:
        action = "ALLOW"

    return {
        "account_id":   account_id,
        "final_risk_score": final_score,
        "ml_score":     ml_score,
        "graph_score":  graph_score,
        "risk_level":   risk_level,
        "action":       action,
        "reasons":      reasons,
    }


def get_top_flagged(n: int = 20) -> list:
    """Return top N highest risk accounts."""
    top = FINAL_SCORES.nlargest(n, "final_risk_score")
    return top[["account_id", "final_risk_score", "risk_level", "is_mule"]].to_dict(orient="records")


def get_stats() -> dict:
    """Overall summary statistics."""
    total  = len(FINAL_SCORES)
    high   = (FINAL_SCORES["risk_level"] == "HIGH").sum()
    medium = (FINAL_SCORES["risk_level"] == "MEDIUM").sum()
    low    = (FINAL_SCORES["risk_level"] == "LOW").sum()
    mules  = int(FINAL_SCORES["is_mule"].sum())
    mules_in_high = int(
        FINAL_SCORES[
            (FINAL_SCORES["risk_level"] == "HIGH") &
            (FINAL_SCORES["is_mule"] == 1)
        ].shape[0]
    )
    return {
        "total_accounts":       total,
        "high_risk":            int(high),
        "medium_risk":          int(medium),
        "low_risk":             int(low),
        "known_mules":          mules,
        "mules_caught_in_high": mules_in_high,
        "detection_rate":       round(mules_in_high / mules * 100, 1) if mules > 0 else 0,
    }