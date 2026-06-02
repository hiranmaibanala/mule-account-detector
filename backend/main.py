"""
main.py
───────
The FastAPI server. Run it with:
  uvicorn backend.main:app --reload

Endpoints:
  GET  /                          → health check
  GET  /stats                     → overall detection summary
  GET  /account/{account_id}      → full risk report for one account
  POST /transaction               → score a new incoming transaction
  GET  /flagged                   → top 20 highest risk accounts
  GET  /money-trail/{account_id}  → transaction chain around an account
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import pandas as pd
import sys, os

# Make sure we can import scorer from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.scorer import score_account, get_top_flagged, get_stats, TRANSACTIONS, FINAL_SCORES

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Mule Account Detector API",
    description = "Real-time UPI mule account detection — RBI HaRBInger 2024",
    version     = "1.0.0",
)

# Allow React frontend (Day 4) to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ── Request/Response models ───────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    """What the frontend/bank sends us when a new transaction happens."""
    tx_id:    str
    sender:   str
    receiver: str
    amount:   float
    timestamp: str = None   # optional, defaults to now


class RiskResponse(BaseModel):
    """What we send back."""
    account_id:       str
    final_risk_score: float
    ml_score:         float
    graph_score:      float
    risk_level:       str          # LOW / MEDIUM / HIGH
    action:           str          # ALLOW / REVIEW / BLOCK
    reasons:          list[str]    # plain English explanations


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Health check — confirms server is running."""
    return {
        "status":  "running",
        "message": "Mule Account Detector API is live",
        "time":    datetime.now().isoformat(),
    }


@app.get("/stats")
def stats():
    """
    Overall detection summary.
    Shows how many accounts are HIGH/MEDIUM/LOW risk and detection rate.
    """
    return get_stats()


@app.get("/account/{account_id}", response_model=RiskResponse)
def get_account_risk(account_id: str):
    """
    Full risk report for a single account.
    Returns ML score, graph score, combined score, and plain English reasons.

    Example: GET /account/ACC002847
    """
    # Check account exists
    exists = (FINAL_SCORES["account_id"] == account_id).any()
    if not exists:
        raise HTTPException(
            status_code = 404,
            detail      = f"Account {account_id} not found in database"
        )

    result = score_account(account_id)
    return result


@app.post("/transaction", response_model=dict)
def score_transaction(tx: TransactionRequest):
    """
    Score a new incoming transaction in real time.
    Scores BOTH sender and receiver and returns the higher risk one.

    This is the main endpoint a bank would call every time a UPI
    payment is initiated.

    Example body:
    {
        "tx_id":    "TXN99999999",
        "sender":   "ACC001123",
        "receiver": "ACC002847",
        "amount":   95000.00
    }
    """
    timestamp = tx.timestamp or datetime.now().isoformat()

    # Score both sides of the transaction
    sender_risk   = score_account(tx.sender)
    receiver_risk = score_account(tx.receiver)

    # The transaction is suspicious if EITHER party is high risk
    max_score = max(
        sender_risk["final_risk_score"],
        receiver_risk["final_risk_score"]
    )

    if max_score >= 70:
        tx_action = "BLOCK"
        alert     = True
    elif max_score >= 30:
        tx_action = "REVIEW"
        alert     = True
    else:
        tx_action = "ALLOW"
        alert     = False

    return {
        "tx_id":        tx.tx_id,
        "timestamp":    timestamp,
        "amount":       tx.amount,
        "tx_action":    tx_action,
        "alert":        alert,
        "sender": {
            "account_id":  tx.sender,
            "risk_score":  sender_risk["final_risk_score"],
            "risk_level":  sender_risk["risk_level"],
            "action":      sender_risk["action"],
            "reasons":     sender_risk["reasons"],
        },
        "receiver": {
            "account_id":  tx.receiver,
            "risk_score":  receiver_risk["final_risk_score"],
            "risk_level":  receiver_risk["risk_level"],
            "action":      receiver_risk["action"],
            "reasons":     receiver_risk["reasons"],
        },
    }


@app.get("/flagged")
def get_flagged(limit: int = 20):
    """
    Top N highest risk accounts.
    Used by the dashboard to show the alert feed.

    Example: GET /flagged?limit=10
    """
    return {
        "flagged_accounts": get_top_flagged(limit),
        "count": limit,
    }


@app.get("/money-trail/{account_id}")
def get_money_trail(account_id: str, hops: int = 2):
    """
    Returns the transaction network around an account (up to N hops away).
    Used by the dashboard to draw the money trail graph.

    hops=1 → direct senders and receivers
    hops=2 → senders of senders, receivers of receivers (deeper chain)

    Example: GET /money-trail/ACC002847?hops=2
    """
    visited = set()
    nodes   = set()
    edges   = []

    def explore(acc_id, depth):
        if depth == 0 or acc_id in visited:
            return
        visited.add(acc_id)
        nodes.add(acc_id)

        # Who sent money TO this account?
        incoming = TRANSACTIONS[TRANSACTIONS["receiver"] == acc_id]
        for _, row in incoming.iterrows():
            nodes.add(row["sender"])
            edges.append({
                "from":   row["sender"],
                "to":     acc_id,
                "amount": row["amount"],
                "tx_id":  row["tx_id"],
            })
            explore(row["sender"], depth - 1)

        # Who did this account send money TO?
        outgoing = TRANSACTIONS[TRANSACTIONS["sender"] == acc_id]
        for _, row in outgoing.iterrows():
            nodes.add(row["receiver"])
            edges.append({
                "from":   acc_id,
                "to":     row["receiver"],
                "amount": row["amount"],
                "tx_id":  row["tx_id"],
            })
            explore(row["receiver"], depth - 1)

    explore(account_id, hops)

    # Attach risk scores to each node
    node_list = []
    for nid in nodes:
        score_row = FINAL_SCORES[FINAL_SCORES["account_id"] == nid]
        risk      = float(score_row["final_risk_score"].values[0]) if len(score_row) > 0 else 0.0
        level     = str(score_row["risk_level"].values[0])         if len(score_row) > 0 else "LOW"
        node_list.append({
            "account_id": nid,
            "risk_score": risk,
            "risk_level": level,
            "is_center":  nid == account_id,
        })

    # Deduplicate edges
    seen_edges = set()
    unique_edges = []
    for e in edges:
        key = (e["from"], e["to"], e["tx_id"])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    return {
        "center_account": account_id,
        "hops":           hops,
        "node_count":     len(node_list),
        "edge_count":     len(unique_edges),
        "nodes":          node_list[:100],    # cap for performance
        "edges":          unique_edges[:200],
    }