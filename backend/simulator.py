"""
simulator.py
────────────
Sends fake transactions to your running FastAPI server to test it.
Run this in a SECOND terminal while the server is running.

Command: python backend/simulator.py
"""

import requests
import random
import time
import pandas as pd

BASE_URL = "http://localhost:8000"

# Load accounts to pick real IDs
accounts = pd.read_csv("data/accounts.csv")
all_ids  = list(accounts["account_id"])
mule_ids = list(accounts[accounts["is_mule"] == 1]["account_id"])

def random_tx():
    """Generate one fake transaction."""
    # 30% chance to involve a known mule account (makes it interesting)
    if random.random() < 0.3:
        if random.random() < 0.5:
            sender   = random.choice(mule_ids)
            receiver = random.choice(all_ids)
        else:
            sender   = random.choice(all_ids)
            receiver = random.choice(mule_ids)
        amount = random.uniform(50_000, 200_000)
    else:
        sender   = random.choice(all_ids)
        receiver = random.choice(all_ids)
        amount   = random.uniform(500, 50_000)

    while sender == receiver:
        receiver = random.choice(all_ids)

    return {
        "tx_id":    f"LIVE{random.randint(10000000, 99999999)}",
        "sender":   sender,
        "receiver": receiver,
        "amount":   round(amount, 2),
    }


def run_simulation(num_transactions=20, delay=1.5):
    print("=" * 55)
    print("  LIVE TRANSACTION SIMULATOR")
    print(f"  Sending {num_transactions} transactions to {BASE_URL}")
    print("=" * 55)

    # Check server is up
    try:
        r = requests.get(f"{BASE_URL}/")
        print(f"\n  Server status: {r.json()['status']}\n")
    except Exception:
        print("\n  ERROR: Server is not running!")
        print("  Start it first with: python run_day3.py")
        return

    blocked = 0
    reviewed = 0
    allowed = 0

    for i in range(num_transactions):
        tx = random_tx()
        print(f"[{i+1:02d}] Sending ₹{tx['amount']:>10,.0f}  "
              f"{tx['sender']} → {tx['receiver']}")

        try:
            r    = requests.post(f"{BASE_URL}/transaction", json=tx, timeout=10)
            data = r.json()

            action = data["tx_action"]
            s_risk = data["sender"]["risk_score"]
            r_risk = data["receiver"]["risk_score"]

            symbol = "🔴 BLOCK " if action == "BLOCK" else (
                     "🟡 REVIEW" if action == "REVIEW" else "🟢 ALLOW ")

            print(f"     {symbol}  |  sender risk: {s_risk:.0f}  "
                  f"receiver risk: {r_risk:.0f}")

            if action == "BLOCK" and data["alert"]:
                # Print the reason for the highest risk party
                high = data["sender"] if s_risk >= r_risk else data["receiver"]
                for reason in high["reasons"][:2]:
                    print(f"     ↳ {reason}")

            if action == "BLOCK":   blocked  += 1
            elif action == "REVIEW": reviewed += 1
            else:                    allowed  += 1

        except Exception as e:
            print(f"     ERROR: {e}")

        time.sleep(delay)

    print("\n" + "=" * 55)
    print(f"  SUMMARY: {blocked} blocked | {reviewed} reviewed | {allowed} allowed")
    print("=" * 55)


if __name__ == "__main__":
    run_simulation(num_transactions=20, delay=1.0)