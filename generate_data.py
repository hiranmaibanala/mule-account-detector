"""
generate_data.py
────────────────
Creates two CSV files:
  data/accounts.csv     → 10,000 fake bank accounts
  data/transactions.csv → 200,000 fake UPI transactions

About 5% of accounts are secretly labelled as "mule accounts".
Mule accounts have very different behaviour patterns (see below).
"""

import os
import random
import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta

# ── reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)
fake = Faker("en_IN")          # Indian locale → Indian names, cities

# ── config ───────────────────────────────────────────────────────────────────
NUM_ACCOUNTS     = 10_000
NUM_TRANSACTIONS = 200_000
MULE_FRACTION    = 0.05        # 5% of accounts are mules
SIM_DAYS         = 90          # simulate 90 days of transactions
START_DATE       = datetime(2024, 1, 1)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Generate accounts
# ─────────────────────────────────────────────────────────────────────────────
print("Generating accounts...")

num_mules  = int(NUM_ACCOUNTS * MULE_FRACTION)
num_normal = NUM_ACCOUNTS - num_mules

account_ids = [f"ACC{str(i).zfill(6)}" for i in range(1, NUM_ACCOUNTS + 1)]

labels = [0] * num_normal + [1] * num_mules
random.shuffle(labels)

def random_open_date(is_mule):
    if is_mule:
        days_ago = random.randint(1, 30)
    else:
        days_ago = random.randint(30, 1825)
    return (START_DATE - timedelta(days=days_ago)).strftime("%Y-%m-%d")

accounts = pd.DataFrame({
    "account_id":  account_ids,
    "name":        [fake.name() for _ in range(NUM_ACCOUNTS)],
    "city":        [fake.city() for _ in range(NUM_ACCOUNTS)],
    "open_date":   [random_open_date(lbl) for lbl in labels],
    "is_mule":     labels,
})

accounts.to_csv("data/accounts.csv", index=False)
print(f"   {NUM_ACCOUNTS} accounts saved  ({num_mules} mules)")


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Generate transactions
# ─────────────────────────────────────────────────────────────────────────────
print("Generating transactions...")

mule_ids   = set(accounts[accounts["is_mule"] == 1]["account_id"])
normal_ids = list(accounts[accounts["is_mule"] == 0]["account_id"])
all_ids    = list(accounts["account_id"])

transactions = []

for i in range(NUM_TRANSACTIONS):
    tx_id = f"TXN{str(i+1).zfill(8)}"

    tx_day    = random.randint(0, SIM_DAYS - 1)
    tx_hour   = random.randint(0, 23)
    tx_minute = random.randint(0, 59)
    tx_second = random.randint(0, 59)
    timestamp = START_DATE + timedelta(
        days=tx_day, hours=tx_hour, minutes=tx_minute, seconds=tx_second
    )

    sender   = random.choice(all_ids)
    receiver = random.choice(all_ids)
    while receiver == sender:
        receiver = random.choice(all_ids)

    amount = round(np.random.lognormal(mean=7, sigma=1.5), 2)
    amount = min(amount, 200_000)

    mule_list = list(mule_ids)

    if i % 3 == 0 and mule_list:
        # Chain pattern: normal → mule, large amount
        sender   = random.choice(normal_ids)
        receiver = random.choice(mule_list)
        amount   = round(random.uniform(50_000, 200_000), 2)

    elif i % 5 == 0 and mule_list:
        # Star pattern: many normals → one mule
        receiver = random.choice(mule_list)
        sender   = random.choice(normal_ids)
        amount   = round(random.uniform(1_000, 10_000), 2)

    elif i % 7 == 0 and mule_list:
        # Smurfing: mule sends out many small amounts
        sender   = random.choice(mule_list)
        receiver = random.choice(normal_ids)
        amount   = round(random.uniform(500, 4_999), 2)

    transactions.append({
        "tx_id":     tx_id,
        "sender":    sender,
        "receiver":  receiver,
        "amount":    amount,
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
    })

    if (i + 1) % 50_000 == 0:
        print(f"   ... {i+1:,} transactions done")

txn_df = pd.DataFrame(transactions)
txn_df.to_csv("data/transactions.csv", index=False)
print(f"   {NUM_TRANSACTIONS:,} transactions saved")
print("Data generation complete!")