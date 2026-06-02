"""
run_day2.py
───────────
Run this after run_day1.py is complete.
Command: python run_day2.py
"""
import subprocess, sys, os

print("=" * 52)
print("  MULE ACCOUNT DETECTOR — DAY 2")
print("=" * 52)

# Make sure Day 1 outputs exist
for f in ["data/accounts.csv", "data/transactions.csv", "data/risk_scores.csv"]:
    if not os.path.exists(f):
        print(f"\nERROR: {f} not found.")
        print("Please run python run_day1.py first.")
        sys.exit(1)

print("\n>>> Running graph_analysis.py")
print("-" * 40)
result = subprocess.run([sys.executable, "graph_analysis.py"])
if result.returncode != 0:
    print("ERROR in graph_analysis.py — stopping.")
    sys.exit(1)

print("\n" + "=" * 52)
print("  ALL DONE — check data/final_scores.csv")
print("=" * 52)