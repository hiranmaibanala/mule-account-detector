"""
run_day3.py
───────────
Starts the FastAPI server.
Command: python run_day3.py

Once running, open your browser at:
  http://localhost:8000         → health check
  http://localhost:8000/docs    → interactive API docs (auto-generated!)
  http://localhost:8000/stats   → detection summary
  http://localhost:8000/flagged → top flagged accounts
"""
import subprocess, sys, os

# Check Day 1 + 2 outputs exist
required = [
    "data/accounts.csv",
    "data/transactions.csv",
    "data/final_scores.csv",
    "models/xgb_model.json",
]
for f in required:
    if not os.path.exists(f):
        print(f"ERROR: {f} not found.")
        print("Please run run_day1.py and run_day2.py first.")
        sys.exit(1)

print("=" * 55)
print("  MULE ACCOUNT DETECTOR — DAY 3")
print("  Starting FastAPI server...")
print("=" * 55)
print()
print("  Open these URLs in your browser:")
print("  http://localhost:8000/docs    ← interactive API docs")
print("  http://localhost:8000/stats   ← detection summary")
print("  http://localhost:8000/flagged ← top flagged accounts")
print()
print("  To test with live transactions, open a NEW terminal and run:")
print("  python backend/simulator.py")
print()
print("  Press Ctrl+C to stop the server.")
print("-" * 55)

subprocess.run([
    sys.executable, "-m", "uvicorn",
    "backend.main:app",
    "--reload",
    "--host", "0.0.0.0",
    "--port", "8000",
])