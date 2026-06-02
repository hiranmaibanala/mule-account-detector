"""
run_day1.py
───────────
Just runs both scripts in order.
Run this file to do everything: python run_day1.py
"""
import subprocess, sys

print("=" * 52)
print("  MULE ACCOUNT DETECTOR — DAY 1")
print("=" * 52)

for script in ["generate_data.py", "train_model.py"]:
    print(f"\n>>> Running {script}")
    print("-" * 40)
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"ERROR in {script} — stopping.")
        sys.exit(1)

print("\n" + "=" * 52)
print("  ALL DONE — check data/ and models/ folders")
print("=" * 52)