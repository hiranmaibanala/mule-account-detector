# 🔍 Mule Account Detector


> Detects mule accounts in UPI transaction networks using XGBoost ML + NetworkX graph analysis

---

## What This Does
Identifies bank accounts used to launder stolen money (mule accounts)
by analysing 200,000 simulated UPI transactions across 10,000 accounts.
Achieves **90.2% detection rate** with **ROC-AUC 0.99**.

## Tech Stack
`Python` `XGBoost` `SHAP` `NetworkX` `FastAPI` `React` `Pandas`

## How to Run

### 1. Install dependencies
pip install faker xgboost scikit-learn shap pandas numpy networkx python-louvain fastapi uvicorn

### 2. Generate data + train model
python run_day1.py

### 3. Run graph analysis
python run_day2.py

### 4. Start the API server
python run_day3.py

### 5. Start the dashboard (new terminal)
cd frontend
npm install
npm start

Open http://localhost:3000

## Key Results
- 10,000 synthetic accounts, 200,000 UPI transactions
- XGBoost classifier: ROC-AUC 0.99
- Graph analysis: PageRank, Louvain, cycle detection
- 90.2% of mule accounts flagged as HIGH risk
- Real-time scoring via FastAPI
- React dashboard with live feed + money trail graph