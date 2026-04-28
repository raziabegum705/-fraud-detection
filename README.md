# 🛡️ Credit Card Fraud Detection System

> End-to-end ML project — Random Forest + SMOTE + interactive light-theme dashboard website.
> Built for placements, internships, and GitHub proof of work.

---

## 📁 Folder Structure

```
fraud-detection/
│
├── data/
│   ├── generate_data.py      ← Creates transactions.csv (5000 rows)
│   └── transactions.csv      ← Auto-generated dataset
│
├── src/
│   ├── preprocess.py         ← Feature engineering + scaling
│   ├── train_model.py        ← Random Forest + SMOTE training
│   └── predict.py            ← Single transaction prediction
│
├── models/
│   ├── fraud_model.pkl       ← Saved model
│   └── scaler.pkl            ← Saved StandardScaler
│
├── outputs/                  ← Export CSVs here
├── images/                   ← Screenshots here
│
├── index.html                ← Light-theme dashboard website ⭐
├── main.py                   ← One-command pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection.git
cd fraud-detection
```

### 2. Create virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — One command
```bash
python main.py
```
This generates data → trains model → opens `index.html` in your browser.

### Option B — Step by step
```bash
python data/generate_data.py   # generate dataset
python src/train_model.py      # train model
# Then open index.html in your browser (double-click it)
```

---

## 🌐 Dashboard

Just **double-click `index.html`** — no server needed!

Features:
- Live transaction feed simulation
- Interactive fraud checker form
- Probability gauge + risk level indicator
- How It Works pipeline diagram
- Full tech stack showcase

---

## 🔬 ML Pipeline

```
Transaction Data
      ↓
Feature Engineering  →  log(amount), high_risk_hour, distance
      ↓
StandardScaler  →  normalize all features
      ↓
SMOTE  →  oversample fraud class (fix imbalance)
      ↓
Random Forest (200 trees, class_weight=balanced)
      ↓
Fraud Probability Score  →  LOW / MEDIUM / HIGH risk
```

---

## 🌐 GitHub Push

```bash
git init
git add .
git commit -m "Initial commit: Credit Card Fraud Detection System"

# Create empty repo on GitHub, then:
git remote add origin https://github.com/YOUR_USERNAME/fraud-detection.git
git branch -M main
git push -u origin main

# Future updates:
git add .
git commit -m "update message"
git push
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas / NumPy | Data handling |
| Scikit-learn | ML model + scaling |
| imbalanced-learn | SMOTE oversampling |
| Matplotlib / Seaborn | Visualizations |
| HTML / CSS / JS | Dashboard website |

---

## 📄 License

MIT — free to use for portfolio and learning.
