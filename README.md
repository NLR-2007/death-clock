# Death Clock ☠

> "The Brutal Truth About How You're Living."

A machine learning web app that predicts life expectancy based on your health inputs — using real NHANES + WHO data and trained ML models (Linear Regression, Random Forest, Gradient Boosting).

---

## Project Structure

```
Death-Clock/
├── app.py                  # Streamlit web application (main entry point)
├── model_train.py          # Model training script
├── data_sets_clean.py      # Data cleaning pipeline
├── data_sets_download.py   # Raw data downloader
├── evaluate_model.py       # Model evaluation & reports
├── report.py               # Report generation
├── Requirements.txt        # Python dependencies
└── deathclock_data/
    ├── raw/                # Raw NHANES & WHO datasets
    ├── cleaned/            # Cleaned CSVs
    ├── models/             # Trained model files (.pkl, .json)
    └── reports/            # Evaluation plots & outputs
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r Requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

Then open your browser at: **http://localhost:8501**

---

## Pipeline (if starting from scratch)

Run these steps in order:

```bash
# Step 1 — Download raw datasets
python data_sets_download.py

# Step 2 — Clean & preprocess data
python data_sets_clean.py

# Step 3 — Train ML models
python model_train.py

# Step 4 — Evaluate models (optional)
python evaluate_model.py

# Step 5 — Launch the app
streamlit run app.py
```

> The trained models already exist in `deathclock_data/models/`, so you can skip to Step 5 if you just want to run the app.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Frontend | Streamlit, Plotly |
| ML Models | scikit-learn (Linear, Random Forest, Gradient Boost) |
| Data | NHANES 2017-2018, WHO Life Expectancy |
| Language | Python 3.8+ |

---

## Dataset Sources

- **NHANES** — National Health and Nutrition Examination Survey (CDC)
- **WHO** — World Health Organization Life Expectancy dataset
- **Sleep Health Data** — Kaggle sleep health dataset
