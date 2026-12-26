# ChurnGuard — Customer Churn Predictor

ChurnGuard spots the customers who are about to leave a subscription service. Score one customer from a simple form. The app returns a churn probability with a clear risk band plus the reasons behind the score. A retention team can then call the right people before the cancellation arrives.

Keeping an existing customer costs far less than winning a new one. ChurnGuard turns everyday account signals into an early warning list. Tenure, monthly bill, usage, support tickets, late payments, satisfaction, contract type, payment method plus internet service all feed the model.

## Features

- **Instant risk score** — animated gauge with churn probability plus Low, Medium or High risk band
- **Plain-language reasons** — every score lists the warning signs plus the protective signals behind it
- **Recommended action** — each result ends with a practical next step for the retention team
- **Two models compared** — Logistic Regression races Random Forest. The stronger model serves live predictions
- **Honest scoreboard** — accuracy, precision, recall, F1 plus ROC-AUC measured on held-out customers
- **Feature importance chart** — see which signals drive churn the most
- **Batch CSV scoring** — upload a whole customer list. The riskiest accounts come first
- **One-click examples** — high-risk, watch-list plus loyal customers ready to try
- **Prediction history** — every score is saved to SQLite with a CSV export for follow-up calls
- **Polished interface** — light lavender retention dashboard with a radar hero panel, icon stat cards, dark mode toggle plus a matching shield favicon. Fully responsive on phone plus desktop

## How it works

1. A reproducible dataset of 4,000 customers is generated with a fixed seed. The signals mirror real telecom churn patterns.
2. Numeric features are scaled with `StandardScaler`. Category features pass through `OneHotEncoder`.
3. The data splits into training plus held-out test sets with stratification.
4. Logistic Regression plus Random Forest train inside scikit-learn pipelines.
5. The model with the better ROC-AUC goes live. The other model stays visible on the scoreboard.

## Model results

Measured on 880 held-out customers the live model never saw during training:

| Metric | Score |
| --- | --- |
| ROC-AUC | 0.835 |
| Accuracy | 81.5% |
| Precision | 68.3% |
| Recall | 39.6% |
| F1 | 0.502 |

Recall is the honest weak spot here. The model ranks risky customers well, which suits a call list. Catching every single churner would need richer signals such as recent usage drops or complaint text.

## Tech stack

- Python
- Flask
- scikit-learn
- NumPy
- SQLite
- HTML, CSS plus JavaScript

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. Click the **high-risk example** to see the gauge light up. Download the sample CSV from the page to try batch scoring.

## Project structure

```
customer-churn-predictor/
├── app.py               # Flask routes plus SQLite prediction history
├── churn_engine.py      # Dataset, training, prediction plus explanations
├── static/
│   └── favicon.svg      # Shield logo plus browser favicon
├── templates/
│   └── index.html       # Single-page dashboard
├── tests/
│   └── test_churn.py    # Engine plus route tests
└── requirements.txt
```

## Tests

```bash
python -m pytest tests/
```

The tests cover dataset reproducibility, model quality, sample risk bands, explanation drivers, input validation plus every Flask route including batch CSV scoring.

## Built by

Ashna Irfan — BS Artificial Intelligence student at Green International University, Lahore. This is project one in my Machine Learning series.
