"""ChurnGuard engine: dataset, training, prediction plus explanations.

A subscription business loses money every time a customer quietly leaves.
This module trains a classifier on customer behaviour signals so a team can
spot the risky accounts early plus act before the cancellation arrives.

The training data is generated with a fixed seed. Every run rebuilds the
exact same dataset, so the reported metrics stay reproducible. The signals
mirror real telecom churn patterns: short tenure, month-to-month contracts,
rising bills, late payments plus repeated support tickets all push a
customer towards leaving.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "usage_gb",
    "support_tickets",
    "late_payments",
    "satisfaction",
]
CATEGORICAL_FEATURES = ["contract", "payment_method", "internet_service"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = ["Credit card", "Bank transfer", "Electronic check", "Cash"]
INTERNET_SERVICES = ["Fiber", "DSL", "Mobile only"]

SAMPLE_CUSTOMERS = {
    "high_risk": {
        "label": "High-risk example",
        "tenure_months": 3,
        "monthly_charges": 118,
        "usage_gb": 22,
        "support_tickets": 6,
        "late_payments": 3,
        "satisfaction": 2,
        "contract": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber",
    },
    "loyal": {
        "label": "Loyal example",
        "tenure_months": 58,
        "monthly_charges": 64,
        "usage_gb": 145,
        "support_tickets": 0,
        "late_payments": 0,
        "satisfaction": 9,
        "contract": "Two year",
        "payment_method": "Credit card",
        "internet_service": "Fiber",
    },
    "watch": {
        "label": "Watch-list example",
        "tenure_months": 20,
        "monthly_charges": 78,
        "usage_gb": 80,
        "support_tickets": 2,
        "late_payments": 1,
        "satisfaction": 6,
        "contract": "Month-to-month",
        "payment_method": "Bank transfer",
        "internet_service": "DSL",
    },
}


def generate_dataset(rows=4000, seed=42):
    """Build a reproducible customer dataset with realistic churn signals."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, rows)
    contract = rng.choice(CONTRACTS, rows, p=[0.52, 0.27, 0.21])
    payment = rng.choice(PAYMENT_METHODS, rows, p=[0.34, 0.28, 0.24, 0.14])
    internet = rng.choice(INTERNET_SERVICES, rows, p=[0.46, 0.34, 0.20])

    base_price = np.where(internet == "Fiber", 88, np.where(internet == "DSL", 58, 38))
    monthly = np.clip(base_price + rng.normal(0, 14, rows), 18, 145)
    usage = np.clip(rng.normal(85, 42, rows) + (internet == "Fiber") * 35, 2, 260)
    tickets = np.clip(rng.poisson(1.4, rows), 0, 9)
    late = np.clip(rng.poisson(0.7, rows) + (payment == "Electronic check"), 0, 6)
    satisfaction = np.clip(
        np.round(7.4 - tickets * 0.55 - late * 0.45 + rng.normal(0, 1.5, rows)),
        1,
        10,
    )

    # Latent churn score: each term is a behaviour a retention team knows.
    score = (
        -0.055 * tenure
        + 0.021 * monthly
        - 0.004 * usage
        + 0.42 * tickets
        + 0.48 * late
        - 0.34 * satisfaction
        + np.where(contract == "Month-to-month", 1.15, 0)
        + np.where(contract == "Two year", -0.85, 0)
        + np.where(payment == "Electronic check", 0.45, 0)
        + np.where(internet == "Fiber", 0.25, 0)
        + rng.normal(0, 0.85, rows)
        - 0.55
    )
    probability = 1 / (1 + np.exp(-score))
    churned = (rng.random(rows) < probability).astype(int)

    records = []
    for i in range(rows):
        records.append(
            {
                "tenure_months": int(tenure[i]),
                "monthly_charges": round(float(monthly[i]), 2),
                "usage_gb": round(float(usage[i]), 1),
                "support_tickets": int(tickets[i]),
                "late_payments": int(late[i]),
                "satisfaction": int(satisfaction[i]),
                "contract": str(contract[i]),
                "payment_method": str(payment[i]),
                "internet_service": str(internet[i]),
                "churned": int(churned[i]),
            }
        )
    return records


def _matrix(records):
    return [[record[name] for name in FEATURES] for record in records]


def _preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), list(range(len(NUMERIC_FEATURES)))),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                list(range(len(NUMERIC_FEATURES), len(FEATURES))),
            ),
        ]
    )


def _metrics(model, x_test, y_test):
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "f1": round(float(f1_score(y_test, predicted)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


class ChurnModel:
    """Trains two candidate models plus keeps the stronger one."""

    def __init__(self):
        self.records = generate_dataset()
        self.model = None
        self.model_name = ""
        self.metrics = {}
        self.comparison = {}
        self.feature_importance = []
        self.churn_rate = 0.0
        self._train()

    def _train(self):
        x = _matrix(self.records)
        y = [record["churned"] for record in self.records]
        self.churn_rate = round(float(np.mean(y)), 4)
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.22, random_state=42, stratify=y
        )

        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=280, random_state=42, n_jobs=-1, min_samples_leaf=2
            ),
        }
        best_auc = -1.0
        for name, estimator in candidates.items():
            pipeline = Pipeline(
                [("prep", _preprocessor()), ("model", estimator)]
            )
            pipeline.fit(x_train, y_train)
            scores = _metrics(pipeline, x_test, y_test)
            self.comparison[name] = scores
            if scores["roc_auc"] > best_auc:
                best_auc = scores["roc_auc"]
                self.model = pipeline
                self.model_name = name
                self.metrics = scores

        self.feature_importance = self._importance()

    def _importance(self):
        prep = self.model.named_steps["prep"]
        estimator = self.model.named_steps["model"]
        names = list(NUMERIC_FEATURES)
        encoder = prep.named_transformers_["cat"]
        names.extend(encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist())

        if hasattr(estimator, "feature_importances_"):
            values = estimator.feature_importances_
        else:
            values = np.abs(estimator.coef_[0])
            values = values / values.sum()

        ranked = sorted(zip(names, values), key=lambda pair: pair[1], reverse=True)
        pretty = {
            "tenure_months": "Tenure",
            "monthly_charges": "Monthly charges",
            "usage_gb": "Monthly usage",
            "support_tickets": "Support tickets",
            "late_payments": "Late payments",
            "satisfaction": "Satisfaction score",
        }
        output = []
        for name, value in ranked[:7]:
            label = pretty.get(name, name.replace("_", " ").title())
            output.append({"feature": label, "importance": round(float(value), 4)})
        return output

    def predict_one(self, customer):
        cleaned = validate_customer(customer)
        row = [[cleaned[name] for name in FEATURES]]
        probability = float(self.model.predict_proba(row)[0][1])
        return {
            "customer": cleaned,
            "churn_probability": round(probability, 4),
            "risk": risk_band(probability),
            "drivers": risk_drivers(cleaned),
            "action": recommended_action(probability),
        }

    def predict_many(self, customers):
        return [self.predict_one(customer) for customer in customers]

    def summary(self):
        return {
            "model_name": self.model_name,
            "metrics": self.metrics,
            "comparison": self.comparison,
            "feature_importance": self.feature_importance,
            "dataset_rows": len(self.records),
            "churn_rate": self.churn_rate,
        }


def risk_band(probability):
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def recommended_action(probability):
    if probability >= 0.65:
        return "Call this customer today with a retention offer."
    if probability >= 0.35:
        return "Send a check-in message plus a small loyalty discount."
    return "No action needed. Keep the normal service experience."


def risk_drivers(customer):
    """Plain-language reasons behind a prediction, strongest first."""
    drivers = []
    if customer["contract"] == "Month-to-month":
        drivers.append(("Month-to-month contract", "easy to leave at any time"))
    if customer["tenure_months"] < 12:
        drivers.append(("Short tenure", "still in the fragile first year"))
    if customer["support_tickets"] >= 3:
        drivers.append(("Repeated support tickets", "service problems keep coming back"))
    if customer["late_payments"] >= 2:
        drivers.append(("Late payments", "billing friction is building up"))
    if customer["satisfaction"] <= 4:
        drivers.append(("Low satisfaction", "the customer already sounds unhappy"))
    if customer["monthly_charges"] >= 100:
        drivers.append(("High monthly bill", "price pressure makes rivals look attractive"))
    if customer["usage_gb"] < 30:
        drivers.append(("Low usage", "the service may no longer feel worth paying for"))
    if customer["payment_method"] == "Electronic check":
        drivers.append(("Electronic check payment", "manual payment fails more often"))

    protectors = []
    if customer["contract"] == "Two year":
        protectors.append(("Two-year contract", "locked in with a long commitment"))
    if customer["tenure_months"] >= 36:
        protectors.append(("Long tenure", "a settled, habitual customer"))
    if customer["satisfaction"] >= 8:
        protectors.append(("High satisfaction", "the customer rates the service well"))
    if customer["support_tickets"] == 0 and customer["late_payments"] == 0:
        protectors.append(("Clean history", "no tickets plus no late payments"))

    return {
        "risk": [{"title": t, "detail": d} for t, d in drivers[:4]],
        "protective": [{"title": t, "detail": d} for t, d in protectors[:3]],
    }


def validate_customer(raw):
    """Coerce one customer dict into clean typed values or raise ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("Customer data must be an object.")

    def number(name, low, high, integer=False):
        value = raw.get(name)
        if value is None or value == "":
            raise ValueError(f"Missing value for {name}.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.")
        if not low <= value <= high:
            raise ValueError(f"{name} must stay between {low} and {high}.")
        return int(round(value)) if integer else round(value, 2)

    def choice(name, options):
        value = str(raw.get(name, "")).strip()
        for option in options:
            if value.lower() == option.lower():
                return option
        raise ValueError(f"{name} must be one of: {', '.join(options)}.")

    return {
        "tenure_months": number("tenure_months", 0, 120, integer=True),
        "monthly_charges": number("monthly_charges", 0, 500),
        "usage_gb": number("usage_gb", 0, 1000),
        "support_tickets": number("support_tickets", 0, 30, integer=True),
        "late_payments": number("late_payments", 0, 24, integer=True),
        "satisfaction": number("satisfaction", 1, 10, integer=True),
        "contract": choice("contract", CONTRACTS),
        "payment_method": choice("payment_method", PAYMENT_METHODS),
        "internet_service": choice("internet_service", INTERNET_SERVICES),
    }
