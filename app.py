"""ChurnGuard - customer churn predictor.

Score one customer from a form, or upload a CSV of many customers.
Every prediction is saved to SQLite so the team keeps a history
that can be exported for follow-up calls.
"""

import csv
import io
import os
import sqlite3
from datetime import datetime

from flask import Flask, Response, jsonify, render_template, request

from churn_engine import FEATURES, SAMPLE_CUSTOMERS, ChurnModel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("CHURNGUARD_DB", os.path.join(BASE, "churn.db"))

MODEL = ChurnModel()


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               tenure_months INTEGER, monthly_charges REAL, usage_gb REAL,
               support_tickets INTEGER, late_payments INTEGER,
               satisfaction INTEGER, contract TEXT, payment_method TEXT,
               internet_service TEXT, churn_probability REAL, risk TEXT,
               predicted_at TEXT
           )"""
    )
    return conn


def log_prediction(result):
    customer = result["customer"]
    with db() as conn:
        conn.execute(
            "INSERT INTO predictions (tenure_months, monthly_charges, usage_gb,"
            " support_tickets, late_payments, satisfaction, contract,"
            " payment_method, internet_service, churn_probability, risk,"
            " predicted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                customer["tenure_months"],
                customer["monthly_charges"],
                customer["usage_gb"],
                customer["support_tickets"],
                customer["late_payments"],
                customer["satisfaction"],
                customer["contract"],
                customer["payment_method"],
                customer["internet_service"],
                result["churn_probability"],
                result["risk"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/summary")
def summary():
    with db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        high = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE risk = 'High'"
        ).fetchone()[0]
    data = MODEL.summary()
    data["predictions_made"] = total
    data["high_risk_found"] = high
    data["samples"] = SAMPLE_CUSTOMERS
    return jsonify(data)


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = MODEL.predict_one(payload)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    log_prediction(result)
    return jsonify(result)


@app.route("/api/batch", methods=["POST"])
def batch():
    upload = request.files.get("file")
    if upload is None or not upload.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400
    try:
        text = upload.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        return jsonify({"error": "That file is not readable CSV text."}), 400

    reader = csv.DictReader(io.StringIO(text))
    missing = [name for name in FEATURES if name not in (reader.fieldnames or [])]
    if missing:
        return jsonify(
            {"error": "CSV is missing columns: " + ", ".join(missing) + "."}
        ), 400

    results, errors = [], []
    for line, row in enumerate(reader, start=2):
        if line > 1002:
            errors.append("Stopped at 1000 rows to keep the demo fast.")
            break
        try:
            result = MODEL.predict_one(row)
        except ValueError as error:
            errors.append(f"Row {line}: {error}")
            continue
        log_prediction(result)
        results.append(result)

    if not results:
        return jsonify({"error": "No valid customer rows found.", "details": errors}), 400

    results.sort(key=lambda item: item["churn_probability"], reverse=True)
    counts = {"High": 0, "Medium": 0, "Low": 0}
    for result in results:
        counts[result["risk"]] += 1
    return jsonify({"count": len(results), "counts": counts,
                    "results": results, "errors": errors})


@app.route("/api/sample.csv")
def sample_csv():
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FEATURES)
    writer.writeheader()
    for sample in SAMPLE_CUSTOMERS.values():
        writer.writerow({name: sample[name] for name in FEATURES})
    extra = [
        [8, 104, 40, 4, 2, 3, "Month-to-month", "Cash", "Fiber"],
        [44, 71, 120, 1, 0, 8, "One year", "Credit card", "DSL"],
        [26, 55, 95, 0, 1, 7, "One year", "Bank transfer", "Mobile only"],
    ]
    for row in extra:
        writer.writerow(dict(zip(FEATURES, row)))
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample-customers.csv"},
    )


@app.route("/api/history")
def history():
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 25"
        ).fetchall()
    return jsonify({"history": [dict(row) for row in rows]})


@app.route("/api/history.csv")
def history_csv():
    with db() as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
    output = io.StringIO()
    fields = FEATURES + ["churn_probability", "risk", "predicted_at"]
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row))
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=churn-history.csv"},
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
