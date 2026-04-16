from __future__ import annotations

from pathlib import Path
import sys

from flask import Flask, jsonify, render_template, request

try:
    from .model_service import FEATURES, HousePriceModel
except ImportError:
    # Allow direct script execution: python webapp/app.py
    sys.path.append(str(Path(__file__).resolve().parent))
    from model_service import FEATURES, HousePriceModel

app = Flask(__name__, template_folder="templates", static_folder="static")

DATA_PATH = Path(__file__).resolve().parent.parent / "train.csv"
MODEL = HousePriceModel(DATA_PATH)


def _defaults() -> dict:
    return {
        "OverallQual": 6,
        "GrLivArea": 1500,
        "GarageCars": 2,
        "YearBuilt": 2000,
        "TotalBsmtSF": 1000,
        "1stFlrSF": 1200,
        "BsmtFinSF1": 500,
        "2ndFlrSF": 300,
    }


@app.get("/")
def index():
    return render_template("index.html", features=FEATURES, defaults=_defaults())


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/model-info")
def model_info():
    return jsonify(MODEL.model_info())


@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True)
        missing = [f for f in FEATURES if f not in payload]
        if missing:
            return jsonify({"error": f"Missing feature(s): {missing}"}), 400

        prediction = MODEL.predict_one(payload)
        return jsonify({"predicted_sale_price": round(prediction, 2)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
