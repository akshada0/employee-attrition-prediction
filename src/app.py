"""Local REST scoring API (same request/response contract as the Watson ML endpoint wrapper).
Run:  python src/app.py     ->  http://127.0.0.1:5000
"""
from pathlib import Path
import joblib, pandas as pd, json
from flask import Flask, request, jsonify

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = joblib.load(ROOT / "models" / "best_model.joblib")
CUTS = json.loads((ROOT / "models" / "metrics.json").read_text())["risk_cutoffs"]
FEATURES = BUNDLE["features"]
app = Flask(__name__)

def risk(p):
    return "High" if p >= CUTS["high_from"] else ("Medium" if p >= CUTS["medium_from"] else "Low")

def score(records):
    df = pd.DataFrame(records)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    p = BUNDLE["pipeline"].predict_proba(df[FEATURES])[:, 1]
    return [{"attrition_probability": round(float(x), 4), "prediction": "Yes" if x >= BUNDLE["threshold"] else "No",
             "risk_category": risk(x)} for x in p]

@app.get("/health")
def health():
    return jsonify(status="ok", model=BUNDLE["model_name"], threshold=BUNDLE["threshold"])

@app.get("/schema")
def schema():
    return jsonify(required_fields=FEATURES, categorical=BUNDLE["categorical"], numeric=BUNDLE["numeric"])

@app.post("/predict")
def predict():
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify(error="send a JSON object with employee fields"), 400
    try:
        return jsonify(score([body])[0])
    except ValueError as e:
        return jsonify(error=str(e)), 422

@app.post("/predict_batch")
def predict_batch():
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("employees"), list):
        return jsonify(error='send {"employees": [ {...}, ... ]}'), 400
    try:
        return jsonify(predictions=score(body["employees"]))
    except ValueError as e:
        return jsonify(error=str(e)), 422

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
