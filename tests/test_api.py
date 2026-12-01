import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from app import app, FEATURES

def sample():
    row = pd.read_csv(ROOT / "data" / "hr_attrition.csv").iloc[0][FEATURES].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}

def test_health():
    assert app.test_client().get("/health").get_json()["status"] == "ok"

def test_predict():
    r = app.test_client().post("/predict", json=sample()); j = r.get_json()
    assert r.status_code == 200 and 0 <= j["attrition_probability"] <= 1 and j["risk_category"] in {"Low", "Medium", "High"}

def test_batch():
    r = app.test_client().post("/predict_batch", json={"employees": [sample(), sample()]})
    assert len(r.get_json()["predictions"]) == 2

def test_missing_field():
    assert app.test_client().post("/predict", json={"Age": 30}).status_code == 422
