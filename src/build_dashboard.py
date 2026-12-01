"""Build the interactive HR analytics dashboard (single self-contained HTML; Chart.js from CDN)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, joblib

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "hr_attrition.csv")
pr = pd.read_csv(ROOT / "data" / "predictions.csv")[["EmployeeNumber", "AttritionProbability", "RiskCategory"]]
m = json.loads((ROOT / "models" / "metrics.json").read_text())
d = df.merge(pr, on="EmployeeNumber")

recs = d[["EmployeeNumber", "Department", "JobRole", "Age", "Gender", "MaritalStatus", "Attrition", "ExitQuarter",
          "MonthlyIncome", "YearsAtCompany", "OverTime", "AttritionProbability", "RiskCategory"]].fillna("").to_dict("records")

# export the (linear) deployed model so the what-if form can score in the browser
b = joblib.load(ROOT / "models" / "best_model.joblib")
pipe = b["pipeline"]; ct = pipe.named_steps["prep"]; clf = pipe.named_steps["clf"]
scaler = ct.named_transformers_["num"]; ohe = ct.named_transformers_["cat"]
lin = {"num": b["numeric"], "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
       "cat": b["categorical"], "cats": [c.tolist() for c in ohe.categories_],
       "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
       "threshold": b["threshold"], "cuts": m["risk_cutoffs"]}
defaults = {c: (float(d[c].median()) if c in b["numeric"] else d[c].mode()[0]) for c in b["features"]}
payload = dict(records=recs, metrics=m, lin=lin, defaults=defaults,
               levels={c: sorted(d[c].unique().tolist()) for c in b["categorical"]})
html = (ROOT / "dashboard" / "template.html").read_text().replace("__DATA__", json.dumps(payload, default=float))
(ROOT / "dashboard" / "index.html").write_text(html)
print("dashboard/index.html", round(len(html) / 1024), "KB")
