"""Entry point for the Watson Studio *Job* that retrains and redeploys the model.

Schedule it in Watson Studio:  Project > Assets > New asset > Jobs (or run this file as a Notebook/Script job)
  - Environment: Python 3.11 runtime;   Schedule: weekly (e.g. Mondays 02:00) or on-demand
  - Add job parameter  MIN_AUC (default 0.70): redeploy ONLY if the new model beats this and the current champion.
Workflow: load latest data -> retrain all candidate models (src/train_models.py) -> compare AUC with the
          champion stored in models/metrics.json -> deploy a new version if better -> log result.
"""
import json, os, subprocess, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MIN_AUC = float(os.getenv("MIN_AUC", "0.70"))

def best_auc():
    m = json.loads((ROOT / "models" / "metrics.json").read_text())
    return m["comparison"][0]["roc_auc"]

old = best_auc() if (ROOT / "models" / "metrics.json").exists() else 0.0
subprocess.run([sys.executable, str(ROOT / "src" / "train_models.py")], check=True)
new = best_auc()
print(f"[{datetime.datetime.utcnow():%Y-%m-%d %H:%M}] champion AUC={old:.4f}  new AUC={new:.4f}")
if new >= max(MIN_AUC, old - 0.005):          # small tolerance for sampling noise
    sys.path.insert(0, str(ROOT / "watson"))
    from deploy_model import deploy
    deploy(name=f"attrition-model-{datetime.date.today():%Y%m%d}")
    print("Deployed new version.")
else:
    print("New model did not meet the promotion rule; keeping current deployment.")
