"""Deploy the trained attrition model to IBM Watson Machine Learning (online deployment => REST endpoint).

Prereqs: IBM Cloud account, Watson Studio + Watson Machine Learning services, a Deployment Space,
         `pip install ibm-watsonx-ai`, and a .env file (see .env.example).
Run:     python watson/deploy_model.py
NOTE: written against the ibm-watsonx-ai SDK; check the software-specification name available in your region
      (client.software_specifications.list()) and adjust SW_SPEC / MODEL_TYPE if IBM has retired a runtime.
"""
import os, sys, joblib, pandas as pd
from pathlib import Path
from ibm_watsonx_ai import APIClient, Credentials

ROOT = Path(__file__).resolve().parents[1]
SW_SPEC = os.getenv("WML_SW_SPEC", "runtime-24.1-py3.11")
MODEL_TYPE = os.getenv("WML_MODEL_TYPE", "scikit-learn_1.3")   # must match the sklearn version used for training

def load_env():
    env = ROOT / "watson" / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())

def client():
    load_env()
    c = APIClient(Credentials(url=os.environ["WML_URL"], api_key=os.environ["WML_API_KEY"]))
    c.set.default_space(os.environ["WML_SPACE_ID"])
    return c

def deploy(c=None, name="attrition-lda-model"):
    c = c or client()
    bundle = joblib.load(ROOT / "models" / "best_model.joblib")
    df = pd.read_csv(ROOT / "data" / "hr_attrition.csv")
    X, y = df[bundle["features"]], (df["Attrition"] == "Yes").astype(int)
    M = c.repository.ModelMetaNames
    meta = {M.NAME: name, M.TYPE: MODEL_TYPE,
            M.SOFTWARE_SPEC_ID: c.software_specifications.get_id_by_name(SW_SPEC)}
    stored = c.repository.store_model(model=bundle["pipeline"], meta_props=meta, training_data=X, training_target=y)
    model_id = c.repository.get_model_id(stored)
    D = c.deployments.ConfigurationMetaNames
    dep = c.deployments.create(model_id, meta_props={D.NAME: f"{name}-online", D.ONLINE: {}})
    dep_id = c.deployments.get_id(dep)
    print("model_id:", model_id); print("deployment_id:", dep_id)
    print("scoring URL:", c.deployments.get_scoring_href(dep))
    return model_id, dep_id

if __name__ == "__main__":
    deploy()
