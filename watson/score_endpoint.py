"""Call the deployed Watson ML scoring endpoint (REST) -- both via SDK and raw HTTPS."""
import os, sys, json, requests, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from deploy_model import load_env, client, ROOT

def iam_token(api_key):
    r = requests.post("https://iam.cloud.ibm.com/identity/token",
                      data={"apikey": api_key, "grant_type": "urn:ibm:params:oauth:grant-type:apikey"})
    r.raise_for_status(); return r.json()["access_token"]

def score_raw(deployment_id, n=3):
    load_env()
    import joblib
    feats = joblib.load(ROOT / "models" / "best_model.joblib")["features"]
    rows = pd.read_csv(ROOT / "data" / "hr_attrition.csv")[feats].head(n)
    payload = {"input_data": [{"fields": feats, "values": rows.values.tolist()}]}
    url = f"{os.environ['WML_URL']}/ml/v4/deployments/{deployment_id}/predictions?version=2021-05-01"
    r = requests.post(url, json=payload, headers={"Authorization": f"Bearer {iam_token(os.environ['WML_API_KEY'])}"})
    r.raise_for_status(); return r.json()

if __name__ == "__main__":
    print(json.dumps(score_raw(sys.argv[1]), indent=2))
