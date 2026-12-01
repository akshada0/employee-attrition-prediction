# IBM Watson Studio / Watson Machine Learning – Deployment Guide

The Watson scripts need **your IBM Cloud account** and cannot be run without it. Follow these steps and
take screenshots for the report (marked 📸).

## A. One-time setup
1. Create (free Lite plan is enough) **Watson Studio** and **Watson Machine Learning** on cloud.ibm.com. 📸
2. In Watson Studio create a **Project** → *Associate* the WML service (Manage → Services & integrations).
3. Create a **Deployment Space** (Deployments → New space) and associate WML. Copy its **Space GUID**.
4. IBM Cloud → Manage → Access (IAM) → **API keys** → Create. Copy it.
5. `cp watson/.env.example watson/.env` and fill `WML_URL` (region URL), `WML_API_KEY`, `WML_SPACE_ID`.
6. Upload `data/hr_attrition.csv` to the project as a data asset. 📸

## B. Deploy
```bash
pip install -r requirements.txt
python src/train_models.py
python watson/deploy_model.py        # stores model + creates online deployment
python watson/score_endpoint.py <deployment_id>
```
Check *Deployment Space → Deployments → attrition-lda-model-online → API reference* for the endpoint URL and code snippets. 📸

If `store_model` complains about the software spec or model type, run `client.software_specifications.list()` and
set `WML_SW_SPEC` / `WML_MODEL_TYPE` (the scikit-learn version must match `pip show scikit-learn`).

## C. Automated retraining job
1. In the Watson Studio project: **Add to project → Code editor / Notebook**; upload `src/` + `watson/retrain_job.py` (or use the Git integration).
2. **Assets → Jobs → Create job** → choose the script/notebook, a Python 3.11 environment. 📸
3. Add parameter `MIN_AUC=0.70`.
4. **Schedule**: repeat weekly (e.g. Monday 02:00). Save. 📸
5. Run once manually; check the run log: it prints champion AUC vs new AUC and whether it redeployed.

Promotion rule: redeploy only if new AUC ≥ max(MIN_AUC, champion AUC − 0.005).
