# Employee Attrition Analytics Platform

End-to-end HR analytics: model comparison (classical ML vs neural network vs Bayesian vs discriminant analysis),
REST scoring API, IBM Watson ML deployment scripts, interactive dashboard, technical report and executive presentation.

> **Data note:** `data/hr_attrition.csv` is **synthetic** (IBM HR-Analytics schema, seed 42). To use the real IBM dataset,
> pass it with `python src/train_models.py --data <file.csv>` and rebuild.

## Quick start
```bash
pip install -r requirements.txt
python src/generate_data.py        # (optional) regenerate synthetic data
python src/train_models.py         # compare 7 models, save best -> models/, predictions -> data/
python src/build_dashboard.py      # dashboard/index.html  (open in a browser; needs internet for Chart.js CDN)
python src/build_xlsx.py           # reports/HR_Attrition_Analytics.xlsx
python src/build_reports.py        # reports/Final_Technical_Report.docx + Executive_Presentation.pptx
python -m pytest -q tests          # API tests
python src/app.py                  # local REST API on :5000
```

## Layout
| Path | Content |
|---|---|
| `src/` | data generation, training, API, dashboard/xlsx/report builders |
| `watson/` | Watson ML deploy, scoring client, retraining Job script, `.env.example` |
| `docs/` | `API_DOCUMENTATION.md`, `WATSON_DEPLOYMENT_GUIDE.md` |
| `dashboard/` | `index.html` (generated) + `template.html` |
| `models/` | `best_model.joblib`, `metrics.json`, `model_comparison.csv` |
| `reports/` | Technical report (.docx), presentation (.pptx), workbook (.xlsx), figures |

## Result (synthetic data)
Best model: Linear Discriminant Analysis, hold-out AUC 0.772, CV AUC 0.793; neural network AUC 0.645.

## Before you submit
1. Run the Watson steps in `docs/WATSON_DEPLOYMENT_GUIDE.md` with **your** IBM Cloud account and add screenshots (not done in this package).
2. Put your name/ID on the report and slides; set `git config user.name/email`.
