# REST API Documentation – Employee Attrition Scoring

Two interchangeable endpoints share the same model (best model: **Linear Discriminant Analysis**, threshold 0.24):

| Endpoint | Purpose |
|---|---|
| **Local Flask API** (`src/app.py`, `http://127.0.0.1:5000`) | development / demo / testing – tested with `pytest` |
| **IBM Watson Machine Learning online deployment** (`watson/deploy_model.py`) | production scoring endpoint |

## 1. Local Flask API

### `GET /health`
`200` → `{"status":"ok","model":"Linear Discriminant (LDA)","threshold":0.24}`

### `GET /schema`
Returns required fields and which are categorical / numeric.

### `POST /predict`
Body: one JSON object containing all 28 feature fields (see `/schema`).

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
 "Age":29,"BusinessTravel":"Travel_Frequently","DailyRate":800,"Department":"Sales","DistanceFromHome":18,
 "Education":3,"EducationField":"Marketing","EnvironmentSatisfaction":1,"Gender":"Male","JobInvolvement":2,
 "JobLevel":1,"JobRole":"Sales Representative","JobSatisfaction":1,"MaritalStatus":"Single","MonthlyIncome":2400,
 "NumCompaniesWorked":4,"OverTime":"Yes","PercentSalaryHike":12,"PerformanceRating":3,"RelationshipSatisfaction":2,
 "StockOptionLevel":0,"TotalWorkingYears":6,"TrainingTimesLastYear":2,"WorkLifeBalance":2,"YearsAtCompany":2,
 "YearsInCurrentRole":1,"YearsSinceLastPromotion":2,"YearsWithCurrManager":1}'
```
Response `200`:
```json
{"attrition_probability": 0.986, "prediction": "Yes", "risk_category": "High"}
```
Errors: `400` body is not a JSON object · `422` missing fields (message lists them).

### `POST /predict_batch`
Body `{"employees":[{...},{...}]}` → `{"predictions":[{...},{...}]}` (same order).

### Risk categories
`Low` < 0.146 ≤ `Medium` < 0.438 ≤ `High` (data-driven cut-offs: bottom 60 % / next 28 % / top 12 % of out-of-fold scores; stored in `models/metrics.json`).

## 2. IBM Watson Machine Learning endpoint
After `python watson/deploy_model.py` the console prints the `deployment_id`.

```
POST {WML_URL}/ml/v4/deployments/{deployment_id}/predictions?version=2021-05-01
Authorization: Bearer <IAM token>
Content-Type: application/json

{"input_data":[{"fields":[ ...28 feature names... ],"values":[[ ...row values... ]]}]}
```
Response: `{"predictions":[{"fields":["prediction","probability"],"values":[[1,[0.03,0.97]]]}]}`
(class 1 = leaves; apply the 0.24 threshold / risk cut-offs from the table above on `probability[1]`).

Get an IAM token: `POST https://iam.cloud.ibm.com/identity/token` with `grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey=<key>`.
`python watson/score_endpoint.py <deployment_id>` does all of this for 3 sample employees.

## 3. Automated retraining (Watson Studio Jobs)
See `docs/WATSON_DEPLOYMENT_GUIDE.md`.
