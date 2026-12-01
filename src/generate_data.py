"""Generate a synthetic HR dataset modelled on the public IBM HR Analytics
Employee Attrition schema (1,470 rows).

To use the REAL IBM dataset instead, drop `WA_Fn-UseC_-HR-Employee-Attrition.csv`
into data/ and run:  python src/train_models.py --data data/<that file>
(the training code only needs the same column names).
"""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 1470

dept = rng.choice(["Research & Development", "Sales", "Human Resources"], N, p=[0.65, 0.30, 0.05])
roles = {
    "Research & Development": (["Research Scientist", "Laboratory Technician", "Manufacturing Director",
                                "Healthcare Representative", "Research Director"], [0.30, 0.27, 0.15, 0.15, 0.13]),
    "Sales": (["Sales Executive", "Sales Representative", "Manager"], [0.65, 0.20, 0.15]),
    "Human Resources": (["Human Resources", "Manager"], [0.80, 0.20]),
}
role = np.array([rng.choice(roles[d][0], p=roles[d][1]) for d in dept])
edu_field = rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"],
                       N, p=[0.38, 0.30, 0.10, 0.10, 0.08, 0.04])
age = np.clip(rng.normal(37, 9, N).round(), 18, 60).astype(int)
total_years = np.clip((age - 18) * rng.uniform(0.25, 0.85, N), 0, 40).round().astype(int)
level = np.clip(1 + (total_years // 6) + rng.integers(-1, 2, N), 1, 5)
senior = np.isin(role, ["Manager", "Research Director"])
level[senior] = np.maximum(level[senior], 4)
income = (2200 + level * 2600 + total_years * 90 + rng.normal(0, 900, N)).clip(1050, 20000).round().astype(int)
years_co = np.minimum(total_years, np.clip(rng.gamma(2.2, 3.2, N).round(), 0, 40)).astype(int)
yrs_role = np.minimum(years_co, rng.integers(0, 9, N))
yrs_promo = np.minimum(years_co, rng.integers(0, 12, N))
yrs_mgr = np.minimum(years_co, rng.integers(0, 10, N))
overtime = rng.choice(["Yes", "No"], N, p=[0.28, 0.72])
travel = rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], N, p=[0.71, 0.19, 0.10])
marital = rng.choice(["Married", "Single", "Divorced"], N, p=[0.46, 0.32, 0.22])
stock = np.where(marital == "Single", rng.choice([0, 1, 2, 3], N, p=[0.7, 0.2, 0.07, 0.03]),
                 rng.choice([0, 1, 2, 3], N, p=[0.38, 0.40, 0.15, 0.07]))
dist = np.clip(rng.gamma(1.6, 5.5, N).round(), 1, 29).astype(int)
jobsat = rng.choice([1, 2, 3, 4], N, p=[0.20, 0.19, 0.30, 0.31])
envsat = rng.choice([1, 2, 3, 4], N, p=[0.19, 0.20, 0.31, 0.30])
wlb = rng.choice([1, 2, 3, 4], N, p=[0.05, 0.23, 0.61, 0.11])
jobinv = rng.choice([1, 2, 3, 4], N, p=[0.05, 0.25, 0.59, 0.11])
relsat = rng.choice([1, 2, 3, 4], N, p=[0.19, 0.21, 0.31, 0.29])
numco = np.clip(rng.poisson(2.2, N), 0, 9)
hike = rng.integers(11, 26, N)

# latent attrition risk (logistic) -- drivers mirror well-known HR findings
z = (-2.55
     + 1.25 * (overtime == "Yes")
     + 0.75 * (travel == "Travel_Frequently") - 0.5 * (travel == "Non-Travel")
     + 0.60 * (marital == "Single")
     + 0.55 * (stock == 0)
     - 0.30 * (jobsat - 2.5) - 0.25 * (envsat - 2.5) - 0.30 * (wlb - 2.5)
     - 0.18 * (jobinv - 2.5)
     - 0.045 * (age - 37)
     - 0.00020 * (income - 6500)
     + 0.025 * dist
     + 0.10 * np.minimum(numco, 6)
     + 0.07 * yrs_promo
     - 0.05 * years_co
     + 0.45 * (role == "Sales Representative") + 0.35 * (role == "Laboratory Technician")
     + 0.15 * (dept == "Human Resources")
     + rng.normal(0, 0.55, N))
p = 1 / (1 + np.exp(-z))
attr = rng.random(N) < p

df = pd.DataFrame({
    "EmployeeNumber": np.arange(1, N + 1),
    "Age": age,
    "Attrition": np.where(attr, "Yes", "No"),
    "BusinessTravel": travel,
    "DailyRate": rng.integers(102, 1500, N),
    "Department": dept,
    "DistanceFromHome": dist,
    "Education": rng.choice([1, 2, 3, 4, 5], N, p=[0.12, 0.19, 0.39, 0.27, 0.03]),
    "EducationField": edu_field,
    "EnvironmentSatisfaction": envsat,
    "Gender": rng.choice(["Male", "Female"], N, p=[0.60, 0.40]),
    "JobInvolvement": jobinv,
    "JobLevel": level,
    "JobRole": role,
    "JobSatisfaction": jobsat,
    "MaritalStatus": marital,
    "MonthlyIncome": income,
    "NumCompaniesWorked": numco,
    "OverTime": overtime,
    "PercentSalaryHike": hike,
    "PerformanceRating": np.where(rng.random(N) < 0.85, 3, 4),
    "RelationshipSatisfaction": relsat,
    "StockOptionLevel": stock,
    "TotalWorkingYears": total_years,
    "TrainingTimesLastYear": rng.integers(0, 7, N),
    "WorkLifeBalance": wlb,
    "YearsAtCompany": years_co,
    "YearsInCurrentRole": yrs_role,
    "YearsSinceLastPromotion": yrs_promo,
    "YearsWithCurrManager": yrs_mgr,
})
quarters = ["2024-Q1","2024-Q2","2024-Q3","2024-Q4","2025-Q1","2025-Q2","2025-Q3","2025-Q4","2026-Q1","2026-Q2","2026-Q3"]
df["ExitQuarter"] = np.where(attr, rng.choice(quarters, N), "")

out = Path(__file__).resolve().parents[1] / "data" / "hr_attrition.csv"
df.to_csv(out, index=False)
print(f"wrote {out}  rows={len(df)}  attrition rate={attr.mean():.1%}")
