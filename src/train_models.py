"""Train & compare classical ML, Neural Network, Bayesian (Naive Bayes) and
Discriminant Analysis (LDA/QDA) models for employee attrition.
Outputs: models/best_model.joblib, models/metrics.json, data/predictions.csv, reports/figures/*.png
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "hr_attrition.csv"))
args = ap.parse_args()

(ROOT / "models").mkdir(exist_ok=True)
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(args.data)
y = (df["Attrition"] == "Yes").astype(int)
DROP = ["Attrition", "EmployeeNumber", "ExitQuarter"]
X = df.drop(columns=[c for c in DROP if c in df.columns])
cat = X.select_dtypes(exclude="number").columns.tolist()
num = [c for c in X.columns if c not in cat]

def prep(dense=True):
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])

def pipe(model, extra=None):
    steps = [("prep", prep())]
    if extra is not None: steps.append(("extra", extra))
    steps.append(("clf", model))
    return Pipeline(steps)

SEED = 42
models = {
    "Logistic Regression":      pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest":            pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED)),
    "Gradient Boosting":        pipe(GradientBoostingClassifier(random_state=SEED)),
    "Neural Network (MLP)":     pipe(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                                                   max_iter=800, random_state=SEED)),
    "Naive Bayes (Bayesian)":   pipe(GaussianNB()),
    "Linear Discriminant (LDA)":pipe(LinearDiscriminantAnalysis()),
    "Quadratic Discriminant (QDA)": pipe(QuadraticDiscriminantAnalysis(reg_param=0.9),
                                         extra=PCA(n_components=10, random_state=SEED)),
}

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

rows, fitted, probas = [], {}, {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    # threshold chosen on training data via CV predictions: maximise F1
    pc = cross_val_predict(m, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    thr = float(ths[np.argmax([f1_score(ytr, pc >= t) for t in ths])])
    pred = (p >= thr).astype(int)
    cv_auc = cross_val_score(m, X, y, cv=cv, scoring="roc_auc")
    rows.append(dict(model=name, threshold=round(thr, 2),
                     accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred, zero_division=0),
                     recall=recall_score(yte, pred), f1=f1_score(yte, pred), roc_auc=roc_auc_score(yte, p),
                     cv_auc_mean=cv_auc.mean(), cv_auc_std=cv_auc.std()))
    fitted[name], probas[name] = m, p
    print(f"{name:32s} AUC={rows[-1]['roc_auc']:.3f} F1={rows[-1]['f1']:.3f} CV-AUC={cv_auc.mean():.3f}")

res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
best_name = res.loc[0, "model"]
best_thr = float(res.loc[0, "threshold"])
print("\nBEST MODEL:", best_name, "threshold", best_thr)

# --- refit best on full data for deployment; honest out-of-fold scores for every employee
best = models[best_name]
oof = cross_val_predict(best, X, y, cv=cv, method="predict_proba")[:, 1]
best.fit(X, y)
joblib.dump({"pipeline": best, "threshold": best_thr, "features": X.columns.tolist(),
             "categorical": cat, "numeric": num, "model_name": best_name}, ROOT / "models" / "best_model.joblib")

q = np.quantile(oof, [0.60, 0.88])   # data-driven risk bands: bottom 60% Low, next 28% Medium, top 12% High
def band(p): return "High" if p >= q[1] else ("Medium" if p >= q[0] else "Low")
risk_cuts = {"medium_from": float(q[0]), "high_from": float(q[1])}
pred_df = df[["EmployeeNumber", "Department", "JobRole", "Age", "Gender", "MaritalStatus", "OverTime",
              "MonthlyIncome", "YearsAtCompany", "Attrition"]].copy()
pred_df["AttritionProbability"] = oof.round(4)
pred_df["RiskCategory"] = [band(p) for p in oof]
pred_df.to_csv(ROOT / "data" / "predictions.csv", index=False)

# --- explainability (permutation importance on hold-out, using a model trained on train split only)
tmp = models[best_name]; tmp.fit(Xtr, ytr)
pi = permutation_importance(tmp, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
best.fit(X, y)  # restore full fit

# --- Bayesian concepts: Beta-Binomial posterior for attrition rate per department
bayes = []
for d, g in df.groupby("Department"):
    k, n = int((g.Attrition == "Yes").sum()), len(g)
    a, b = 1 + k, 1 + n - k        # Beta(1,1) uniform prior
    lo, hi = stats.beta.ppf([0.025, 0.975], a, b)
    bayes.append(dict(department=d, n=n, leavers=k, posterior_mean=a / (a + b), ci_low=lo, ci_high=hi))
# Bayes' theorem worked example: P(leave | overtime)
pl = y.mean(); po_l = (df.loc[y == 1, "OverTime"] == "Yes").mean(); po = (df.OverTime == "Yes").mean()
bayes_example = dict(prior_leave=pl, p_overtime_given_leave=po_l, p_overtime=po,
                     posterior_leave_given_overtime=po_l * pl / po)

# --- Discriminant analysis diagnostics
lda = fitted["Linear Discriminant (LDA)"]
lda_scores = lda.named_steps["clf"].decision_function(lda.named_steps["prep"].transform(X))
box = stats.ttest_ind(lda_scores[y == 1], lda_scores[y == 0], equal_var=False)

metrics = dict(best_model=best_name, best_threshold=best_thr, risk_cutoffs=risk_cuts,
               comparison=res.round(4).to_dict("records"),
               top_features=imp.head(10).round(4).to_dict(),
               bayesian_department_rates=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in bayes],
               bayes_theorem_example={k: round(v, 4) for k, v in bayes_example.items()},
               lda_separation_welch_t=round(float(box.statistic), 3),
               n_train=len(Xtr), n_test=len(Xte), attrition_rate=round(float(y.mean()), 4))
(ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
res.round(4).to_csv(ROOT / "models" / "model_comparison.csv", index=False)

# --- figures
plt.figure(figsize=(6.5, 5))
for name, p in probas.items():
    f, t, _ = roc_curve(yte, p); plt.plot(f, t, label=f"{name} ({roc_auc_score(yte, p):.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves – hold-out set"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "roc_curves.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(yte, (probas[best_name] >= best_thr).astype(int)),
                       display_labels=["Stay", "Leave"]).plot(ax=ax, colorbar=False)
ax.set_title(f"Confusion matrix – {best_name}", fontsize=9); plt.tight_layout(); plt.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close()

plt.figure(figsize=(6.5, 4.5)); imp.head(10)[::-1].plot.barh(color="#1f4e79")
plt.xlabel("Drop in ROC-AUC when shuffled"); plt.title("Top drivers of attrition (permutation importance)")
plt.tight_layout(); plt.savefig(FIG / "feature_importance.png", dpi=150); plt.close()

plt.figure(figsize=(6.5, 4)); res.set_index("model")["roc_auc"][::-1].plot.barh(color="#2e75b6")
plt.xlim(0.5, 1); plt.xlabel("Hold-out ROC-AUC"); plt.title("Model comparison"); plt.tight_layout()
plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close()

dd = df.groupby("Department")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100)
plt.figure(figsize=(6, 3.8)); dd.plot.bar(color="#c55a11"); plt.ylabel("Attrition rate (%)"); plt.xticks(rotation=15)
plt.title("Attrition by department"); plt.tight_layout(); plt.savefig(FIG / "attrition_by_department.png", dpi=150); plt.close()
print(json.dumps({k: metrics[k] for k in ["best_model", "best_threshold", "risk_cutoffs"]}, indent=1))
