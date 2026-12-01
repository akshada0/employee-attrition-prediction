"""Build the Final Technical Report (.docx) and Executive Presentation (.pptx)."""
import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as I, Pt as P
from pptx.dml.color import RGBColor as C

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "reports" / "figures"
m = json.loads((ROOT / "models" / "metrics.json").read_text())
df = pd.read_csv(ROOT / "data" / "hr_attrition.csv"); pr = pd.read_csv(ROOT / "data" / "predictions.csv")
d = df.merge(pr[["EmployeeNumber", "AttritionProbability", "RiskCategory"]], on="EmployeeNumber")
cur = d[d.Attrition == "No"]
best = m["comparison"][0]; N = len(df); left = (df.Attrition == "Yes").sum(); rate = left / N
ot = df.groupby("OverTime").Attrition.apply(lambda s: (s == "Yes").mean())
inc = df.groupby("Attrition").MonthlyIncome.mean()
dept = df.groupby("Department").Attrition.apply(lambda s: (s == "Yes").mean())
risk = cur.RiskCategory.value_counts()
hi = cur[cur.RiskCategory == "High"]
# illustrative impact model (ASSUMPTIONS, stated in the documents)
REPL = 0.50; SAVE = 0.20
annual = inc["Yes"] * 12; cost_each = annual * REPL
exp_leave_hi = hi.AttritionProbability.sum()
saving = exp_leave_hi * SAVE * cost_each
nn = next(r for r in m["comparison"] if r["model"].startswith("Neural"))
top = list(m["top_features"].items())[:5]

# ============================ DOCX ============================
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(11)
for s in ("Heading 1", "Heading 2"): doc.styles[s].font.name = "Arial"; doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
doc.add_heading("Employee Attrition Analytics Platform", 0)
doc.add_paragraph("Final Technical Report").runs[0].bold = True
doc.add_paragraph("Student name / ID: ______________      Course: ______________      Date: ______________")

def H(t, l=1): doc.add_heading(t, l)
def Pp(t): return doc.add_paragraph(t)
def B(t): doc.add_paragraph(t, style="List Bullet")
def table(rows, header, widths=None):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header): t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)
    doc.add_paragraph()
def fig(name, w=5.8, cap=""):
    doc.add_picture(str(FIG / name), width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: c = Pp(cap); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True

H("1. Executive summary")
Pp(f"This project builds an end-to-end HR analytics platform that predicts which employees are likely to leave. "
   f"On a {N:,}-employee dataset the overall attrition rate is {rate:.1%} (retention {1-rate:.1%}). Seven models were compared; "
   f"{best['model']} gave the best hold-out ROC-AUC ({best['roc_auc']:.3f}; 5-fold CV AUC {best['cv_auc_mean']:.3f}) and was selected for deployment. "
   f"The platform provides a scoring REST API, an IBM Watson Machine Learning deployment pipeline with scheduled retraining, and an interactive dashboard.")
Pp("Important: the dataset used in this package is synthetic (generated to follow the IBM HR-Analytics schema), so the numbers illustrate the method and should not be read as findings about a real organisation. Re-running the pipeline on the real IBM HR dataset or company data requires no code change.")

H("2. Business problem")
Pp("Employee attrition is costly: recruitment, onboarding, lost productivity and lost knowledge. HR teams normally react after resignation. "
   "The goal is to (a) predict individual attrition risk early, (b) explain the drivers, and (c) give HR a monitoring dashboard and a scoring service so retention actions can be targeted.")

H("3. Data and preparation")
Pp(f"The data has {N:,} rows and 30 attributes: demographics (age, gender, marital status), job (department, role, level, overtime, travel), compensation (monthly income, stock options, salary hike), "
   f"satisfaction ratings (job, environment, work-life balance, relationship), tenure (years at company / in role / since promotion) and the target Attrition (Yes/No). An ExitQuarter field supports trend KPIs.")
B("No missing values; identifier (EmployeeNumber) and ExitQuarter excluded from model inputs to avoid leakage.")
B("Numeric features standardised; categorical features one-hot encoded inside a scikit-learn Pipeline so the identical preprocessing is deployed with the model.")
B("Class imbalance (≈18 % leavers) handled by stratified splitting, class weights where supported, and F1-optimised decision thresholds chosen on training-data cross-validation (not on the test set).")
B("Evaluation: 75/25 stratified hold-out plus 5-fold stratified cross-validation, metric ROC-AUC (robust to imbalance) with precision/recall/F1 at the chosen threshold.")

H("4. HR analytics workflow")
Pp("Data → cleaning & feature pipeline → exploratory analysis → model comparison (classical ML, neural network, Bayesian, discriminant analysis) → threshold & risk-band calibration → deployment (Flask API locally; Watson ML online deployment) → dashboard → scheduled retraining via Watson Studio Job.")

H("5. Advanced analytics: model comparison")
Pp("Models compared: Logistic Regression, Random Forest, Gradient Boosting (classical ML); a two-hidden-layer Neural Network (MLP 32-16, L2 regularisation, early stopping); Gaussian Naive Bayes (Bayesian classifier); Linear and Quadratic Discriminant Analysis.")
table([[r["model"], f"{r['roc_auc']:.3f}", f"{r['cv_auc_mean']:.3f} ± {r['cv_auc_std']:.3f}", f"{r['recall']:.2f}", f"{r['precision']:.2f}", f"{r['f1']:.2f}", f"{r['accuracy']:.2f}"] for r in m["comparison"]],
      ["Model", "Hold-out AUC", "CV AUC", "Recall", "Precision", "F1", "Accuracy"])
fig("model_comparison.png", 5.0, "Figure 1 – Hold-out ROC-AUC by model")
fig("roc_curves.png", 5.2, "Figure 2 – ROC curves")
H("5.1 Neural networks vs classical ML", 2)
Pp(f"The neural network reached AUC {nn['roc_auc']:.3f}, clearly below the simpler models. With ~1,100 training rows, ≈18 % positives and mostly tabular, near-linear signal, a flexible network overfits or under-trains relative to a regularised linear model; classical ML is the better fit here. "
   f"Gradient boosting and random forest were competitive in CV but did not beat the linear models on hold-out. The top three linear/ensemble models are within about one CV standard deviation (≈{best['cv_auc_std']:.3f}) of each other, so the ranking between LDA and logistic regression should not be over-interpreted; LDA was selected on the pre-declared rule (highest hold-out AUC) and is also the most interpretable.")
H("5.2 Bayesian classification", 2)
bt = m["bayes_theorem_example"]
Pp(f"Naive Bayes applies Bayes' theorem P(Leave | x) ∝ P(x | Leave)·P(Leave) assuming conditionally independent features. It reached AUC {next(r for r in m['comparison'] if r['model'].startswith('Naive'))['roc_auc']:.3f}; the independence assumption is violated by correlated features (income, level, tenure, age), which limits it. "
   f"Worked example: prior P(Leave)={bt['prior_leave']:.3f}; likelihood P(Overtime|Leave)={bt['p_overtime_given_leave']:.3f}; evidence P(Overtime)={bt['p_overtime']:.3f}; posterior P(Leave|Overtime)={bt['posterior_leave_given_overtime']:.3f}.")
Pp("A Bayesian (Beta-Binomial, uniform prior) estimate of each department's attrition rate gives credible intervals that reflect sample size:")
table([[r["department"], r["n"], r["leavers"], f"{r['posterior_mean']:.1%}", f"{r['ci_low']:.1%} – {r['ci_high']:.1%}"] for r in m["bayesian_department_rates"]],
      ["Department", "n", "Leavers", "Posterior mean", "95% credible interval"])
H("5.3 Discriminant analysis", 2)
Pp(f"LDA assumes classes are multivariate normal with a shared covariance matrix; it finds the linear combination of features that best separates leavers from stayers. Many features here are ordinal/binary (one-hot), so normality is only approximate, but LDA is robust in practice. "
   f"The discriminant scores differ strongly between classes (Welch t = {m['lda_separation_welch_t']}). QDA (class-specific covariances, PCA-reduced to 10 components with regularisation) performed worse (AUC {next(r for r in m['comparison'] if r['model'].startswith('Quadratic'))['roc_auc']:.3f}) because estimating separate covariances from ~200 leavers is unstable — the shared-covariance LDA is the appropriate choice.")

H("6. Key insights")
fig("feature_importance.png", 5.2, "Figure 3 – Top drivers of attrition (hold-out permutation importance)")
B(f"Overtime is the clearest behavioural driver: attrition {ot['Yes']:.1%} with overtime vs {ot['No']:.1%} without.")
B(f"Pay: leavers earn on average {inc['Yes']:,.0f} per month vs {inc['No']:,.0f} for stayers; monthly income is the most important predictor ({top[0][1]:.3f} AUC drop when shuffled).")
B("Other drivers: age (younger staff leave more), single marital status, no stock options, low work-life balance, frequent business travel.")
B(f"Department matters little in this data (rates {dept.min():.1%}–{dept.max():.1%}); attrition is driven by working conditions and pay rather than by department, so retention actions should be targeted by individual risk profile.")
fig("attrition_by_department.png", 4.6, "Figure 4 – Attrition by department")
B(f"Current workforce risk: {risk.get('Low',0)} Low, {risk.get('Medium',0)} Medium, {risk.get('High',0)} High-risk employees.")

H("7. Model performance of the deployed model")
Pp(f"Deployed model: {best['model']}, decision threshold {best['threshold']}. On the hold-out set: recall {best['recall']:.0%} (it catches about {best['recall']*100:.0f} of every 100 leavers), precision {best['precision']:.0%} "
   f"(about {best['precision']*100:.0f} of every 100 flagged employees really leave), accuracy {best['accuracy']:.0%}. Precision is modest, so the model is best used to prioritise supportive conversations, not for any adverse employment decision.")
fig("confusion_matrix.png", 3.4, "Figure 5 – Confusion matrix (hold-out)")
Pp(f"Risk categories use data-driven cut-offs on out-of-fold probabilities: Low < {m['risk_cutoffs']['medium_from']:.3f} ≤ Medium < {m['risk_cutoffs']['high_from']:.3f} ≤ High (top 12 %).")

H("8. System architecture and deployment")
table([["data/", "Dataset (generated) and out-of-fold predictions"], ["src/train_models.py", "Pipeline, model comparison, best-model export, figures"],
       ["src/app.py", "Flask REST API: /health, /schema, /predict, /predict_batch (4 pytest tests)"],
       ["watson/deploy_model.py", "Stores model in WML and creates an online deployment"],
       ["watson/score_endpoint.py", "Calls the WML REST endpoint with an IAM token"],
       ["watson/retrain_job.py", "Watson Studio Job: retrain → compare with champion → redeploy if better"],
       ["dashboard/index.html", "Interactive dashboard with in-browser what-if scorer"]], ["Component", "Purpose"])
Pp("REST API details: docs/API_DOCUMENTATION.md. Watson set-up and scheduled-job steps: docs/WATSON_DEPLOYMENT_GUIDE.md. "
   "The Watson scripts require the student's own IBM Cloud credentials; they have been written against the ibm-watsonx-ai SDK but were not executed in this package, so screenshots of the live deployment and job run must be added in Appendix A.")

H("9. Dashboard")
Pp("The dashboard (dashboard/index.html, with department filter) contains: KPI tiles (headcount, attrition rate, retention rate, high-risk count), attrition by department, risk-category distribution, department-wise quarterly trend, demographics (age, gender, marital status), top drivers, model-performance table, top-10 high-risk employees and a what-if attrition predictor. The same KPIs are reproduced with live formulas in reports/HR_Attrition_Analytics.xlsx.")

H("10. Business recommendations and expected impact")
B("Cap and monitor overtime; review workloads of teams where overtime is chronic.")
B("Run a pay-equity / compensation review for the lowest income bands; extend stock-option or retention-bonus eligibility.")
B("Stay-interviews and career-path discussions for the High-risk list; manager training on work-life balance.")
B("Review promotion velocity (years since last promotion) and frequent-travel roles.")
Pp(f"Illustrative impact (assumptions, not measured): average leaver annual salary {annual:,.0f}; replacement cost assumed {REPL:.0%} of annual salary ≈ {cost_each:,.0f} per leaver; "
   f"the {len(hi)} High-risk current employees have an expected {exp_leave_hi:.0f} departures; if a targeted programme retains {SAVE:.0%} of them, the avoided cost is ≈ {saving:,.0f} per year (currency units of the dataset). Replace the assumptions with the organisation's own figures.")

H("11. Limitations and ethics")
B("Synthetic data: results demonstrate the approach only. The model reproduces the relationships built into the generator.")
B("Moderate predictive power (AUC ≈ 0.77): predictions are probabilistic and should support, not replace, human judgement.")
B("Fairness: gender, age and marital status are in the data; before real use, audit outcomes across groups and consider removing protected attributes. Never use scores for dismissal, promotion or pay decisions; follow data-protection law and employee transparency requirements.")
B("Correlation is not causation – e.g. overtime may be a marker of overloaded teams rather than the sole cause.")

H("12. Future enhancements")
B("Train on real HRIS data incl. exit-interview text; add survival analysis (time-to-exit).")
B("SHAP explanations per employee in the API response; fairness dashboard.")
B("Drift monitoring on Watson OpenScale / watsonx.governance; CI/CD for retraining.")
B("Hyper-parameter search and calibration; A/B test of retention interventions.")

H("Appendix A – Evidence to add (screenshots)")
for t in ["Watson Studio project and deployment space", "Model asset and online deployment page with endpoint URL", "Successful scoring call (score_endpoint.py output)", "Watson Studio Job schedule and a run log", "Dashboard screenshot", "git log --oneline output"]: B(t)
doc.save(ROOT / "reports" / "Final_Technical_Report.docx")

# ============================ PPTX ============================
prs = Presentation(); prs.slide_width = I(13.333); prs.slide_height = I(7.5)
BLUE = C(0x1F, 0x4E, 0x79); GREY = C(0x44, 0x54, 0x64)
def slide(title, bullets=None, img=None, img_w=5.6, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, I(1.1)); bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    tb = s.shapes.add_textbox(I(0.5), I(0.2), I(12.3), I(0.7)); p = tb.text_frame.paragraphs[0]; p.text = title
    p.font.size = P(30); p.font.bold = True; p.font.color.rgb = C(255, 255, 255); p.font.name = "Arial"
    if bullets:
        w = 6.6 if img else 12.3
        tb = s.shapes.add_textbox(I(0.6), I(1.5), I(w), I(5.5)); tf = tb.text_frame; tf.word_wrap = True
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = "• " + b; p.font.size = P(20); p.font.name = "Arial"
            p.font.color.rgb = GREY; p.space_after = P(10)
    if img: s.shapes.add_picture(str(FIG / img), I(7.4), I(1.5), width=I(img_w))
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

s = prs.slides.add_slide(prs.slide_layouts[6]); bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background()
tb = s.shapes.add_textbox(I(0.8), I(2.4), I(11.5), I(2.5)); tf = tb.text_frame; tf.word_wrap = True
tf.paragraphs[0].text = "Employee Attrition Analytics Platform"; tf.paragraphs[0].font.size = P(44); tf.paragraphs[0].font.bold = True; tf.paragraphs[0].font.color.rgb = C(255, 255, 255)
p = tf.add_paragraph(); p.text = "Executive presentation  |  Predict · Explain · Retain"; p.font.size = P(22); p.font.color.rgb = C(0xDD, 0xE8, 0xF3)
p = tf.add_paragraph(); p.text = "Presenter: ____________    Date: ____________"; p.font.size = P(16); p.font.color.rgb = C(0xDD, 0xE8, 0xF3)

slide("The business problem", [f"{rate:.1%} of employees in the data have left; each exit costs recruiting, onboarding and lost productivity",
      "HR reacts after the resignation – too late to act", "Goal: predict risk early, explain the drivers, target retention effort"],
      notes="Frame attrition as a cost and timing problem.")
slide("HR analytics workflow", ["Data → cleaning & feature pipeline", "Compare 7 models: classical ML, neural net, Naive Bayes, LDA/QDA",
      "Calibrate threshold and risk bands", "Deploy: REST API + IBM Watson Machine Learning", "Dashboard + weekly automated retraining (Watson Studio Job)"])
slide("Which model? Simpler won", [f"Best: {best['model']} – AUC {best['roc_auc']:.2f} (CV {best['cv_auc_mean']:.2f})",
      f"Neural network only {nn['roc_auc']:.2f}: too little data for its flexibility", "Naive Bayes limited by correlated features; QDA unstable on ~200 leavers",
      "Top 3 models are statistically close → choose the interpretable one"], img="model_comparison.png", img_w=5.6)
slide("Key insights: what drives attrition", [f"Overtime: {ot['Yes']:.0%} attrition vs {ot['No']:.0%} without", f"Leavers earn {inc['Yes']:,.0f}/mo vs {inc['No']:,.0f} for stayers",
      "Younger, single, no stock options, low work-life balance, frequent travel", f"Department barely matters ({dept.min():.0%}–{dept.max():.0%}) → target individuals, not departments"],
      img="feature_importance.png", img_w=5.6)
slide("Workforce risk today", [f"{risk.get('High',0)} High-risk, {risk.get('Medium',0)} Medium, {risk.get('Low',0)} Low (current employees)",
      f"Model catches {best['recall']:.0%} of leavers; {best['precision']:.0%} of flags are true leavers", "Use for supportive conversations – never for adverse decisions"],
      img="confusion_matrix.png", img_w=4.6)
slide("Deployment & dashboard", ["Scoring REST API (/predict, /predict_batch) – tested", "Watson ML online deployment + IAM-secured endpoint",
      "Watson Studio Job retrains weekly; redeploys only if the new model is not worse", "Interactive dashboard: KPIs, risk, demographics, trends, what-if scorer"])
slide("Business recommendations", ["Cap and monitor overtime", "Compensation review for lowest income bands; wider stock-option eligibility",
      "Stay-interviews for the High-risk list", "Review promotion speed and travel-heavy roles"])
slide("Expected organisational impact (illustrative)", [f"{len(hi)} High-risk employees → ~{exp_leave_hi:.0f} expected exits",
      f"Assume replacement cost = {REPL:.0%} of annual salary (≈{cost_each:,.0f}) and {SAVE:.0%} of at-risk staff retained",
      f"Avoided cost ≈ {saving:,.0f} per year", "Assumptions to be replaced with the organisation's real figures"])
slide("Future enhancements", ["Real HRIS data and exit-interview text analytics", "SHAP explanations per employee; fairness audit",
      "Survival analysis (time-to-exit)", "Drift monitoring and CI/CD for retraining", "A/B test retention interventions"])
slide("Thank you – questions?", ["Repository, report, API docs and dashboard are in the project package", "Note: demo data is synthetic – method, not findings, is the deliverable"])
prs.save(ROOT / "reports" / "Executive_Presentation.pptx")
print("ok", f"exp_leave_hi={exp_leave_hi:.1f} saving={saving:,.0f}")
