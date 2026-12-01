"""Excel workbook: data, predictions, live-formula HR KPIs, model comparison."""
import json
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import CellIsRule

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "hr_attrition.csv")
pr = pd.read_csv(ROOT / "data" / "predictions.csv")[["EmployeeNumber", "AttritionProbability", "RiskCategory"]]
df = df.merge(pr, on="EmployeeNumber")
m = json.loads((ROOT / "models" / "metrics.json").read_text())

F = "Arial"; HDR = PatternFill("solid", fgColor="1F4E79"); thin = Side(style="thin", color="BBBBBB")
def header(ws, row, ncols, start=1):
    for c in range(start, start + ncols):
        x = ws.cell(row, c); x.font = Font(name=F, bold=True, color="FFFFFF"); x.fill = HDR
        x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

wb = Workbook()
# ---------------- Data
ws = wb.active; ws.title = "Data"
cols = list(df.columns)
ws.append(cols); header(ws, 1, len(cols))
for r in df.fillna("").itertuples(index=False): ws.append(list(r))
for i, c in enumerate(cols, 1):
    ws.column_dimensions[get_column_letter(i)].width = max(11, min(24, len(c) + 3))
    for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
        for cell in row: cell.font = Font(name=F, size=10)
ws.freeze_panes = "C2"; ws.auto_filter.ref = ws.dimensions
n = len(df) + 1
L = {c: get_column_letter(i) for i, c in enumerate(cols, 1)}
rng = lambda c: f"Data!${L[c]}$2:${L[c]}${n}"

# ---------------- KPIs (all formulas)
k = wb.create_sheet("HR_KPIs")
k["A1"] = "HR KPI Summary – live formulas on the Data sheet"; k["A1"].font = Font(name=F, bold=True, size=14)
k["A3"], k["B3"] = "KPI", "Value"; header(k, 3, 2)
kp = [("Total employees (ever on roll)", f"=COUNTA({rng('EmployeeNumber')})", "#,##0"),
      ("Leavers (Attrition = Yes)", f'=COUNTIF({rng("Attrition")},"Yes")', "#,##0"),
      ("Current headcount", "=B4-B5", "#,##0"),
      ("Attrition rate", "=B5/B4", "0.0%"),
      ("Retention rate", "=1-B7", "0.0%"),
      ("Average monthly income – leavers", f'=AVERAGEIF({rng("Attrition")},"Yes",{rng("MonthlyIncome")})', "#,##0"),
      ("Average monthly income – stayers", f'=AVERAGEIF({rng("Attrition")},"No",{rng("MonthlyIncome")})', "#,##0"),
      ("Attrition rate – overtime workers", f'=COUNTIFS({rng("OverTime")},"Yes",{rng("Attrition")},"Yes")/COUNTIF({rng("OverTime")},"Yes")', "0.0%"),
      ("Attrition rate – no overtime", f'=COUNTIFS({rng("OverTime")},"No",{rng("Attrition")},"Yes")/COUNTIF({rng("OverTime")},"No")', "0.0%"),
      ("High-risk current employees", f'=COUNTIFS({rng("RiskCategory")},"High",{rng("Attrition")},"No")', "#,##0")]
for i, (a, f, nf) in enumerate(kp, 4):
    k.cell(i, 1, a).font = Font(name=F); c = k.cell(i, 2, f); c.number_format = nf; c.font = Font(name=F, bold=True)

r0 = 16; k.cell(r0 - 1, 1, "Attrition by department").font = Font(name=F, bold=True, size=12)
for j, h in enumerate(["Department", "Employees", "Leavers", "Attrition rate", "Retention rate", "Avg income"], 1): k.cell(r0, j, h)
header(k, r0, 6)
for i, d in enumerate(sorted(df.Department.unique()), r0 + 1):
    k.cell(i, 1, d)
    k.cell(i, 2, f"=COUNTIF({rng('Department')},A{i})")
    k.cell(i, 3, f'=COUNTIFS({rng("Department")},A{i},{rng("Attrition")},"Yes")')
    k.cell(i, 4, f"=C{i}/B{i}").number_format = "0.0%"
    k.cell(i, 5, f"=1-D{i}").number_format = "0.0%"
    k.cell(i, 6, f'=AVERAGEIF({rng("Department")},A{i},{rng("MonthlyIncome")})').number_format = "#,##0"
dept_end = r0 + df.Department.nunique()

r1 = dept_end + 3; k.cell(r1 - 1, 1, "Employee risk categories (current employees)").font = Font(name=F, bold=True, size=12)
for j, h in enumerate(["Risk category", "Employees", "Share"], 1): k.cell(r1, j, h)
header(k, r1, 3)
for i, rc in enumerate(["Low", "Medium", "High"], r1 + 1):
    k.cell(i, 1, rc); k.cell(i, 2, f'=COUNTIFS({rng("RiskCategory")},A{i},{rng("Attrition")},"No")')
    k.cell(i, 3, f"=B{i}/$B$6").number_format = "0.0%"
risk_end = r1 + 3

r2 = risk_end + 3; k.cell(r2 - 1, 1, "Workforce demographics").font = Font(name=F, bold=True, size=12)
for j, h in enumerate(["Segment", "Employees", "Leavers", "Attrition rate"], 1): k.cell(r2, j, h)
header(k, r2, 4); i = r2 + 1
for fld, vals in [("Gender", ["Male", "Female"]), ("MaritalStatus", ["Single", "Married", "Divorced"])]:
    for v in vals:
        k.cell(i, 1, v); k.cell(i, 2, f'=COUNTIF({rng(fld)},A{i})')
        k.cell(i, 3, f'=COUNTIFS({rng(fld)},A{i},{rng("Attrition")},"Yes")'); k.cell(i, 4, f"=C{i}/B{i}").number_format = "0.0%"; i += 1
for lo, hi in [(18, 25), (26, 35), (36, 45), (46, 55), (56, 70)]:
    k.cell(i, 1, f"Age {lo}-{hi}")
    k.cell(i, 2, f'=COUNTIFS({rng("Age")},">={lo}",{rng("Age")},"<={hi}")')
    k.cell(i, 3, f'=COUNTIFS({rng("Age")},">={lo}",{rng("Age")},"<={hi}",{rng("Attrition")},"Yes")')
    k.cell(i, 4, f"=C{i}/B{i}").number_format = "0.0%"; i += 1
demo_end = i - 1

# quarterly trend
r3 = demo_end + 3; k.cell(r3 - 1, 1, "Department-wise attrition trend – leavers per quarter").font = Font(name=F, bold=True, size=12)
depts = sorted(df.Department.unique()); quarters = sorted(q for q in df.ExitQuarter.dropna().unique() if q)
k.cell(r3, 1, "Quarter")
for j, d in enumerate(depts, 2): k.cell(r3, j, d)
header(k, r3, 1 + len(depts))
for i, q in enumerate(quarters, r3 + 1):
    k.cell(i, 1, q)
    for j, d in enumerate(depts, 2):
        k.cell(i, j, f'=COUNTIFS({rng("ExitQuarter")},$A{i},{rng("Department")},{get_column_letter(j)}${r3})')
trend_end = r3 + len(quarters)

for row in k.iter_rows(min_row=4, max_row=trend_end):
    for c in row:
        if c.font.name != F or not c.font.bold: c.font = Font(name=F, bold=c.font.bold, size=c.font.size or 11, color=c.font.color)
k.column_dimensions["A"].width = 38
for col in "BCDEFG": k.column_dimensions[col].width = 20
ch = BarChart(); ch.title = "Attrition rate by department"; ch.y_axis.number_format = "0%"
ch.add_data(Reference(k, min_col=4, min_row=r0, max_row=dept_end), titles_from_data=True)
ch.set_categories(Reference(k, min_col=1, min_row=r0 + 1, max_row=dept_end)); ch.height, ch.width = 7, 13
k.add_chart(ch, "H3")
lc = LineChart(); lc.title = "Leavers per quarter by department"
lc.add_data(Reference(k, min_col=2, max_col=1 + len(depts), min_row=r3, max_row=trend_end), titles_from_data=True)
lc.set_categories(Reference(k, min_col=1, min_row=r3 + 1, max_row=trend_end)); lc.height, lc.width = 7, 13
k.add_chart(lc, "H19")
bc = BarChart(); bc.title = "Current employees by risk category"
bc.add_data(Reference(k, min_col=2, min_row=r1, max_row=risk_end), titles_from_data=True)
bc.set_categories(Reference(k, min_col=1, min_row=r1 + 1, max_row=risk_end)); bc.height, bc.width = 7, 13; bc.legend = None
k.add_chart(bc, "H35")

# ---------------- Model comparison
mc = wb.create_sheet("Model_Comparison")
mc["A1"] = "Model comparison – 75/25 stratified hold-out + 5-fold CV"; mc["A1"].font = Font(name=F, bold=True, size=14)
hdr = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC (hold-out)", "CV AUC mean", "CV AUC std"]
for j, h in enumerate(hdr, 1): mc.cell(3, j, h)
header(mc, 3, len(hdr))
for i, r in enumerate(m["comparison"], 4):
    vals = [r["model"], r["threshold"], r["accuracy"], r["precision"], r["recall"], r["f1"], r["roc_auc"], r["cv_auc_mean"], r["cv_auc_std"]]
    for j, v in enumerate(vals, 1):
        c = mc.cell(i, j, v); c.font = Font(name=F, bold=(i == 4))
        if j > 1: c.number_format = "0.000"
e = 3 + len(m["comparison"])
mc.cell(e + 2, 1, "Best model (highest hold-out AUC)").font = Font(name=F, bold=True)
mc.cell(e + 2, 2, f"=INDEX(A4:A{e},MATCH(MAX(G4:G{e}),G4:G{e},0))").font = Font(name=F, bold=True)
mc.cell(e + 3, 1, "Note: models are close in AUC; differences of ~0.01 are within CV noise (std ≈ 0.035).").font = Font(name=F, italic=True)
mc.column_dimensions["A"].width = 34
for col in "BCDEFGHI": mc.column_dimensions[col].width = 16
bc2 = BarChart(); bc2.type = "bar"; bc2.title = "Hold-out ROC-AUC"; bc2.legend = None
bc2.add_data(Reference(mc, min_col=7, min_row=3, max_row=e), titles_from_data=True)
bc2.set_categories(Reference(mc, min_col=1, min_row=4, max_row=e)); bc2.height, bc2.width = 8, 16
mc.add_chart(bc2, f"A{e + 6}")
fr = e + 24; mc.cell(fr, 1, "Top drivers (permutation importance, ΔAUC)").font = Font(name=F, bold=True)
mc.cell(fr + 1, 1, "Feature"); mc.cell(fr + 1, 2, "ΔAUC"); header(mc, fr + 1, 2)
for i, (kf, v) in enumerate(m["top_features"].items(), fr + 2):
    mc.cell(i, 1, kf).font = Font(name=F); c = mc.cell(i, 2, v); c.number_format = "0.0000"; c.font = Font(name=F)

# ---------------- Bayesian
bs = wb.create_sheet("Bayesian_Analysis")
bs["A1"] = "Bayesian view of department attrition – Beta(1,1) prior, Beta-Binomial posterior"; bs["A1"].font = Font(name=F, bold=True, size=13)
for j, h in enumerate(["Department", "Employees (n)", "Leavers (k)", "Posterior α = 1+k", "Posterior β = 1+n−k", "Posterior mean", "95% CI low", "95% CI high"], 1): bs.cell(3, j, h)
header(bs, 3, 8)
for i, r in enumerate(m["bayesian_department_rates"], 4):
    bs.cell(i, 1, r["department"]); bs.cell(i, 2, r["n"]); bs.cell(i, 3, r["leavers"])
    bs.cell(i, 4, f"=1+C{i}"); bs.cell(i, 5, f"=1+B{i}-C{i}"); bs.cell(i, 6, f"=D{i}/(D{i}+E{i})")
    bs.cell(i, 7, f"=BETAINV(0.025,D{i},E{i})"); bs.cell(i, 8, f"=BETAINV(0.975,D{i},E{i})")
    for col in (6, 7, 8): bs.cell(i, col).number_format = "0.0%"
bt = m["bayes_theorem_example"]; bs["A9"] = "Bayes' theorem worked example: P(Leave | Overtime)"; bs["A9"].font = Font(name=F, bold=True)
rows = [("P(Leave) – prior", bt["prior_leave"]), ("P(Overtime | Leave) – likelihood", bt["p_overtime_given_leave"]), ("P(Overtime) – evidence", bt["p_overtime"])]
for i, (a, v) in enumerate(rows, 10): bs.cell(i, 1, a); bs.cell(i, 2, v).number_format = "0.0%"
bs["A13"] = "P(Leave | Overtime) – posterior"; bs["B13"] = "=B11*B10/B12"; bs["B13"].number_format = "0.0%"; bs["B13"].font = Font(name=F, bold=True)
bs["A15"] = "Interpretation: overtime raises attrition probability from the base rate to the posterior above."
for row in bs.iter_rows(min_row=4, max_row=15):
    for c in row:
        if c.font.name != F: c.font = Font(name=F, bold=c.font.bold)
bs.column_dimensions["A"].width = 40
for col in "BCDEFGH": bs.column_dimensions[col].width = 18

# ---------------- Read me
rd = wb.create_sheet("README", 0)
for i, t in enumerate(["Employee Attrition Analytics Platform – workbook", "",
    "Data: synthetic 1,470-row dataset in the IBM HR-Analytics schema (seed 42) – replace with real data for real conclusions.",
    "Data sheet: employees + out-of-fold attrition probability and risk category from the best model (Linear Discriminant Analysis).",
    "HR_KPIs: every figure is a live formula on the Data sheet (retention, attrition, department, demographic, risk, quarterly trends).",
    "Model_Comparison: logistic regression, random forest, gradient boosting, neural network (MLP), naive Bayes, LDA, QDA.",
    "Bayesian_Analysis: Beta-Binomial credible intervals and a Bayes' theorem example (formulas).",
    "Recalculate (F9) if values appear blank in a viewer that does not calculate formulas."], 1):
    rd.cell(i, 1, t).font = Font(name=F, bold=(i == 1), size=14 if i == 1 else 11)
rd.column_dimensions["A"].width = 130

# risk colouring on data sheet
rc = L["RiskCategory"]
for txt, colr in [("High", "F8CBAD"), ("Medium", "FFE699"), ("Low", "C6E0B4")]:
    ws.conditional_formatting.add(f"{rc}2:{rc}{n}", CellIsRule(operator="equal", formula=[f'"{txt}"'], fill=PatternFill("solid", bgColor=colr)))
out = ROOT / "reports" / "HR_Attrition_Analytics.xlsx"; wb.save(out); print(out)
