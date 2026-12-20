# Plain-script version of paper1_E1.ipynb. Run: python paper1_E1.py
import matplotlib; matplotlib.use("Agg")

# # Paper 1 (E1): adolescent prediabetes screening
# All code for the experiments in the Paper 1 draft, with outputs. Run the cells from top to bottom.
#
# **Data:** `data/pond_youth.csv`, the public POND set (NHANES 1999-2018, ages 12-19, N = 15,149). It is the train, val and test files of `prediabetic_prediction.zip` joined back together.
#
# **Note:** this is a rebuild from the methods in the process log, results document and draft. The original E1 scripts were not available when it was written. Section 10 compares every number with the draft.
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
RES, FIG = Path("results"), Path("figures"); RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
pd.set_option("display.width", 160)
def save(df, name, **k): df.to_csv(RES / name, **k); return df

# ## 1. Load the data and recover the survey cycle
# NHANES participant numbers (SEQN) run in fixed ranges per cycle, so SEQN gives the cycle.
d = pd.read_csv("data/pond_youth.csv")
y = d["preDM2"].to_numpy().astype(int)
X = d.drop(columns=["SEQN", "grp", "preDM2"])
starts = [1, 9966, 21005, 31128, 41475, 51624, 62161, 73557, 83732, 93703]
names = ["1999-00","2001-02","2003-04","2005-06","2007-08","2009-10","2011-12","2013-14","2015-16","2017-18"]
cyc = np.searchsorted(starts, d["SEQN"], side="right") - 1
print(f"N = {len(d):,} | with label = {y.sum():,} ({y.mean():.1%}) | inputs = {X.shape[1]} | missing = {int(X.isna().sum().sum())} | duplicate SEQN = {d.SEQN.duplicated().sum()}")
def wilson(k, n, z=1.96):
    p = k/n; c = (p + z*z/(2*n))/(1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n); return c-h, c+h
prev = pd.DataFrame([dict(cycle=names[c], n=(cyc==c).sum(), prevalence=y[cyc==c].mean(),
        ci_low=wilson(y[cyc==c].sum(), (cyc==c).sum())[0], ci_high=wilson(y[cyc==c].sum(), (cyc==c).sum())[1]) for c in range(10)])
print(save(prev, "prevalence_by_cycle.csv", index=False).round(3))

# ## 2. Feature sets
# Four sets: all inputs, no race, transportable (no race and no US-only items), and a 6-item minimal profile.
RACE = [c for c in X if c.startswith("RaceEth")]
US_ONLY = ["DMDCITZN", "CountBorn", "LangAcc", "NatAcc", "AccScore", "FdStmp", "WIC", "HIns4"]
SETS = {"All": list(X),
        "No race": [c for c in X if c not in RACE],
        "Transportable": [c for c in X if c not in RACE + US_ONLY],
        "Minimal profile": ["RIDAGEYR", "RIAGENDR", "BMXHT", "BMXWT", "BMIcat", "PAminWk"]}
print({k: len(v) for k, v in SETS.items()})

# ## 3. ADA-style rule
# Refer if overweight or obese (`BMIcat` >= 2) **and** at least one of: not non-Hispanic White (`RaceEth_1` = non-Hispanic White), hypertension, high cholesterol. Family history and maternal diabetes are not in POND.
rule = ((X.BMIcat >= 2) & ((X.RaceEth_1 == 0) | (X.hypten == 1) | (X.HTChol == 1))).to_numpy()
print(f"refers {rule.mean():.1%} | sensitivity {rule[y==1].mean():.3f} | PPV {y[rule].mean():.3f} | AUROC {roc_auc_score(y, rule):.3f}")

# ## 4. Main model: L2 logistic regression with nested tuning (Table I)
# `cal_slope` is the mean of the three per-repeat slopes; `slope_avg_pred` is the slope of the repeat-averaged predictions. Inner folds must be shuffled, because the rows are in survey-year order.
#
# Outer loop: stratified 5-fold, 3 repeats. Inner loop: 5-fold, picks C by log loss. No class weights.
GRID, REPEATS = [0.003, 0.01, 0.03, 0.1, 0.3], 3
def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
def nested(cols):
    A = X[cols].to_numpy(float); P = np.zeros((REPEATS, len(y))); aucs, Cs = [], []
    for r in range(REPEATS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(A, y):
            inner = list(StratifiedKFold(5, shuffle=True, random_state=0).split(A[tr], y[tr]))
            loss = [np.mean([log_loss(y[tr][b], lr(C).fit(A[tr][a], y[tr][a]).predict_proba(A[tr][b])[:, 1]) for a, b in inner]) for C in GRID]
            C = GRID[int(np.argmin(loss))]; Cs.append(C)
            P[r, te] = lr(C).fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]; aucs.append(roc_auc_score(y[te], P[r, te]))
    return P, aucs, Cs
def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def slope(y, p): return LogisticRegression(C=1e9, max_iter=1000).fit(logit(p).reshape(-1, 1), y).coef_[0, 0]
def oe(y, p): return y.mean()/p.mean()
OOF, rows = {}, []
for k, cols in SETS.items():
    t = time.time(); P, a, Cs = nested(cols); OOF[k] = P.mean(0)
    rows.append(dict(feature_set=k, inputs=len(cols), AUROC=np.mean(a), SD=np.std(a), cal_slope=np.mean([slope(y, p) for p in P]),
                     slope_avg_pred=slope(y, P.mean(0)), OE=np.mean([oe(y, p) for p in P]), C_chosen=", ".join(f"{c}x{Cs.count(c)}" for c in GRID if c in Cs)))
    print(f"{k}: {time.time()-t:.0f} s")
table1 = save(pd.DataFrame(rows), "table1_performance.csv", index=False)
save(pd.DataFrame({"SEQN": d.SEQN, "label": y, "ada_rule": rule.astype(int), **OOF}), "oof_predictions.csv", index=False)
print(table1.round(3))

# ## 5. Benchmark against other learners (one repeat, 5 folds)
# The stacked model is our own re-implementation of the idea behind POND's Ensemble Integration: LR, GBM and naive Bayes per domain, then a logistic stacker on out-of-fold predictions. XGBoost settings were not recorded in the log, so those here are our choice.
diet = ["GTot","GRefine","GWhole","VTot","VDrkGr","VRedOrTot","VRedOr","VTomato","VStarchTot","VStarchPot","VStarchOth","VOther","Legume","FTot","FCitMlB","FOther","DTot","DMilk","DYogurt","DCheese","PTot","Pmps","PMeat","PFrank","POrgan","PPoult","PFishLow","PFishHigh","PEgg","PSoy","PNut","Oils","SolidFat","AddSugars","Alcohol",
        "MealsOut","NwkLunch","NwkBkfast","Milk30Days","SchMeal","NwkMeals","MilkType"] + [c for c in X if c.startswith(("SchBkfst","SchLunch"))]
health = ["BMXWT","BMXHT","BMXWAIST","BMIcat","HTChol","hypten","HUQ090","HealthCond","MCQ010","MCQ053","MCQ092","AgeAsthma","StillAsthma","Rx30Days","PLimit"] + [c for c in X if c.startswith("HUQ020")]
life = ["PAminWk","ScreenTime","HHSmkNum","HHSmk","Smk5Days"]
socio = [c for c in X if c not in diet + health + life]
DOM = [socio, health, diet, life]; print("domain sizes", [len(v) for v in DOM])
gbm = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
xgb = lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=2,
                            scale_pos_weight=(y == 0).sum()/y.sum())
XA = X.to_numpy(float); folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(XA, y))
bench = {k: np.zeros(len(y)) for k in ["Logistic regression", "XGBoost", "HistGBM", "Stacked four-domain"]}
for tr, te in folds:
    bench["Logistic regression"][te] = lr(0.1).fit(XA[tr], y[tr]).predict_proba(XA[te])[:, 1]
    bench["XGBoost"][te] = xgb().fit(XA[tr], y[tr]).predict_proba(XA[te])[:, 1]
    bench["HistGBM"][te] = gbm().fit(XA[tr], y[tr]).predict_proba(XA[te])[:, 1]
    Ztr, Zte = [], []
    for cols in DOM:
        D = X[cols].to_numpy(float)
        for mk in (lambda: lr(0.1), gbm, lambda: make_pipeline(StandardScaler(), GaussianNB())):
            Ztr.append(logit(cross_val_predict(mk(), D[tr], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]))
            Zte.append(logit(mk().fit(D[tr], y[tr]).predict_proba(D[te])[:, 1]))
    bench["Stacked four-domain"][te] = lr(0.1).fit(np.c_[tuple(Ztr)], y[tr]).predict_proba(np.c_[tuple(Zte)])[:, 1]
bm = [dict(model=k, AUROC=np.mean([roc_auc_score(y[te], p[te]) for _, te in folds]), SD=np.std([roc_auc_score(y[te], p[te]) for _, te in folds])) for k, p in bench.items()]
bm.append(dict(model="ADA-style rule", AUROC=roc_auc_score(y, rule)))
benchmark = save(pd.DataFrame(bm), "benchmark_learners.csv", index=False); print(benchmark.round(3))

# ## 6. Equal-workload comparison (Table II)
# Each model refers exactly as many teens as the rule. Among teens with the label, we count those found by one method only and use an exact McNemar test.
K = int(rule.sum()); pos = y == 1
rows = [dict(strategy="ADA-style rule", sensitivity=rule[pos].mean(), PPV=y[rule].mean())]
for k, p in OOF.items():
    g = np.zeros(len(y), bool); g[np.argsort(-p, kind="stable")[:K]] = True
    b, c = int((g & ~rule & pos).sum()), int((rule & ~g & pos).sum())
    rows.append(dict(strategy=k, sensitivity=g[pos].mean(), PPV=y[g].mean(), only_model=b, only_rule=c, mcnemar_p=stats.binomtest(b, b+c, 0.5).pvalue))
table2 = save(pd.DataFrame(rows), "table2_equal_workload.csv", index=False)
print(f"each strategy refers {K:,} teens ({K/len(y):.1%})")
print(table2.round(3))

# ## 7. Decision curve analysis
# Net benefit = TP/n - FP/n x t/(1-t), for risk thresholds t from 0.05 to 0.40.
T = np.round(np.arange(0.05, 0.401, 0.01), 2)
def nb(sel, t): return (sel & pos).mean() - (sel & ~pos).mean()*t/(1-t)
dca = pd.DataFrame({"threshold": T, "Test all": [nb(np.ones(len(y), bool), t) for t in T], "Test none": 0.0, "ADA-style rule": [nb(rule, t) for t in T],
                    **{k: [nb(p >= t, t) for t in T] for k, p in OOF.items()}})
save(dca, "decision_curve.csv", index=False)
mid = dca[(dca.threshold >= .10) & (dca.threshold <= .30)]
best_other = mid[["Test all", "Test none", "ADA-style rule"]].max(axis=1)
for k in OOF: print(f"{k}: above rule, test-all and test-none at every threshold 0.10-0.30 -> {bool((mid[k] > best_other).all())}")
print(dca[dca.threshold.isin([.10, .15, .20, .25, .30])].round(3))

# ## 8. Subgroups
# Out-of-fold predictions from the all-feature model (C = 0.1, one repeat), with DeLong 95% intervals.
def delong(y, p):
    a, b = p[y == 1], p[y == 0]; m, n = len(a), len(b)
    r, ra, rb = stats.rankdata(np.r_[a, b]), stats.rankdata(a), stats.rankdata(b)
    auc = (r[:m].sum() - m*(m+1)/2)/(m*n)
    v = np.var((r[:m]-ra)/n, ddof=1)/m + np.var(1-(r[m:]-rb)/m, ddof=1)/n
    return auc, auc-1.96*np.sqrt(v), auc+1.96*np.sqrt(v)
p1 = bench["Logistic regression"]
age = d.RIDAGEYR.rank(method="dense").astype(int) + 11
groups = {"Female": X.RIAGENDR == 2, "Male": X.RIAGENDR == 1, "Hispanic": X.RaceEth_0 == 1, "Non-Hispanic Black": X.RaceEth_2 == 1,
          "Non-Hispanic White": X.RaceEth_1 == 1, "Other": X.RaceEth_3 == 1, "Age 12-15": age <= 15, "Age 16-19": age >= 16}
rows = []
for k, g in groups.items():
    g = g.to_numpy(); a, lo, hi = delong(y[g], p1[g]); rows.append(dict(group=k, n=g.sum(), label_rate=y[g].mean(), AUROC=a, ci_low=lo, ci_high=hi, OE=oe(y[g], p1[g])))
subgroups = save(pd.DataFrame(rows), "subgroups.csv", index=False); print(subgroups.round(3))

# ## 9. Change over time
# Train on 1999-2014, test on 2015-2018 (C = 0.1).
#
# **Reading O/E:** 1.39 means observed cases were 39% higher than predicted. The model therefore under-predicted risk by 1 - 1/1.39 = 28%, not 39%.
print(f"survey cycle alone predicts the label: AUROC {roc_auc_score(y, cyc):.3f}")
tr, te = cyc <= 7, cyc >= 8; rows = []
for k in ["All", "Minimal profile"]:
    p = lr(0.1).fit(X.loc[tr, SETS[k]], y[tr]).predict_proba(X.loc[te, SETS[k]])[:, 1]; a, lo, hi = delong(y[te], p)
    rows.append(dict(feature_set=k, n_test=te.sum(), label_rate=y[te].mean(), AUROC=a, ci_low=lo, ci_high=hi, OE=oe(y[te], p), cal_slope=slope(y[te], p), under_prediction=1 - 1/oe(y[te], p)))
temporal = save(pd.DataFrame(rows), "temporal_validation.csv", index=False); print(temporal.round(3))

# ## Figures 1 to 4
COL = {"All": "#257de0", "No race": "#f47230", "Transportable": "#00b894", "Minimal profile": "#f2a600"}
STY = {"All": "-", "No race": "--", "Transportable": ":", "Minimal profile": "-"}
INK, MUT = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False})
def out(f, n): f.tight_layout(); f.savefig(FIG/f"{n}.png", dpi=300); f.savefig(FIG/f"{n}.pdf"); plt.show()

f, ax = plt.subplots(figsize=(4.6, 4.2))
for k, p in OOF.items():
    a, b, _ = roc_curve(y, p); ax.plot(a, b, STY[k], color=COL[k], lw=2, label=f"{k} ({roc_auc_score(y, p):.3f})")
ax.plot([0, 1], [0, 1], color="#898781", lw=1); ax.plot(rule[~pos].mean(), rule[pos].mean(), "s", color=INK, ms=8, label="ADA-style rule")
ax.set(xlabel="1 - specificity", ylabel="Sensitivity", title="Fig. 1. ROC curves"); ax.legend(fontsize=8, loc="lower right"); out(f, "fig1_roc")

f, ax = plt.subplots(figsize=(4.6, 4.2))
for k, mk in [("All", "o"), ("Minimal profile", "D")]:
    q = pd.qcut(OOF[k], 10, labels=False, duplicates="drop"); g = pd.DataFrame(dict(p=OOF[k], y=y, q=q)).groupby("q").mean(); ax.plot(g.p, g.y, marker=mk, ms=6, color=COL[k], lw=2, label=k)
ax.plot([0, .4], [0, .4], "--", color="#898781", lw=1, label="Perfect"); ax.set(xlabel="Predicted risk (decile mean)", ylabel="Observed rate", title="Fig. 2. Calibration"); ax.legend(); out(f, "fig2_calibration")

f, ax = plt.subplots(figsize=(5.4, 4))
for k in OOF: ax.plot(T, dca[k], STY[k], color=COL[k], lw=2, label=k)
ax.plot(T, dca["ADA-style rule"], color=INK, lw=2, label="ADA-style rule"); ax.plot(T, dca["Test all"], color="#898781", lw=1.5, label="Test everyone"); ax.axhline(0, color="#898781", lw=1.5, ls="--", label="Test no one")
ax.set(ylim=(-.05, .1), xlabel="Risk threshold", ylabel="Net benefit", title="Fig. 3. Decision curves"); ax.legend(fontsize=8); out(f, "fig3_decision_curve")

f, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, m, t in zip(axs, ["sensitivity", "PPV"], ["Sensitivity", "PPV"]):
    v = table2[m].to_numpy()[::-1]; n = table2.strategy.to_list()[::-1]
    ax.barh(n, v, height=.6, color=["#257de0" if s != "ADA-style rule" else "#898781" for s in n]); ax.grid(axis="y", visible=False); ax.set(title=t, xlim=(0, v.max()*1.18))
    for i, x in enumerate(v): ax.text(x + v.max()*.015, i, f"{x:.3f}", va="center", color=INK, fontsize=8)
f.suptitle(f"Fig. 4. Every strategy refers {K/len(y):.1%} of teens", fontsize=10); out(f, "fig4_equal_workload")

# ## 10. Check against the Paper 1 draft
# Recomputed values next to the numbers printed in the draft.
t1, t2, sg, tp, bk = table1.set_index("feature_set"), table2.set_index("strategy"), subgroups.set_index("group"), temporal.set_index("feature_set"), benchmark.set_index("model")
C = []
def chk(item, mine, draft, dec=3): C.append(dict(item=item, recomputed=round(float(mine), dec), draft=draft, difference=round(round(float(mine), dec) - draft, dec)))
for k, a, sd, s in [("All",.678,.014,.94),("No race",.677,.014,.94),("Transportable",.675,.013,.94),("Minimal profile",.639,.008,1.00)]:
    chk(f"AUROC, {k}", t1.AUROC[k], a); chk(f"SD, {k}", t1.SD[k], sd); chk(f"Calibration slope, {k}", t1.cal_slope[k], s, 2); chk(f"Slope of averaged predictions, {k}", t1.slope_avg_pred[k], s, 2); chk(f"O/E, {k}", t1.OE[k], 1.00, 2)
chk("Rule: share referred", rule.mean(), .353)
for k, s, v, b, c in [("ADA-style rule",.470,.177,None,None),("All",.569,.214,438,239),("No race",.575,.216,442,232),("Transportable",.571,.215,441,239),("Minimal profile",.501,.189,323,260)]:
    chk(f"Sensitivity, {k}", t2.sensitivity[k], s); chk(f"PPV, {k}", t2.PPV[k], v)
    if b: chk(f"Found only by model, {k}", t2.only_model[k], b, 0); chk(f"Found only by rule, {k}", t2.only_rule[k], c, 0)
n15 = dca.set_index("threshold").loc[.15]
for k, v in [("All",.027),("Minimal profile",.017),("ADA-style rule",.011),("Test all",-.020)]: chk(f"Net benefit at 0.15, {k}", n15[k], v)
for k, v in [("Female",.671),("Male",.641),("Hispanic",.678),("Non-Hispanic Black",.688),("Non-Hispanic White",.657),("Other",.658),("Age 12-15",.680),("Age 16-19",.676)]: chk(f"AUROC, {k}", sg.AUROC[k], v)
for k, a, o in [("All",.621,1.39),("Minimal profile",.614,1.81)]: chk(f"2015-18 AUROC, {k}", tp.AUROC[k], a); chk(f"2015-18 O/E, {k}", tp.OE[k], o, 2)
chk("2015-18 calibration slope, All", tp.cal_slope["All"], .62, 2)
for k, v in [("Logistic regression",.679),("XGBoost",.670),("HistGBM",.669),("Stacked four-domain",.679),("ADA-style rule",.568)]: chk(f"Benchmark AUROC, {k}", bk.AUROC[k], v)
check = save(pd.DataFrame(C), "check_against_draft.csv", index=False)
print(f"{(check.difference == 0).sum()} of {len(check)} values match the draft exactly as printed")
pd.set_option("display.max_rows", 100); print(check)
