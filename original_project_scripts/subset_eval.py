import sys, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
D=sys.argv[1]
def load(s):
    parts=[pd.read_csv(f"{D}/{n}_{s}.csv",index_col=0) for n in ["Sociodemographic","Health status","Diet","Other lifestyle behaviors","outcomes_label"]]
    return pd.concat(parts,axis=1)
df=pd.concat([load("9916"),load("1618")]); df=df[df.preDM2.notna()]
y=df.pop("preDM2").values
print("rows",len(df),"cols",df.shape[1],"prev",y.mean().round(3))
diet=[c for c in pd.read_csv(f"{D}/Diet_9916.csv",index_col=0).columns if not c.startswith(("Sch","Nwk","Milk30","MilkType","MealsOut"))]
sets={
 "A_wearable_profile (age,sex,ht,wt,BMI,activity)":["RIDAGEYR","RIAGENDR","BMXHT","BMXWT","BMIcat","PAminWk"],
 "B_A+waist+screen":["RIDAGEYR","RIAGENDR","BMXHT","BMXWT","BMIcat","PAminWk","BMXWAIST","ScreenTime"],
 "C_B+onboarding_qs (smoking,BP,chol,health,limits)":["RIDAGEYR","RIAGENDR","BMXHT","BMXWT","BMIcat","PAminWk","BMXWAIST","ScreenTime","Smk5Days","HHSmk","hypten","HTChol","HealthCond","PLimit"],
}
sets["D_C+food_log_groups"]=sets["C_B+onboarding_qs (smoking,BP,chol,health,limits)"]+diet+["MealsOut"]
sets["E_all_features"]=list(df.columns)
cv=StratifiedKFold(5,shuffle=True,random_state=0)
for name,cols in sets.items():
    X=df[cols].values
    r=[]
    for m in [make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.1)),HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=200,random_state=0)]:
        p=cross_val_predict(m,X,y,cv=cv,method="predict_proba")[:,1]
        r.append((roc_auc_score(y,p),average_precision_score(y,p)))
    print(f"{name:55s} n={len(cols):3d}  LR roc={r[0][0]:.3f} pr={r[0][1]:.3f} | GBM roc={r[1][0]:.3f} pr={r[1][1]:.3f}")
