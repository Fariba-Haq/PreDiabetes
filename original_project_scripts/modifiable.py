import sys, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
D=sys.argv[1]
def load(s):
    return pd.concat([pd.read_csv(f"{D}/{n}_{s}.csv",index_col=0) for n in ["Sociodemographic","Health status","Diet","Other lifestyle behaviors","outcomes_label"]],axis=1)
df=pd.concat([load("9916"),load("1618")]); y=df.pop("preDM2").values
cv=StratifiedKFold(5,shuffle=True,random_state=0)
def auc(cols):
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.1))
    return roc_auc_score(y,cross_val_predict(m,df[cols].values,y,cv=cv,method="predict_proba")[:,1])
fixed=["RIDAGEYR","RIAGENDR","BMXHT","RaceEth_0","RaceEth_1","RaceEth_2","RaceEth_3"]
body=["BMXWT","BMIcat","BMXWAIST"]
behav=["PAminWk","ScreenTime","Smk5Days","MealsOut","GRefine","GWhole","VTot","FTot","AddSugars","SolidFat","PTot","DTot","Legume","PNut"]
print("non-modifiable only (age,sex,height,race):",round(auc(fixed),3))
print("+ body size (weight,BMI,waist):",round(auc(fixed+body),3))
print("+ modifiable behaviours (activity,screen,smoking,diet):",round(auc(fixed+body+behav),3))
print("behaviours alone:",round(auc(behav),3))
m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.1)).fit(df[fixed+body+behav].values,y)
co=pd.Series(m[-1].coef_[0],index=fixed+body+behav)
print("\nOdds ratio per 1 SD (adjusted LR):"); print(np.exp(co).round(3).sort_values().to_string())
print("\nunique PAminWk values:",df.PAminWk.nunique(), " ScreenTime:",df.ScreenTime.nunique(), " BMIcat:",sorted(df.BMIcat.round(2).unique())[:8])
