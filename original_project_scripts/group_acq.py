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
C=set(df.columns); pick=lambda p:[c for c in df.columns if any(c==x or c.startswith(x+"_") for x in p)]
G={
 "watch+profile (age,sex,ht,wt,BMI,activity)":pick(["RIDAGEYR","RIAGENDR","BMXHT","BMXWT","BMIcat","PAminWk"]),
 "tape: waist":pick(["BMXWAIST"]),
 "race/ethnicity":pick(["RaceEth"]),
 "lifestyle Qs (screen,smoking,limits)":pick(["ScreenTime","Smk5Days","HHSmk","HHSmkNum","PLimit"]),
 "health history (BP,chol,self-rated,asthma,Rx,visits)":pick(["hypten","HTChol","HealthCond","HUQ020","HUQ090","MCQ010","MCQ053","MCQ092","AgeAsthma","StillAsthma","Rx30Days","OvntPT","RoutineHCplace","TypeHCplace","TimesHCLastYr"]),
 "socioeconomic (income,edu,household,food insecurity,insurance,home)":pick(["DMDCITZN","DMDHRGND","CountBorn","NatAcc","EducGrp","HHRAge","HHREdu","HHSizCat","FamIncC","FamPIRCat","LangAcc","AccScore","FdInHH","FdInCH","FdInAD","FdStmp","WIC","Hager2Q","HOD050","HOQ065","HIns4","InSchool","Pesticide"]),
 "diet 24h food groups":pick(["GTot","GRefine","GWhole","VTot","VDrkGr","VRedOrTot","VRedOr","VTomato","VStarchTot","VStarchPot","VStarchOth","VOther","Legume","FTot","FCitMlB","FOther","DTot","DMilk","DYogurt","DCheese","PTot","Pmps","PMeat","PFrank","POrgan","PPoult","PFishLow","PFishHigh","PEgg","PSoy","PNut","Oils","SolidFat","AddSugars","Alcohol"]),
 "meal habits (meals out, school meals, milk)":pick(["MealsOut","SchBkfst","SchLunch","NwkLunch","NwkBkfast","Milk30Days","SchMeal","NwkMeals","MilkType"]),
}
used=sum(G.values(),[]); print("unassigned:",sorted(C-set(used)))
cv=StratifiedKFold(5,shuffle=True,random_state=0)
def auc(cols):
    m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.1))
    return roc_auc_score(y,cross_val_predict(m,df[cols].values,y,cv=cv,method="predict_proba")[:,1])
cur=G.pop("watch+profile (age,sex,ht,wt,BMI,activity)"); a0=auc(cur)
print(f"start  watch+profile  n={len(cur)}  AUC={a0:.3f}")
while G:
    res={k:auc(cur+v) for k,v in G.items()}
    k=max(res,key=res.get); cur+=G.pop(k)
    print(f"+ {k:70s} n={len(cur):3d} AUC={res[k]:.3f} (+{res[k]-a0:.3f})"); a0=res[k]
