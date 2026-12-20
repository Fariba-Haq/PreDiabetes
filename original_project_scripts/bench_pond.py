import sys, numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'groups_def.py')).read())
sets={"all 108":list(df.columns),"6 watch+profile":G["prof"],"T1 (no diet)":G["prof"]+G["tape"]+G["race"]+G["life"]+G["hx"]+G["ses"]}
rk=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=0)
for n,c in sets.items():
    X=df[c].values; a=[];b=[]
    for tr,te in rk.split(X,y):
        m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.1,class_weight="balanced")).fit(X[tr],y[tr])
        p=m.predict_proba(X[te])[:,1]; a.append(roc_auc_score(y[te],p)); b.append(balanced_accuracy_score(y[te],p>0.5))
    print(f"{n:18s} n={len(c):3d} AUROC {np.mean(a):.3f}±{np.std(a):.3f}  BA {np.mean(b):.3f}")
