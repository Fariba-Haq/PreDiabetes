import sys, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'groups_def.py')).read())
rng=np.random.default_rng(0)
names=list(G); prof=names[0]
tiers={"T0 watch+profile":[prof],"T1 +one-time questionnaire (SES,health hx,lifestyle,waist,race)":[prof,"tape","race","life","hx","ses"],"T2 +diet":[prof,"tape","race","life","hx","ses","diet"],"T3 all":names}
cv=StratifiedKFold(5,shuffle=True,random_state=0)
X=df.values; idx={k:[df.columns.get_loc(c) for c in v] for k,v in G.items()}
def mask(Xm,keep):
    Xm=Xm.copy()
    for k in names:
        if k not in keep: Xm[:,idx[k]]=np.nan
    return Xm
out={t:{"masked":np.zeros(len(y)),"dedicated":np.zeros(len(y))} for t in tiers}
mk=lambda:HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=300,random_state=0)
for tr,te in cv.split(X,y):
    # masked training: replicate train 4x, each row keeps profile + random subset of other groups
    Xs=[];ys=[]
    for r in range(4):
        Xa=X[tr].copy()
        for k in names[1:]:
            drop=rng.random(len(tr))<0.5
            Xa[np.ix_(drop,idx[k])]=np.nan
        Xs.append(Xa);ys.append(y[tr])
    m=mk().fit(np.vstack(Xs),np.concatenate(ys))
    for t,keep in tiers.items():
        out[t]["masked"][te]=m.predict_proba(mask(X[te],keep))[:,1]
        cols=sum([idx[k] for k in keep],[])
        out[t]["dedicated"][te]=mk().fit(X[tr][:,cols],y[tr]).predict_proba(X[te][:,cols])[:,1]
for t in tiers:
    print(f"{t:70s} one-masked-model AUC={roc_auc_score(y,out[t]['masked']):.3f} | dedicated-model AUC={roc_auc_score(y,out[t]['dedicated']):.3f}")
