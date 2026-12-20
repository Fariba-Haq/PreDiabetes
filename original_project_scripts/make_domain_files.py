"""Split data/pond_youth.csv into the per-domain files that the original scripts read.
Run from this folder: python make_domain_files.py"""
import os, pandas as pd
d = pd.read_csv("../data/pond_youth.csv").set_index("SEQN"); os.makedirs("domain_files", exist_ok=True)
X = list(d.columns.drop(["grp", "preDM2"]))
a, b, c = X.index("BMXWT"), X.index("PAminWk"), X.index("RIAGENDR")
dom = {"Diet": X[:a], "Health status": X[a:b], "Other lifestyle behaviors": X[b:c], "Sociodemographic": X[c:], "outcomes_label": ["preDM2"]}
for g in (9916, 1618):
    for n, cols in dom.items(): d.loc[d.grp == g, cols].to_csv(f"domain_files/{n}_{g}.csv")
print({k: len(v) for k, v in dom.items()})
