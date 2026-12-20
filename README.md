# Prediabetes screening in US adolescents: logistic regression vs. a guideline-style rule

Code, data and results for the paper *"Equal-Workload Comparison of Logistic Regression and a Guideline-Style Rule for Prediabetes Screening in US Adolescents"*.

The study compares logistic regression with a rule adapted from the American Diabetes Association (ADA) screening criteria, in 15,149 adolescents aged 12–19 years (NHANES 1999–2018). Each model refers the **same number** of adolescents as the rule, so the comparison is fair.

![Study pipeline](figures/paper/architecture_readable.png)

## Main results

| Strategy | Inputs | AUROC | Sensitivity | PPV |
|---|---|---|---|---|
| All | 108 | 0.677 | 57.3% | 21.5% |
| No race | 104 | 0.676 | 57.4% | 21.6% |
| Transportable | 96 | 0.674 | 56.8% | 21.3% |
| Minimal profile | 6 | 0.639 | 50.0% | 18.8% |
| ADA-style rule | – | 0.568 | 47.0% | 17.7% |

Sensitivity and PPV are measured at 5,346 referrals for every strategy. When trained on 1999–2014 and tested on 2015–2018, the AUROC of the *All* model fell to 0.621 and risk was under-predicted.

## Run it

Tested with Python 3.13 on Linux, CPU only.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python paper1_E1.py              # main analysis, about 2–3 minutes
python ablation_figure.py        # stepwise ablation
```

Run both scripts from the repository root. Random seeds are fixed, and a clean install with these package versions gave the same result tables.

To read the code and outputs without installing anything, download `paper1_E1.html` and open it in a browser.

## Files

| Path | Contents |
|---|---|
| `paper1_E1.ipynb`, `.py`, `.html` | Main analysis as a notebook, a script and a web page |
| `ablation_figure.py` | Stepwise ablation: feature groups added one at a time |
| `data/pond_youth.csv` | Analysis data, one row per adolescent |
| `results/` | All result tables and the predicted risk for each survey participant |
| `figures/` | Plots made by the scripts |
| `figures/paper/` | Final figures used in the paper |
| `original_project_scripts/` | Earlier exploratory scripts and their outputs |

### Where each paper result comes from

| Paper result | File |
|---|---|
| AUROC and calibration | `results/table1_performance.csv` |
| Equal-workload comparison | `results/table2_equal_workload.csv` |
| Decision curves | `results/decision_curve.csv` |
| Stepwise ablation | `results/ablation_groups.csv` |
| Other learners | `results/benchmark_learners.csv` |
| Subgroups | `results/subgroups.csv` |
| Temporal validation | `results/temporal_validation.csv` |

## Data

`data/pond_youth.csv` is built from the POND youth dataset by McDonough and Li, which is based on the public NHANES survey.

- Source: <https://doi.org/10.5281/zenodo.10531245>, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Change made here: the separate data files were joined into one table
- Paper: C. McDonough *et al.*, *JMIR Public Health Surveill.*, vol. 10, e53330, 2024. <https://doi.org/10.2196/53330>

| Column | Meaning |
|---|---|
| `SEQN` | NHANES participant number (public, not a name) |
| `preDM2` | Outcome: 1 if fasting glucose ≥ 100 mg/dL or HbA1c ≥ 5.7% |
| `grp` | Code of the source file the row came from (9916 or 1618). Not used as an input or to define survey years |
| Other 108 columns | Model inputs; continuous inputs are already standardized |

## Notes and limits

- The analysis code was rebuilt from the written methods because the first version was not available. The paper reports the numbers produced by **this** code. `results/check_against_draft.csv` compares them with an earlier draft and is kept only as a record.
- XGBoost, histogram gradient boosting and the stacked model use fixed settings and were not tuned.
- Survey weights are not applied, so results describe this sample, not all US adolescents.
- The models have not been validated outside NHANES. **This is research code, not a medical device. Do not use it to diagnose or treat anyone.**

## Citation

The paper is under review. Citation details will be added after the decision.
