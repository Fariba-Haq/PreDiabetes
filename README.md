# Paper 1 (E1): code with outputs

| Item | What it is |
|---|---|
| `paper1_E1.html` | Open this first: all code and outputs in a browser, nothing to install |
| `paper1_E1.ipynb` | The same notebook, already run. Works in Jupyter, Colab or Kaggle |
| `paper1_E1.py` | Plain-script version |
| `data/pond_youth.csv` | POND youth data, 15,149 teens, joined from the zip's train, val and test files |
| `results/` | Every output table, including per-teen predictions |
| `figures/` | Figures 1 to 4 (PNG and PDF) |
| `original_project_scripts/` | Scripts saved in the project on 28 Nov 2026, with their outputs. Only the helper path was changed |

## Run it
    pip install -r requirements.txt
    python paper1_E1.py          # about 2 minutes

Original scripts: `cd original_project_scripts`, then `python make_domain_files.py`, then for example `python bench_pond.py domain_files`.

## What is rebuilt
`paper1_E1` was rebuilt from the written methods because the original E1 files (`code/e1`, `code/e1_new`) were not available. `results/check_against_draft.csv` compares it with the Paper 1 draft.
- Same as the draft as printed: ADA rule, subgroups, temporal test, net benefit at 0.15.
- Small differences: results that use nested tuning, because the original inner-fold seeds are not recorded.
- Calibration slope of the three larger sets: 0.89 to 0.92 here, 0.94 in the draft.
- XGBoost settings and the stacked model are our own choices; the originals are not recorded.

## Not included
E2 (guideline rules, safety rules, 23 actions) and all Paper 2 code. They are in `predm_experiment_files.zip`.
