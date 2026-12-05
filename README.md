# NeuroStat 1.0 — Clinical Research Studio

**Public research preview | Synthetic data only | Not for clinical decisions**

NeuroStat is an AI-assisted Python and Streamlit research software project. Explore clinical biostatistics and study design on a fictional 160-record hydrocephalus dataset. No real patient data or upload controls are included in this public build.

## Features
- Cohort filtering, variable labels, missingness summaries and comparative Table 1
- Binary logistic regression, effect sizes, forest plots and experimental continuous-predictor imputation
- Logistic regression, random forest and gradient boosting prediction; internal cross-validation, ROC, precision-recall and calibration
- Binary 1:1 propensity score matching, balance diagnostics and paired outcomes
- Sample size, power and diagnostic accuracy planning for selected independent-group designs
- Editable template-based Methods and Results, figures, Word and Excel exports

## Run the demo

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, select `app.py` as the main file. The public build uses only `sample_data.csv`; it has no local research mode or dataset upload interface.

## Validation and limitations

Run `python validate_neurostat.py` for synthetic and hand-calculated numerical checks. Tests are not independent statistical validation. No clinical use. Models assume independent observations; prediction is internally validated only; imputation is experimental and limited to continuous predictors; matching does not remove unmeasured confounding. Sample size workflows do not cover all study designs. Reports are deterministic drafts requiring author review. The public demo does not include private database integrations or restricted data. Do not add patient records, confidential dictionaries, results or credentials to this repository.

## Development

Developed iteratively with AI assistance, clinical workflow input and interactive testing. This repository is a research software prototype.
