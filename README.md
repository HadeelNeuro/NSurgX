DOI: 10.5281/zenodo.24851270
# NSurgX 1.1 — Clinical Research Studio


**Public research preview | Synthetic or authorized non-sensitive data | Not for clinical decisions**

NSurgX is an AI-assisted Python and Streamlit research software project. Explore clinical biostatistics and study design on a fictional 160-record hydrocephalus dataset. The public preview additionally supports authorized non-sensitive CSV and Excel datasets and optional custom variable dictionaries. Do not upload patient-level records, even de-identified, restricted registries, personal identifiers, or confidential material.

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

For Streamlit Community Cloud, select `app.py` as the main file. The synthetic example remains the default. Uploads require an explicit privacy acknowledgment and variable dictionary review. Files are processed in server memory without intentional permanent file writes or shared data caches; hosting infrastructure retention is not guaranteed. This is not a secure clinical data service. Use authorized local infrastructure for restricted research.

## Validation and limitations

Run `python validate_nsurgx.py` for synthetic and hand-calculated numerical checks. Tests are not independent statistical validation. No clinical use. Models assume independent observations; prediction is internally validated only; imputation is experimental and limited to continuous predictors; matching does not remove unmeasured confounding. Sample size workflows do not cover all study designs. Reports are deterministic drafts requiring author review. The public build does not include private database integrations or restricted data. Do not add patient records, confidential dictionaries, results or credentials to this repository.

## Development

Developed iteratively with AI assistance, clinical workflow input and interactive testing. This repository is a research software prototype.

## Upload guide

1. Open Dataset analysis → Upload CSV / Excel and read the privacy notice.
2. Upload a UTF-8 comma-separated CSV or values-only XLSX; choose the worksheet if necessary. Unique nonblank column headers are required. CSV values remain text until analysis; literal NA and coded missing values are not silently recoded.
3. Optionally upload a dictionary with `code,label,type,missing_codes,applicable_years` (only first three required). Code must match a dataset header. Types: continuous, categorical, identifier, exclude, or blank. Separate missing codes and applicable years with `|`.
4. Review inferred types and any uploaded definitions, then confirm before analysis. Inferred types are provisional; they are not clinical metadata.
5. Analyze and download reports; review small cells and labels before sharing. Spreadsheet formula-like text in dictionary exports is prefixed with an apostrophe for safety; review before re-importing.

Limits: 10 MiB per file, 20,000 rows, 500 columns, 1 million cells, 4,096 characters per text cell; XLSX formulas/errors, macros, encrypted workbooks and external workbook links are rejected. The cloud preview is not designed for large-scale or confidential research.
