# SHR–GV–SA-AKI Streamlit application

A multilingual Streamlit interface for the fixed **15-variable simplified LightGBM model** predicting 28-day ICU mortality in patients with confirmed sepsis-associated acute kidney injury.

## Languages

English is the default. The selector in the upper-right corner also supports 中文, Français, Español, 日本語, and 한국어.

## Intended use and cohort definition

- Use the calculator **after SA-AKI has been confirmed**.
- Sepsis is diagnosed according to **Sepsis-3**.
- SA-AKI is defined as **KDIGO acute kidney injury occurring within 7 days after the Sepsis-3 diagnosis**.
- The model target identifier is `d28_mortality_icu`.
- This repository is for research and academic demonstration, not clinical deployment.

## Exact model inputs

The application uses these identifiers in this exact order:

```text
avg_resp_rate
gv
los_before_icu
avg_mchc
first_hba1c_hosp
avg_rdw
avg_bun
avg_wbc
charlson_comorbidity_index
admission_age
avg_heart_rate
avg_creatinine
avg_spo2
avg_bicarbonate
shr
```

Nine `avg_*` fields are the mean of measurements obtained during the 24 hours before Sepsis-3 diagnosis. `admission_age`, `los_before_icu`, `charlson_comorbidity_index`, `first_hba1c_hosp`, `gv`, and `shr` use their separately documented definitions in the application and `MODEL_CARD.md`.

## Glycemic definitions

- `gv` = standard deviation / mean of all glucose measurements from ICU admission to prediction time. Enter a ratio from 0 to 1, not a percentage.
- `shr` = first glucose after ICU admission / (28.7 × first HbA1c during the current hospitalization − 46.7). Glucose is in mg/dL and HbA1c is in %.

## Repository structure

```text
.
├── streamlit_app.py
├── requirements.txt
├── packages.txt
├── .python-version
├── .streamlit/config.toml
├── config/
│   ├── feature_ui.json
│   └── translations.json
├── model/
│   ├── best_simplified_lightgbm_native.txt
│   ├── best_simplified_model_metadata.json
│   └── model_config.json
├── shr_gv_model/
│   ├── __init__.py
│   └── inference.py
├── tests/
├── MODEL_CARD.md
├── VERIFICATION.md
└── sample_input.csv
```

## Local execution

Use Python 3.12.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Upload the contents of this directory to a GitHub repository without changing relative paths.
2. Create a Streamlit Community Cloud app from that repository.
3. Set the entrypoint to `streamlit_app.py`.
4. Select Python 3.12.
5. Deploy. No secrets are required.

## Prediction pathway

1. exact 15-field schema validation;
2. saved training-set median imputation for blank fields;
3. z-score standardization with saved training means and scales;
4. native LightGBM prediction;
5. sigmoid calibration using the saved coefficient and intercept;
6. comparison with the fixed Youden threshold `0.08582491316776258`.

## Tests

```bash
pip install pytest
pytest -q
```
