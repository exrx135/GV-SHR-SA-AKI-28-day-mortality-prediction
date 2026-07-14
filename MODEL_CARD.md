# Model card

## Model

- Model: **LightGBM simplified**
- Predictor count: **15**
- Selection method: mean absolute SHAP importance
- Target identifier: `d28_mortality_icu`
- Missing-value handling: training-set median imputation
- Scaling: z-score standardization
- Probability calibration: sigmoid calibration fitted on the independent validation set
- Decision threshold: `0.08582491316776258` selected by Youden index

## Intended use

The calculator is intended for use only after SA-AKI has been confirmed. Sepsis follows Sepsis-3. SA-AKI is KDIGO-defined acute kidney injury occurring within 7 days after the Sepsis-3 diagnosis.

## Input definitions

| Identifier | Unit | Definition / collection window |
|---|---|---|
| `admission_age` | years | Age at hospital admission. |
| `los_before_icu` | hours | Time from hospital admission to ICU admission. |
| `charlson_comorbidity_index` | points | Charlson Comorbidity Index. |
| `first_hba1c_hosp` | % | First HbA1c measured during the current hospitalization. |
| `gv` | ratio, 0–1 | SD / mean of all glucose values from ICU admission to prediction time. |
| `shr` | ratio | First glucose after ICU admission / (28.7 × first in-hospital HbA1c − 46.7); glucose in mg/dL. |
| `avg_resp_rate` | breaths/min | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_heart_rate` | beats/min | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_spo2` | % | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_mchc` | g/dL | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_rdw` | % | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_wbc` | K/uL | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_bun` | mg/dL | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_creatinine` | mg/dL | Mean during the 24 h before Sepsis-3 diagnosis. |
| `avg_bicarbonate` | mEq/L | Mean during the 24 h before Sepsis-3 diagnosis. |

## Held-out test performance

| Metric | Estimate |
|---|---:|
| AUROC | 0.746944 |
| AUPRC | 0.187906 |
| Brier score | 0.077146 |
| Sensitivity | 0.725000 |
| Specificity | 0.611794 |
| NPV | 0.957692 |

## Deployment implementation

The app loads the native LightGBM model and applies numerical preprocessing and sigmoid calibration parameters extracted from the saved fitted bundle. This avoids sklearn/joblib serialization-version dependency in cloud deployment while retaining the fitted prediction pathway.

## Limitations

This model is for research and academic demonstration only. It is not a medical device and must not be used as the sole basis for clinical decisions. Prospective and site-specific validation is required before clinical use.
