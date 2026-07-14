# Verification

Verification completed on 2026-07-14.

## Artifact identity

- Source bundle: `best_simplified_model_bundle.joblib`
- Source native model: `best_simplified_lightgbm_native.txt`
- Source metadata: `best_simplified_model_metadata.json`
- Predictor count: **15**
- Fixed decision threshold: `0.08582491316776258`
- Native-model SHA-256 before copy: `bb8941aa5ec38b3988eeeeb643c0482e234b1af98accca5d76420640c5458459`
- Native-model SHA-256 in repository: `bb8941aa5ec38b3988eeeeb643c0482e234b1af98accca5d76420640c5458459`

The two native-model hashes are identical.

## Native deployment equivalence

The cloud-safe inference implementation was compared with the original saved sklearn/joblib bundle using 50 deterministic numerical input rows.

- Maximum absolute difference in uncalibrated probability: `0.0`
- Maximum absolute difference in calibrated probability: `8.326672684688674e-17`

This difference is floating-point rounding only.

## Reference prediction

Using the 15 saved training-set medians:

- Uncalibrated probability: `0.15626150688442741`
- Calibrated probability: `0.06140973837681913`
- Fixed threshold: `0.08582491316776258`
- Predicted class: `0`

## Automated checks

- `pytest -q`: **6 passed**
- Default language: English
- Language-switch checks: English, Chinese, French, Spanish, Japanese, and Korean all loaded without application exceptions.
- Input-widget count: 15
- Empty-field pathway: blank values are explicitly median-imputed and listed after prediction.
- Local Streamlit health endpoint: `ok`
- Exact predictor schema and feature order are enforced by the inference class.
- LightGBM feature contributions sum to the raw model score within numerical tolerance.
