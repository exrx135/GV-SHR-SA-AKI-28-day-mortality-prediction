from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shr_gv_model.inference import ClinicalRiskModel
MODEL_DIR = ROOT / 'model'
CONFIG_DIR = ROOT / 'config'

translations = json.loads((CONFIG_DIR / 'translations.json').read_text(encoding='utf-8'))
feature_ui = json.loads((CONFIG_DIR / 'feature_ui.json').read_text(encoding='utf-8'))
model_config = json.loads((MODEL_DIR / 'model_config.json').read_text(encoding='utf-8'))
language_codes = ['en', 'zh', 'fr', 'es', 'ja', 'ko']

st.set_page_config(
    page_title=translations['ui']['en']['page_title'],
    page_icon='🩺',
    layout='wide',
    initial_sidebar_state='collapsed',
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1220px;}
    div[data-testid="stMetricValue"] {font-size: 2.05rem;}
    .app-kicker {font-size: .82rem; letter-spacing: .08em; text-transform: uppercase; opacity: .65; margin-bottom: -.25rem;}
    .definition-card {border: 1px solid rgba(128,128,128,.24); border-radius: .85rem; padding: 1rem 1.1rem; margin-bottom: .7rem;}
    .small-muted {opacity: .75; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> ClinicalRiskModel:
    return ClinicalRiskModel(MODEL_DIR)


model = load_model()
header_left, header_right = st.columns([5.4, 1.25], vertical_alignment='top')
with header_right:
    selected_language = st.selectbox(
        'Language',
        options=language_codes,
        index=0,
        format_func=lambda code: translations['ui'][code]['language_name'],
        key='language_selector',
        label_visibility='collapsed',
    )

text = translations['ui'][selected_language]
labels = translations['features']
definitions = translations['definitions']
units = translations['units']

with header_left:
    st.markdown('<div class="app-kicker">LightGBM · 15 variables</div>', unsafe_allow_html=True)
    st.title(text['title'])
    st.caption(text['subtitle'])

st.info(f"**{text['eligibility_header']}**\n\n{text['eligibility_text']}")

with st.expander(text['definitions_header'], expanded=True):
    st.write(text['definitions_intro'])
    st.markdown(f"**{text['formula_header']}**")
    st.markdown(f"- {text['gv_formula']}\n- {text['shr_formula']}")
    definition_rows = [
        {
            text['feature']: labels[feature][selected_language],
            text['unit']: units[feature][selected_language],
            text['definition']: definitions[feature][selected_language],
        }
        for feature in model.features
    ]
    st.dataframe(pd.DataFrame(definition_rows), width='stretch', hide_index=True)

st.subheader(text['input_header'])
st.caption(text['missing_note'])

if 'has_prediction' not in st.session_state:
    st.session_state['has_prediction'] = False

values: dict[str, float | None] = {}
with st.form('prediction_form', clear_on_submit=False):
    for group_key, group_features in feature_ui['groups'].items():
        st.markdown(f"#### {text['groups'][group_key]}")
        columns = st.columns(3)
        for index, feature in enumerate(group_features):
            kwargs = {
                'label': f"{labels[feature][selected_language]} ({units[feature][selected_language]})",
                'value': None,
                'step': float(feature_ui['steps'][feature]),
                'format': feature_ui['formats'].get(feature, '%.2f'),
                'help': f"{definitions[feature][selected_language]}\n\n{text['model_field']}: {feature}",
                'key': f'input_{feature}',
            }
            limits = feature_ui.get('limits', {}).get(feature, {})
            if 'min' in limits:
                kwargs['min_value'] = float(limits['min'])
            if 'max' in limits:
                kwargs['max_value'] = float(limits['max'])
            with columns[index % 3]:
                values[feature] = st.number_input(**kwargs)
        st.divider()
    submitted = st.form_submit_button(text['predict'], type='primary', width='stretch')

if submitted:
    st.session_state['has_prediction'] = True

current_values = {feature: st.session_state.get(f'input_{feature}') for feature in model.features}

if st.session_state['has_prediction']:
    result = model.predict_one(current_values)
    st.subheader(text['result_header'])

    probability_col, threshold_col, status_col = st.columns([1.45, 1.0, 1.25])
    with probability_col:
        st.metric(text['predicted_probability'], f"{result.calibrated_probability * 100:.2f}%")
    with threshold_col:
        st.metric(text['decision_threshold'], f"{result.threshold * 100:.2f}%")
    with status_col:
        if result.predicted_class == 1:
            st.error(f"**{text['above_threshold']}**\n\n{text['positive_explanation']}")
        else:
            st.success(f"**{text['below_threshold']}**\n\n{text['negative_explanation']}")

    st.progress(min(max(result.calibrated_probability, 0.0), 1.0))
    details_left, details_right = st.columns(2)
    details_left.caption(f"{text['raw_probability']}: {result.raw_probability:.6f}")
    details_right.caption(f"{text['calibrated_probability']}: {result.calibrated_probability:.6f}")

    st.markdown(f"#### {text['imputation_header']}")
    if result.imputed_fields:
        st.warning(text['imputation_text'] + ' ' + ', '.join(labels[f][selected_language] for f in result.imputed_fields))
    else:
        st.success(text['no_imputation'])

    input_rows = []
    for feature in model.features:
        input_rows.append({
            text['feature']: labels[feature][selected_language],
            'model_field': feature,
            text['unit']: units[feature][selected_language],
            text['value']: current_values[feature],
            text['effective_value']: result.effective_values[feature],
            text['imputed']: text['yes'] if feature in result.imputed_fields else text['no'],
        })
    st.dataframe(pd.DataFrame(input_rows), width='stretch', hide_index=True)

    export_rows = [
        {
            'model_field': feature,
            'entered_value': current_values[feature],
            'effective_value': result.effective_values[feature],
            'unit': feature_ui['units'][feature],
            'median_imputed': feature in result.imputed_fields,
        }
        for feature in model.features
    ]
    export_rows.extend([
        {'model_field': 'raw_probability', 'entered_value': None, 'effective_value': result.raw_probability, 'unit': 'probability', 'median_imputed': False},
        {'model_field': 'calibrated_probability', 'entered_value': None, 'effective_value': result.calibrated_probability, 'unit': 'probability', 'median_imputed': False},
        {'model_field': 'decision_threshold', 'entered_value': None, 'effective_value': result.threshold, 'unit': 'probability', 'median_imputed': False},
        {'model_field': 'predicted_class', 'entered_value': None, 'effective_value': result.predicted_class, 'unit': '0/1', 'median_imputed': False},
    ])
    csv_buffer = io.StringIO()
    pd.DataFrame(export_rows).to_csv(csv_buffer, index=False)
    st.download_button(text['download'], data=csv_buffer.getvalue().encode('utf-8-sig'), file_name='shr_gv_sa_aki_simplified_prediction.csv', mime='text/csv')

    with st.expander(text['explanation_header']):
        st.caption(text['explanation_note'])
        explanation = pd.DataFrame([
            {
                text['feature']: labels[feature][selected_language],
                text['effective_value']: result.effective_values[feature],
                text['contribution']: contribution,
                text['direction']: text['increases'] if contribution >= 0 else text['decreases'],
            }
            for feature, contribution in result.feature_contributions.items()
        ])
        explanation['absolute_contribution'] = explanation[text['contribution']].abs()
        explanation = explanation.sort_values('absolute_contribution', ascending=False)
        st.bar_chart(explanation.head(10).set_index(text['feature'])[[text['contribution']]], horizontal=True)
        st.dataframe(explanation.drop(columns='absolute_contribution'), width='stretch', hide_index=True)

with st.expander(text['model_info']):
    st.write(text['model_info_text'])
    test_metrics = model_config['performance']['test_metrics']
    metric_rows = [
        ('AUROC', test_metrics['AUROC']), ('AUPRC', test_metrics['AUPRC']),
        ('Brier score', test_metrics['Brier']), ('Sensitivity', test_metrics['Recall_Sensitivity']),
        ('Specificity', test_metrics['Specificity']), ('NPV', test_metrics['NPV']),
    ]
    st.markdown(f"**{text['test_performance']}**")
    st.dataframe(pd.DataFrame(metric_rows, columns=[text['metric'], text['estimate']]), width='stretch', hide_index=True)
    st.caption(
        f"Model: {model_config['model_name']} | Target: {model_config['decision']['target']} | "
        f"Threshold method: {model_config['decision']['threshold_method']} | Created: {model_config['training']['created_at']}"
    )

st.warning(f"**{text['disclaimer_title']}**\n\n{text['disclaimer']}")
