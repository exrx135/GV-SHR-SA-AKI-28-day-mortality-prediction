from pathlib import Path

import pytest

from shr_gv_model.inference import ClinicalRiskModel

ROOT = Path(__file__).resolve().parents[1]


def test_exact_simplified_schema_and_threshold():
    model = ClinicalRiskModel(ROOT / 'model')
    assert model.features == [
        'avg_resp_rate', 'gv', 'los_before_icu', 'avg_mchc',
        'first_hba1c_hosp', 'avg_rdw', 'avg_bun', 'avg_wbc',
        'charlson_comorbidity_index', 'admission_age', 'avg_heart_rate',
        'avg_creatinine', 'avg_spo2', 'avg_bicarbonate', 'shr'
    ]
    assert model.threshold == pytest.approx(0.08582491316776258, abs=1e-15)


def test_median_vector_reference_prediction():
    model = ClinicalRiskModel(ROOT / 'model')
    values = model.config['preprocessing']['medians']
    result = model.predict_one(values)
    assert result.raw_probability == pytest.approx(0.15626150688442741, abs=1e-12)
    assert result.calibrated_probability == pytest.approx(0.06140973837681913, abs=1e-12)
    assert result.predicted_class == 0
    assert result.imputed_fields == ()


def test_blank_value_is_explicitly_median_imputed():
    model = ClinicalRiskModel(ROOT / 'model')
    values = dict(model.config['preprocessing']['medians'])
    values['avg_creatinine'] = None
    result = model.predict_one(values)
    assert result.effective_values['avg_creatinine'] == pytest.approx(model.config['preprocessing']['medians']['avg_creatinine'])
    assert result.imputed_fields == ('avg_creatinine',)


def test_contributions_sum_to_raw_score():
    model = ClinicalRiskModel(ROOT / 'model')
    result = model.predict_one(model.config['preprocessing']['medians'])
    total = sum(result.feature_contributions.values()) + result.bias_contribution
    assert total == pytest.approx(result.raw_score, abs=1e-10)


def test_schema_enforcement():
    model = ClinicalRiskModel(ROOT / 'model')
    values = dict(model.config['preprocessing']['medians'])
    values.pop('shr')
    with pytest.raises(KeyError, match='shr'):
        model.predict_one(values)
