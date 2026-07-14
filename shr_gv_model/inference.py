from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import lightgbm as lgb
import numpy as np


@dataclass(frozen=True)
class PredictionResult:
    raw_probability: float
    calibrated_probability: float
    threshold: float
    predicted_class: int
    raw_score: float
    feature_contributions: dict[str, float]
    bias_contribution: float
    effective_values: dict[str, float]
    imputed_fields: tuple[str, ...]


class ClinicalRiskModel:
    """Native LightGBM inference reconstructed exactly from saved artifacts."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / 'model_config.json').read_text(encoding='utf-8'))
        self.features = list(self.config['features'])
        self.booster = lgb.Booster(model_file=str(self.model_dir / self.config['model_file']))

        preprocessing = self.config['preprocessing']
        self.medians = np.array([preprocessing['medians'][f] for f in self.features], dtype=float)
        self.means = np.array([preprocessing['means'][f] for f in self.features], dtype=float)
        self.scales = np.array([preprocessing['scales'][f] for f in self.features], dtype=float)

        calibration = self.config['calibration']
        self.calibration_coefficient = float(calibration['coefficient'])
        self.calibration_intercept = float(calibration['intercept'])
        self.clip_lower = float(calibration['clip_lower'])
        self.clip_upper = float(calibration['clip_upper'])
        self.threshold = float(self.config['decision']['threshold'])

    @staticmethod
    def _sigmoid(value: float | np.ndarray) -> float | np.ndarray:
        value = np.clip(value, -709.0, 709.0)
        return 1.0 / (1.0 + np.exp(-value))

    @staticmethod
    def _logit(probability: float | np.ndarray) -> float | np.ndarray:
        return np.log(probability) - np.log1p(-probability)

    def _validate_schema(self, values: Mapping[str, float | int | None]) -> None:
        missing_fields = [feature for feature in self.features if feature not in values]
        extra_fields = [feature for feature in values if feature not in self.features]
        if missing_fields:
            raise KeyError(f'Missing required model fields: {missing_fields}')
        if extra_fields:
            raise KeyError(f'Unexpected model fields: {extra_fields}')

    def preprocess(self, values: Mapping[str, float | int | None]) -> tuple[np.ndarray, dict[str, float], tuple[str, ...]]:
        self._validate_schema(values)
        raw_values: list[float] = []
        effective_values: dict[str, float] = {}
        imputed_fields: list[str] = []

        for index, feature in enumerate(self.features):
            value = values[feature]
            if value is None or (isinstance(value, float) and np.isnan(value)):
                effective = float(self.medians[index])
                imputed_fields.append(feature)
            else:
                effective = float(value)
            if not np.isfinite(effective):
                raise ValueError(f'Non-finite value for {feature}.')
            raw_values.append(effective)
            effective_values[feature] = effective

        raw = np.asarray(raw_values, dtype=float)
        standardized = ((raw - self.means) / self.scales).reshape(1, -1)
        return standardized, effective_values, tuple(imputed_fields)

    def predict_one(self, values: Mapping[str, float | int | None]) -> PredictionResult:
        standardized, effective_values, imputed_fields = self.preprocess(values)
        raw_probability = float(self.booster.predict(standardized)[0])
        raw_score = float(self.booster.predict(standardized, raw_score=True)[0])

        clipped = float(np.clip(raw_probability, self.clip_lower, self.clip_upper))
        calibrated_logit = self.calibration_coefficient * float(self._logit(clipped)) + self.calibration_intercept
        calibrated_probability = float(self._sigmoid(calibrated_logit))

        contributions = np.asarray(self.booster.predict(standardized, pred_contrib=True)[0], dtype=float)
        if contributions.shape[0] != len(self.features) + 1:
            raise RuntimeError('Unexpected LightGBM contribution vector length.')

        return PredictionResult(
            raw_probability=raw_probability,
            calibrated_probability=calibrated_probability,
            threshold=self.threshold,
            predicted_class=int(calibrated_probability >= self.threshold),
            raw_score=raw_score,
            feature_contributions={feature: float(value) for feature, value in zip(self.features, contributions[:-1])},
            bias_contribution=float(contributions[-1]),
            effective_values=effective_values,
            imputed_fields=imputed_fields,
        )
