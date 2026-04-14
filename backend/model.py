"""
model.py — Wraps the pre-trained XGBoost model for inference.
Loads xgboost_model.joblib and provides prediction + spike-detection helpers.
"""

import os
import numpy as np
import joblib
import pandas as pd
from backend.data_loader import FEATURE_COLS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "xgboost_model.joblib")


class XGBoostPredictor:
    """Thin wrapper around the trained XGBRegressor."""

    def __init__(self, model_path: str = MODEL_PATH, spike_percentile: float = 90.0):
        self.model = joblib.load(model_path)
        self.spike_percentile = spike_percentile
        # We'll calibrate the threshold from training data later; use a default
        self.spike_threshold = 0.15  # will be overridden by calibrate()

    def calibrate(self, actual_values: np.ndarray):
        """Set the spike threshold to the given percentile of actual failure_rate values."""
        self.spike_threshold = float(np.percentile(actual_values, self.spike_percentile))

    def predict(self, features: dict) -> float:
        """
        Predict failure_rate given a dict of feature values.
        Missing features are filled with 0.
        """
        row = {fc: features.get(fc, 0.0) for fc in FEATURE_COLS}
        df = pd.DataFrame([row])
        pred = self.model.predict(df)[0]
        return float(pred)

    def detect_spike(self, predicted_value: float) -> bool:
        """Return True if the predicted failure_rate exceeds the spike threshold."""
        return predicted_value > self.spike_threshold

    def suggest_instances(
        self,
        current_instances: int,
        predicted_failure_rate: float,
        min_instances: int = 1,
        max_instances: int = 20,
    ) -> int:
        """
        Suggest a new instance count based on the model prediction.
        - If spike detected → scale up by 1-2 instances.
        - If very low → scale down by 1 instance.
        - Otherwise → no change.
        """
        if self.detect_spike(predicted_failure_rate):
            # severity-based: how far above threshold?
            ratio = predicted_failure_rate / max(self.spike_threshold, 1e-9)
            add = 2 if ratio > 1.5 else 1
            return min(current_instances + add, max_instances)

        # If well below threshold, consider scaling down
        if predicted_failure_rate < self.spike_threshold * 0.3:
            return max(current_instances - 1, min_instances)

        return current_instances
