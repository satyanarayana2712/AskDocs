"""Anomaly detection using Isolation Forest - flags outlier rows for quarantine."""
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Detect anomalies using Isolation Forest on numeric columns.

    Returns:
        clean_df: DataFrame without anomalies
        anomaly_df: DataFrame with anomalous rows
        detection_log: details about the detection
    """
    detection_log: Dict[str, Any] = {
        "method": "IsolationForest",
        "contamination": contamination,
        "n_estimators": n_estimators,
        "numeric_columns_used": [],
        "anomaly_count": 0,
        "clean_count": 0,
        "anomaly_scores": {},
    }

    if df.empty:
        return df, df.copy(), detection_log

    # Select numeric columns for anomaly detection
    df_numeric = df.select_dtypes(include=[np.number])
    if df_numeric.empty or df_numeric.shape[1] == 0:
        # No numeric columns - return all as clean
        detection_log["numeric_columns_used"] = []
        detection_log["anomaly_count"] = 0
        detection_log["clean_count"] = len(df)
        return df, df.iloc[0:0].copy(), detection_log

    detection_log["numeric_columns_used"] = df_numeric.columns.tolist()

    # Fill NaN for model
    model_input = df_numeric.fillna(df_numeric.median())

    if len(model_input) < 10:
        # Too few rows for reliable anomaly detection
        detection_log["anomaly_count"] = 0
        detection_log["clean_count"] = len(df)
        return df, df.iloc[0:0].copy(), detection_log

    try:
        model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        predictions = model.fit_predict(model_input)
        scores = model.decision_function(model_input)

        # IsolationForest: -1 = anomaly, 1 = normal
        anomaly_mask = predictions == -1

        anomaly_count = int(anomaly_mask.sum())
        clean_count = int(len(df) - anomaly_count)

        detection_log["anomaly_count"] = anomaly_count
        detection_log["clean_count"] = clean_count
        detection_log["anomaly_scores"] = {
            int(idx): float(score) for idx, score in enumerate(scores)
        }

        clean_df = df.loc[~anomaly_mask].reset_index(drop=True)
        anomaly_df = df.loc[anomaly_mask].reset_index(drop=True)

        return clean_df, anomaly_df, detection_log

    except Exception as e:
        logger.warning("Anomaly detection failed: %s", e)
        detection_log["error"] = str(e)
        return df, df.iloc[0:0].copy(), detection_log