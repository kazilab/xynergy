"""Blend the RBF surface with a model conditioned on measured wells."""

from pathlib import Path

import numpy as np
import polars as pl
from xgboost import XGBRegressor


def _xgboost_regressor():
    return XGBRegressor(
        learning_rate=0.1,
        max_depth=3,
        subsample=0.9,
        gamma=0.5,
        n_estimators=50,
        random_state=0,
        n_jobs=1,
    )


def _tabicl_regressor(checkpoint, device):
    if checkpoint is None or not Path(checkpoint).is_file():
        raise ValueError("Provide a local fine-tuned TabICLv2 checkpoint with tabicl_checkpoint.")
    try:
        from tabicl import TabICLRegressor
    except ImportError as error:
        raise ImportError("Install the optional TabICL dependencies with pip install 'xynergy[tabicl]'.") from error

    class FrozenRegressor(TabICLRegressor):
        def _load_model(self):
            # One request reuses the weights. Each fit replaces the measured context.
            if not hasattr(self, "model_"):
                super()._load_model()

    return FrozenRegressor(
        model_path=Path(checkpoint),
        allow_auto_download=False,
        n_estimators=8,
        random_state=0,
        device=device,
        use_amp=False,
    )


def _measured_features(group, use_single_drug_response_data):
    doses = ["dose_a", "dose_b"]
    features = [pl.col(dose) for dose in doses]
    if use_single_drug_response_data:
        y = pl.col("response")
        for dose, other in (doses, doses[::-1]):
            axis = pl.when(pl.col(other) == pl.col(other).min()).then(y)
            features.append(axis.mean().over(dose).alias(f"measured_{dose}_response"))
    return group.select(features).to_numpy()


def _blend_rbf(
    df,
    experiment_cols,
    *,
    method,
    use_single_drug_response_data,
    bounds,
    tabicl_checkpoint,
    tabicl_device,
):
    model = None
    completed = []
    for group in df.partition_by(experiment_cols, maintain_order=True):
        response = group["response"].to_numpy().copy()
        observed = np.isfinite(response)
        if observed.all():
            completed.append(group)
            continue
        estimate = group["resp_imputed"].to_numpy()[~observed]
        if not np.any(observed):
            raise ValueError("Each experiment needs at least one measured response.")
        if model is None:
            model = (
                _xgboost_regressor()
                if method == "rbf_xgboost"
                else _tabicl_regressor(tabicl_checkpoint, tabicl_device)
            )
        features = _measured_features(group, use_single_drug_response_data)
        model.fit(features[observed], response[observed])
        estimate = (estimate + model.predict(features[~observed])) / 2
        if bounds is not None:
            estimate = np.clip(estimate, *bounds)
        if not np.isfinite(estimate).all():
            raise ValueError("The RBF blend produced a non-finite response.")
        response[~observed] = estimate
        completed.append(group.with_columns(pl.Series("response", response)))
    return pl.concat(completed)
