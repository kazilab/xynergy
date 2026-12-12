import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_series_equal

import xynergy.blend as blend
from xynergy.example import get_example_xynergy_kwargs, load_example_data


def _run(data, method, **kwargs):
    from xynergy.xynergy import xynergy

    return xynergy(
        data,
        **get_example_xynergy_kwargs(),
        final_imputation=method,
        synergy_method=["bliss", "hsa"],
        log="none",
        **kwargs,
    )


@pytest.mark.parametrize("method", ["rbf", "rbf_xgboost", "rbf_tabicl"])
def test_new_modes_keep_measured_wells_and_bound_hidden_wells(method, monkeypatch):
    if method == "rbf_tabicl":
        monkeypatch.setattr(blend, "_tabicl_regressor", lambda *_: blend._xgboost_regressor())
    data = load_example_data().with_columns(
        pl.when(pl.col("dose_a") == pl.col("dose_b"))
        .then(pl.col("response") - 5)
        .otherwise(pl.col("response"))
        .alias("response")
    )
    result = _run(data, method)
    wells = ["dose_a", "dose_b"]
    measured = result.join(data.select(wells), on=wells, how="semi").sort(wells)
    hidden = result.join(data.select(wells), on=wells, how="anti")
    assert_series_equal(measured["response"], data.sort(wells)["response"])
    assert hidden.height == 20
    assert hidden["response"].is_finite().all()
    assert hidden["response"].is_between(0, 100).all()
    assert result["bliss_syn"].is_finite().all()
    assert result["hsa_syn"].is_finite().all()


def test_rbf_only_equals_existing_surface_option():
    data = load_example_data()
    surface = _run(data, "surface")
    rbf = _run(data, "rbf", pre_impute_method="MatrixCompletion")
    wells = ["dose_a", "dose_b"]
    assert_series_equal(rbf.sort(wells)["response"], surface.sort(wells)["response"])


def test_named_nmf_workflow_matches_the_configurable_workflow():
    data = load_example_data()
    named = _run(data, "nmf_xgboost")
    configurable = _run(data, "xgboost", factorization_method="NMF")
    wells = ["dose_a", "dose_b"]
    assert "resp_imputed_NMF" in named.columns
    assert_series_equal(named.sort(wells)["response"], configurable.sort(wells)["response"])


def test_clip_bounds_apply_to_the_rbf_surface_and_the_completed_blend():
    data = load_example_data().with_columns((pl.col("response") - 40).alias("response"))
    doses = ["dose_a", "dose_b"]
    unbounded = _run(data, "rbf_xgboost", pre_impute_clip_response_bounds=None)
    bounded = _run(data, "rbf_xgboost")
    hidden = unbounded.join(data.select(doses), on=doses, how="anti").sort(doses)
    bounded_hidden = bounded.join(data.select(doses), on=doses, how="anti").sort(doses)
    old_surface = hidden["resp_imputed"].to_numpy()
    component = 2 * hidden["response"].to_numpy() - old_surface
    expected = np.clip((np.clip(old_surface, 0, 100) + component) / 2, 0, 100)
    np.testing.assert_allclose(bounded_hidden["response"], expected, atol=1e-10)


def test_blend_uses_only_measured_rows_from_each_experiment(monkeypatch):
    training = []

    class MeanRegressor:
        def fit(self, X, y):
            training.append((X.copy(), y.copy()))
            self.value = y.mean()
            return self

        def predict(self, X):
            return np.full(len(X), self.value)

    monkeypatch.setattr(blend, "_xgboost_regressor", MeanRegressor)
    first = load_example_data()
    second = first.with_columns(
        (pl.col("experiment_source_id") + 1).alias("experiment_source_id"),
        (pl.col("response") + 120).alias("response"),
    )
    data = pl.concat([first, second])
    results = _run(data, "rbf_xgboost", pre_impute_clip_response_bounds=None)
    assert len(training) == 2
    wells = ["dose_a", "dose_b"]
    for (features, responses), original in zip(training, (first, second), strict=True):
        np.testing.assert_array_equal(features[:, :2], original.sort(wells).select(wells).to_numpy())
        np.testing.assert_array_equal(responses, original.sort(wells)["response"])
        source_id = original["experiment_source_id"][0]
        hidden = results.filter(pl.col("experiment_source_id") == source_id).join(
            original.select(wells), on=wells, how="anti"
        )
        np.testing.assert_allclose(hidden["response"], (hidden["resp_imputed"] + responses.mean()) / 2)


def test_rbf_imputes_when_observations_are_collinear():
    from xynergy.xynergy import xynergy

    data = pl.DataFrame({
        "a": [0., 0., 0., 1., 1., 1.],
        "b": [0., 1., 2., 0., 1., 2.],
        "y": [2., 12., 22., None, None, None],
    })
    result = xynergy(
        data, ["a", "b"], "y", None, True, False,
        final_imputation="rbf", use_single_drug_response_data=False, synergy_method=[], log="none",
    )
    assert result.height == 6
    assert result["response"].is_finite().all()


def test_tabicl_requires_local_checkpoint():
    with pytest.raises(ValueError, match="local fine-tuned TabICLv2 checkpoint"):
        _run(load_example_data(), "rbf_tabicl")


@pytest.mark.skipif(not os.environ.get("XYNERGY_TEST_TABICL_CHECKPOINT"), reason="requires local model")
def test_real_tabicl_checkpoint_runs_with_default_synergy_methods():
    from xynergy.xynergy import xynergy

    checkpoint = Path(os.environ["XYNERGY_TEST_TABICL_CHECKPOINT"])
    out = xynergy(
        load_example_data(),
        **get_example_xynergy_kwargs(),
        final_imputation="rbf_tabicl",
        tabicl_checkpoint=checkpoint,
        tabicl_device=os.environ.get("XYNERGY_TEST_TABICL_DEVICE"),
        log="none",
    )
    assert out.height == 36
    assert out["response"].is_finite().all()
    assert {"bliss_syn", "hsa_syn", "loewe_syn", "zip_syn"} <= set(out.columns)
