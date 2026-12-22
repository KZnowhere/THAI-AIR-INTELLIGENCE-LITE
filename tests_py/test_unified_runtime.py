"""Exercise active registry -> private storage -> forecast rows without a live DB."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from api.ml import forecast
from api.ml.portable_trees import decode_artifact, encode_artifact
from training import unified_runtime as u

PID = "TH-30"
RUN = "0bb66feb-6263-43d2-a49a-28ef3928e149"
COLS = list(u.POOLED_FEATURE_COLUMNS)


def sample(family):
    name, task, horizons = u.MODELS[family]
    reg = task == "regression"
    art = dict(artifact_schema=u.SCHEMA, run_id=RUN, province_id=PID if reg else "ALL",
               task_type=task, feature_version=u.POOLED_FEATURE_VERSION, feature_cols=COLS,
               trained_horizons=horizons, model_family=family)
    params = dict(feature_cols=COLS, feature_version=u.POOLED_FEATURE_VERSION,
                  runtime_kind=u.SCHEMA, serving_model_family=family, trained_horizons=horizons)
    if reg:
        art.update(booster="gbtree", objective="reg:squarederror", base_score=0,
                   trees=[[[1,-1,-1], [2,-1,-1], [0,0,0], [30., -8., 8.]]],
                   prediction_transform=dict(kind="persistence_residual_blend",
                                             persistence_feature="pm25_mean", correction_weight=.5))
        params.update(target_strategy="direct_residual_from_persistence", correction_weight=.5)
    else:
        n = len(COLS)
        art.update(threshold_version=u.THRESHOLD_VERSION, classes=[1,2,3,4,5],
                   mean=[10.]*n, scale=[2.]*n, coef=np.eye(5,n).tolist(),
                   intercept=[0.,0.,0.,100.,0.])
        params.update(pooled_model=True)
    blob = encode_artifact(art)
    row = dict(province_id=PID, run_id=RUN, model_name=name, task_type=task,
               serving_model_family=family, model_params=params, feature_version=u.POOLED_FEATURE_VERSION,
               threshold_version=u.THRESHOLD_VERSION, eligibility_status=True, evidence_status="validated",
               runtime_artifact_sha256=hashlib.sha256(blob).hexdigest(), runtime_artifact_byte_size=len(blob),
               runtime_artifact_format="json+gzip", runtime_artifact_uri="storage://model-artifacts/"+family)
    return art, row, blob


def test_numeric_splits_and_binary_class_alignment():
    art, _, _ = sample("xgboost")
    x = np.ones(len(COLS))
    x[0] = 30
    assert u.evaluate_challenger(x, art) == 34
    x[0] = 29
    assert u.evaluate_challenger(x, art) == 25
    a, _, _ = sample("logistic_regression")
    a.update(classes=[2,5], coef=a["coef"][:1], intercept=[-9.5])
    assert u.evaluate_challenger(x, u.validate_artifact(a)) == dict(zip("12345", [0,.5,0,0,.5]))
    x[0] = np.nan
    with pytest.raises(ValueError):
        u.evaluate_challenger(x, a)


@pytest.mark.parametrize("bad", ["cycle", "transform", "order", "scale", "labels", "threshold"])
def test_invalid_payload(bad):
    a, _, _ = sample("xgboost" if bad in ("cycle","transform","order") else "logistic_regression")
    if bad == "cycle":
        a["trees"][0][0][0] = 0
    if bad == "transform":
        a["prediction_transform"]["kind"] = "direct"
    if bad == "order":
        a["feature_cols"] = COLS[::-1]
    if bad == "scale":
        a["scale"][0] = 0.
    if bad == "labels":
        a["classes"][1] = 1
    if bad == "threshold":
        a["threshold_version"] = "wrong"
    with pytest.raises(ValueError):
        decode_artifact(encode_artifact(a))


@pytest.fixture
def active(monkeypatch):
    _, reg, x = sample("xgboost")
    _, cls, y = sample("logistic_regression")
    forecast._RUNTIME_ARTIFACT_CACHE.clear()
    store = {"xgboost":x, "logistic_regression":y}
    client = SimpleNamespace(storage=SimpleNamespace(from_=lambda bucket: SimpleNamespace(download=store.__getitem__)))
    today = forecast.datetime.now(forecast.BANGKOK).date().isoformat()
    monkeypatch.setattr(forecast, "load_active_task_models", lambda _: {
        "regression": {PID:reg}, "classification":{PID:cls}})
    monkeypatch.setattr(forecast, "load_recent_features", lambda _: {
        PID:[dict(date=today,pm25_mean=30.,province_id=PID)]})
    monkeypatch.setattr(forecast, "load_province_metadata", lambda _:{PID:dict(lat=15.,lon=102.)})
    monkeypatch.setattr(forecast, "load_forecast_covariates", lambda *_:{})
    yield client, reg, cls
    forecast._RUNTIME_ARTIFACT_CACHE.clear()


def test_forecast_pair_with_d1_classifier_and_horizon_fallback(active):
    client, _, _ = active
    rows = forecast.make_forecasts(client, horizon=8)
    assert len(rows) == 8
    assert all(r["regression_model_name"] == u.XGB_NAME and r["pm25_mean_forecast"] == 34 for r in rows[:7])
    assert rows[0]["classifier_model_name"] == u.LR_NAME
    assert rows[0]["classifier_predicted_class"] == 4
    assert rows[0]["classification_source"] == "active_classifier"
    assert all(r["classification_source"] == "regression_threshold" and r["classifier_run_id"] is None
               for r in rows[1:])
    assert rows[7]["model_name"] == forecast.FALLBACK_MODEL_NAME


@pytest.mark.parametrize("field,value", [("province_id","TH-31"), ("run_id","other"),
     ("model_name","lightgbm-v1"), ("evidence_status","ineligible"), ("task_type","classification"),
     ("runtime_artifact_byte_size",1), ("runtime_artifact_sha256","0"*64)])
def test_cache_hit_rechecks_binding(active,field,value):
    client, reg, _ = active
    cache = {}
    assert forecast.load_runtime_artifact(client, reg, cache)
    for current in (cache, {}):
        with pytest.raises(ValueError):
            forecast.load_runtime_artifact(client, dict(reg, **{field:value}), current)


def test_corrupt_artifacts_preserve_fallback_provenance(active):
    client, reg, cls = active
    reg["runtime_artifact_sha256"] = cls["runtime_artifact_sha256"] = "0"*64
    row = forecast.make_forecasts(client, horizon=1)[0]
    assert row["model_name"] == forecast.FALLBACK_MODEL_NAME
    assert row["regression_run_id"] is row["classifier_run_id"] is None
    assert row["classification_source"] == "regression_threshold"
    assert row["fallback_used"] and row["classifier_predicted_class"] is None


def test_seven_day_binding_and_cached_row_revalidation(active):
    client, _, cls = active
    a, _, _ = sample("logistic_regression")
    contract = dict(classification_contract=u.CLASSIFICATION_CONTRACT, trained_horizons=list(range(1, 8)))
    a.update(contract)
    cls["model_params"].update(contract, validated_horizons=list(range(1, 8)))
    # Make the predicted class depend only on days ahead, across the same origin.
    a["mean"] = [0.] * len(COLS)
    a["scale"] = [1.] * len(COLS)
    a["coef"] = np.zeros((5, len(COLS))).tolist()
    a["coef"][4][COLS.index("forecast_horizon_days")] = 1.
    a["intercept"] = [3.5, 0., 0., 0., 0.]
    blob = encode_artifact(a)
    cls.update(runtime_artifact_sha256=hashlib.sha256(blob).hexdigest(),runtime_artifact_byte_size=len(blob))
    client.storage = SimpleNamespace(from_=lambda bucket:SimpleNamespace(download=lambda key:
        blob if key == "logistic_regression" else sample("xgboost")[2]))
    rows = forecast.make_forecasts(client, horizon=8)
    assert [r["classifier_predicted_class"] for r in rows[:7]] == [1,1,1,5,5,5,5]
    assert all(r["classifier_run_id"] == RUN for r in rows[:7])
    assert rows[7]["classification_source"] == "regression_threshold"
    cls["model_params"]["validated_horizons"] = [1]
    assert all(r["classifier_run_id"] is None for r in forecast.make_forecasts(client, horizon=7))


def test_rf_b_requires_explicit_matching_contract_on_both_sides():
    a, row, _ = sample("logistic_regression")
    a.update(model_family="random_forest",artifact_schema="portable-tree-ensemble-v1")
    row.update(serving_model_family="random_forest",model_name="rf-b-grid-no-smote-v1")
    params = row["model_params"]
    params.update(serving_model_family="random_forest",runtime_kind=a["artifact_schema"],
                  trained_horizons=list(range(1,8)),validated_horizons=list(range(1,8)))
    assert u.classifier_supports(row,a,1)
    assert not u.classifier_supports(row,a,7)
    params.update(classification_contract=u.CLASSIFICATION_CONTRACT)
    assert not u.classifier_supports(row,a,7)
    a.update(classification_contract=u.CLASSIFICATION_CONTRACT,trained_horizons=list(range(1,8)))
    assert all(u.classifier_supports(row,a,h) for h in range(1,8))
    for bad in [dict(run_id="different"),dict(trained_horizons=[1]),dict(feature_cols=COLS[::-1]),
                dict(threshold_version="unknown"),dict(classification_contract="unsupported")]:
        assert not u.classifier_supports(row, {**a,**bad},7)
