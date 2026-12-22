"""Portable numeric XGBoost and standardized Logistic Regression for PM2.5.

Also embedded byte-for-byte in the Unified Colab. No native deserialization.
"""
import math
import numpy as np
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS, POOLED_FEATURE_VERSION, POOLED_PROVINCE_IDS,
)
from training.pm25_classes import THRESHOLD_VERSION

SCHEMA = "esanairligence-unified-v2"
XGB_NAME = "xgboost-pm25-residual-v1"
LR_NAME = "logistic-regression-aqi-pooled-v1"
MODELS = {
    "xgboost": (XGB_NAME, "regression", list(range(1, 8))),
    "logistic_regression": (LR_NAME, "classification", [1]),
}


def require(valid, message):
    if not valid:
        raise ValueError("Unified runtime: " + message)


CLASSIFICATION_CONTRACT = "pooled-d1-d7-v1"
CLASSIFICATION_HORIZONS = list(range(1, 8))


def _classifier_horizons(data):
    key = data.get("classification_contract")
    if key is None:
        return [1]
    require(key == CLASSIFICATION_CONTRACT, "unknown classification contract")
    return CLASSIFICATION_HORIZONS


def classifier_supports(row, artifact, horizon):
    """Never extend a legacy classifier by inferring coverage from its feature names."""
    params = row.get("model_params") or {}
    a = artifact or {}
    if not isinstance(params, dict) or not isinstance(a, dict):
        return False
    if "classification_contract" not in params and "classification_contract" not in a:
        return horizon == 1
    family = a.get("model_family")
    return (
        params.get("classification_contract") == a.get("classification_contract") == CLASSIFICATION_CONTRACT
        and params.get("trained_horizons") == a.get("trained_horizons") == CLASSIFICATION_HORIZONS
        and params.get("validated_horizons") == CLASSIFICATION_HORIZONS
        and horizon in CLASSIFICATION_HORIZONS
        and params.get("pooled_model") is True and a.get("province_id") == "ALL"
        and row.get("province_id") in POOLED_PROVINCE_IDS
        and row.get("eligibility_status") is True and row.get("evidence_status") == "validated"
        and bool(a.get("run_id")) and row.get("run_id") == a["run_id"]
        and row.get("task_type") == a.get("task_type") == "classification"
        and row.get("threshold_version") == a.get("threshold_version") == THRESHOLD_VERSION
        and row.get("feature_version") == a.get("feature_version") == POOLED_FEATURE_VERSION
        and params.get("feature_cols") == a.get("feature_cols") == list(POOLED_FEATURE_COLUMNS)
        and row.get("serving_model_family") == params.get("serving_model_family") == family
        and ((family == "random_forest" and row.get("model_name") == "rf-b-grid-no-smote-v1"
              and a.get("artifact_schema") == "portable-tree-ensemble-v1")
             or (family == "logistic_regression" and row.get("model_name") == LR_NAME
                 and a.get("artifact_schema") == SCHEMA))
    )


def _array(value, shape):
    values = np.asarray(value)
    require(values.shape == shape and values.dtype.kind in "fiu"
            and np.isfinite(values).all(), "invalid numeric array")
    return values.astype(float)


def _validate_tree(tree, width):
    left, right, index, splits = tree
    n = len(left)
    require(n and len(right) == len(index) == len(splits) == n, "tree shape")
    require(np.isfinite(_array(splits, (n,)).astype(np.float32)).all(), "tree values")
    seen = set()
    stack = [0]
    while stack:
        j = stack.pop()
        require(type(j) is int and 0 <= j < n and j not in seen, "tree edge")
        seen.add(j)
        if left[j] == -1 and right[j] == -1:
            continue
        require(type(index[j]) is int and 0 <= index[j] < width, "split index")
        stack.extend((left[j], right[j]))
    require(len(seen) == n, "unreachable nodes")


def validate_artifact(a):
    """Full validation once on decode, before admitting the object to cache."""
    require(a.get("artifact_schema") == SCHEMA, "schema")
    family = a.get("model_family")
    require(family in MODELS, "unknown family")
    _, task, horizons = MODELS[family]
    if task == "classification":
        horizons = _classifier_horizons(a)
    require(a.get("task_type") == task and a.get("trained_horizons") == horizons,
            "task/horizons")
    require(a.get("feature_version") == POOLED_FEATURE_VERSION
            and a.get("feature_cols") == list(POOLED_FEATURE_COLUMNS), "feature order")
    require(bool(a.get("run_id")), "missing run")
    width = len(POOLED_FEATURE_COLUMNS)
    if family == "xgboost":
        require(a.get("province_id") in POOLED_PROVINCE_IDS, "province")
        require(a.get("objective") == "reg:squarederror" and a.get("base_score") == 0
                and a.get("booster") == "gbtree", "unsupported booster")
        transform = a["prediction_transform"]
        require(transform.get("kind") == "persistence_residual_blend"
                and transform.get("persistence_feature") == "pm25_mean"
                and 0 <= transform["correction_weight"] <= 1.5, "residual transform")
        require(isinstance(a["trees"], list) and a["trees"], "missing trees")
        for tree in a["trees"]:
            _validate_tree(tree, width)
    else:
        require(a.get("threshold_version") == THRESHOLD_VERSION and
                a.get("province_id") == "ALL", "classifier version/scope")
        labels = a["classes"]
        require(all(type(i) is int and 1 <= i <= 5 for i in labels)
                and len(labels) >= 2 and labels == sorted(set(labels)), "class map")
        k = 1 if len(labels) == 2 else len(labels)
        _array(a["mean"], (width,))
        require((_array(a["scale"], (width,)) > 0).all(), "invalid scaler")
        _array(a["coef"], (k, width))
        _array(a["intercept"], (k,))
    return a


def validate_binding(row, artifact):
    """Recheck each registry slot, including warm and pooled cache hits."""
    params = row.get("model_params") or {}
    family = artifact["model_family"]
    name, task, horizons = MODELS[family]
    if task == "classification":
        horizons = _classifier_horizons(artifact)
        require(params.get("classification_contract") == artifact.get("classification_contract"),
                "classification contract mismatch")
    require(row.get("eligibility_status") is True and row.get("evidence_status") == "validated",
            "unapproved registry row")
    pid = row.get("province_id")
    require(pid in POOLED_PROVINCE_IDS and row.get("run_id") == artifact["run_id"]
            and artifact["province_id"] == (pid if task == "regression" else "ALL"), "run/scope")
    require(row.get("model_name") == name and row.get("task_type") == task
            and row.get("serving_model_family") == family
            and params.get("serving_model_family") == family, "registry identity")
    require(params.get("runtime_kind") == SCHEMA and params.get("trained_horizons") == horizons
            and params.get("feature_cols") == artifact["feature_cols"]
            and row.get("feature_version") == artifact["feature_version"], "registry features")
    require(row.get("runtime_artifact_format") == "json+gzip"
            and str(row.get("runtime_artifact_uri")).startswith("storage://model-artifacts/")
            and row.get("runtime_artifact_byte_size", 0) > 0, "storage contract")
    if task == "classification":
        require(row.get("threshold_version") == THRESHOLD_VERSION
                and params.get("pooled_model") is True, "classifier schema")
    else:
        require(params.get("target_strategy") == "direct_residual_from_persistence"
                and params.get("correction_weight") == artifact["prediction_transform"]["correction_weight"],
                "regression transform")


def evaluate_challenger(features, artifact):
    """Evaluate an already validated artifact with native split and class semantics."""
    a = artifact
    require(a.get("artifact_schema") == SCHEMA, "unexpected schema")
    cols = a["feature_cols"]
    x = _array(features, (len(cols),))
    require(x[cols.index("forecast_horizon_days")] in a["trained_horizons"], "untrained horizon")
    if a["model_family"] == "xgboost" and a["task_type"] == "regression":
        xf = x.astype(np.float32)
        require(np.isfinite(xf).all(), "float32 overflow")
        value = np.float32(0)
        for left, right, indices, thresholds in a["trees"]:
            j = 0
            for _ in range(len(left)):
                if left[j] == -1:
                    value += np.float32(thresholds[j])
                    break
                j = left[j] if xf[indices[j]] < np.float32(thresholds[j]) else right[j]
            else:
                raise ValueError("Malformed XGBoost tree")
        t = a["prediction_transform"]
        result = float(x[cols.index("pm25_mean")] + t["correction_weight"] * float(value))
        require(math.isfinite(result), "non-finite PM2.5")
        return result
    require(a["model_family"] == "logistic_regression"
            and a["task_type"] == "classification", "unknown classifier")
    z = (x - np.asarray(a["mean"])) / np.asarray(a["scale"])
    logits = np.asarray(a["coef"]) @ z + np.asarray(a["intercept"])
    if len(logits) == 1:
        logits = np.array([0., logits[0]])
    p = np.exp(logits - logits.max())
    p /= p.sum()
    require(np.isfinite(p).all(), "invalid probabilities")
    result = dict.fromkeys(("1", "2", "3", "4", "5"), 0.)
    for label, value in zip(a["classes"], p, strict=True):
        result[str(label)] = float(value)
    return result
