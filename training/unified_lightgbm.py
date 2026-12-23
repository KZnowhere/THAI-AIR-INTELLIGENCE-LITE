"""Frozen residual-v2 fitting recipe from the reviewed Colab revision c09d3cf9.
Use the standard pooled types and helpers, without inheriting v6 horizon tuning.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import lightgbm as lgb
import numpy as np
import pandas as pd
from api.ml.portable_trees import (
    evaluate_lightgbm_regressor,
    export_lightgbm_regressor,
)
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    POOLED_FEATURE_VERSION,
    POOLED_REGRESSION_FAMILY,
    PipelineConfig,
)
from training.train_dual_models import (
    _regression_eligibility,
    regression_metrics,
)
from training.train_pooled_models import (
    PooledSplit,
    RegressionProvinceResult,
    TrainedTask,
    _metrics_by_horizon,
    _record_global_eligibility_context,
    _regression_baseline,
    _xy,
)

DIRECT_HORIZONS = tuple(range(1, 8))
MODEL_VERSION = "residual-dual-pm25-v2"
REGRESSION_MODEL_NAME = "lightgbm-pm25-residual-v2"


def _train_regression_batch(
    split: PooledSplit, config: PipelineConfig, n_jobs: int
) -> TrainedTask:
    province_ids = sorted(split.train["province_id"].unique())
    if province_ids != sorted(
        split.validation["province_id"].unique()
    ) or province_ids != sorted(split.test["province_id"].unique()):
        raise ValueError("regression provinces differ across chronological partitions")

    fixed_parameters = {
        "objective": "regression_l1",
        "num_leaves": 31,
        "max_depth": 7,
        "min_child_samples": 30,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
        "learning_rate": 0.025,
    }
    validation_predictions = np.full(len(split.validation), np.nan, dtype=float)
    test_predictions = np.full(len(split.test), np.nan, dtype=float)
    models: dict[str, object] = {}
    artifacts: dict[str, dict] = {}
    province_metrics: dict[str, dict] = {}
    parameters_by_province: dict[str, dict] = {}

    for province_id in province_ids:
        train_rows = split.train[split.train["province_id"] == province_id]
        validation_rows = split.validation[
            split.validation["province_id"] == province_id
        ]
        test_rows = split.test[split.test["province_id"] == province_id]
        X_train, y_train_raw = _xy(train_rows, "target_pm25")
        X_validation, y_validation_raw = _xy(validation_rows, "target_pm25")
        X_test, y_test = _xy(test_rows, "target_pm25")
        baseline_train = train_rows["pm25_mean"].to_numpy(dtype=float)
        baseline_validation = validation_rows["pm25_mean"].to_numpy(dtype=float)
        baseline_test = test_rows["pm25_mean"].to_numpy(dtype=float)
        y_train = y_train_raw - baseline_train
        y_validation = y_validation_raw - baseline_validation

        validation_model = lgb.LGBMRegressor(
            n_estimators=1000,
            random_state=config.random_seed,
            n_jobs=n_jobs,
            verbose=-1,
            **fixed_parameters,
        )
        validation_model.fit(
            X_train,
            y_train,
            eval_set=[(X_validation, y_validation)],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        raw_validation = np.asarray(validation_model.predict(X_validation), dtype=float)
        d1_validation = (
            validation_rows["forecast_horizon_days"].to_numpy(dtype=int) == 1
        )
        candidate_weights = np.linspace(0.0, 1.5, 31)
        d1_errors = np.abs(
            y_validation_raw[d1_validation][None, :]
            - baseline_validation[d1_validation][None, :]
            - candidate_weights[:, None] * raw_validation[d1_validation][None, :]
        )
        selected_weight = float(candidate_weights[np.argmin(d1_errors.mean(axis=1))])
        correction_weight = float(selected_weight) * 0.90
        local_validation_predictions = (
            baseline_validation + correction_weight * raw_validation
        )

        fit_rows = pd.concat([train_rows, validation_rows], ignore_index=True)
        X_fit, y_fit_raw = _xy(fit_rows, "target_pm25")
        baseline_fit = fit_rows["pm25_mean"].to_numpy(dtype=float)
        y_fit = y_fit_raw - baseline_fit
        n_estimators = int(validation_model.best_iteration_ or 1000)
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=config.random_seed,
            n_jobs=n_jobs,
            verbose=-1,
            **fixed_parameters,
        ).fit(X_fit, y_fit)
        raw_test = np.asarray(model.predict(X_test), dtype=float)
        local_test_predictions = baseline_test + correction_weight * raw_test
        artifact = export_lightgbm_regressor(
            model,
            POOLED_FEATURE_COLUMNS,
            feature_version=POOLED_FEATURE_VERSION,
            prediction_transform={
                "kind": "persistence_residual_blend",
                "persistence_feature": "pm25_mean",
                "correction_weight": correction_weight,
            },
        )
        portable = np.asarray(
            [evaluate_lightgbm_regressor(row, artifact) for row in X_test[:100]],
            dtype=float,
        )
        if not np.allclose(
            portable, local_test_predictions[:100], atol=1e-10, rtol=1e-10
        ):
            raise RuntimeError(
                f"portable residual LightGBM artifact differs from native predictions for {province_id}"
            )

        validation_mask = split.validation["province_id"].to_numpy() == province_id
        test_mask = split.test["province_id"].to_numpy() == province_id
        validation_predictions[validation_mask] = local_validation_predictions
        test_predictions[test_mask] = local_test_predictions
        models[province_id] = model
        artifacts[province_id] = artifact
        parameters_by_province[province_id] = {
            **fixed_parameters,
            "n_estimators": n_estimators,
            "validation_selected_correction_weight": float(selected_weight),
            "correction_weight": correction_weight,
            "selection_shrinkage": 0.90,
            "target": "target_pm25_minus_pm25_mean",
        }
        local_residuals = y_validation_raw - local_validation_predictions
        local_validation_horizons = validation_rows["forecast_horizon_days"].to_numpy(
            dtype=int
        )
        parameters_by_province[province_id]["residual_quantiles_by_horizon"] = {
            str(horizon): {
                name: float(value)
                for name, value in zip(
                    ("p10", "p50", "p90"),
                    np.quantile(
                        local_residuals[local_validation_horizons == horizon],
                        (0.10, 0.50, 0.90),
                    ),
                    strict=True,
                )
            }
            for horizon in DIRECT_HORIZONS
        }

        d1_test = test_rows["forecast_horizon_days"].to_numpy(dtype=int) == 1
        local_test_metrics = regression_metrics(
            y_test[d1_test],
            local_test_predictions[d1_test],
        )
        _, local_baseline = _regression_baseline(test_rows.loc[d1_test])
        local_test_metrics["skill_vs_persistence"] = (
            1.0 - local_test_metrics["mae"] / local_baseline["mae"]
        )
        local_validation_metrics = regression_metrics(
            y_validation_raw[d1_validation],
            local_validation_predictions[d1_validation],
        )
        local_eligible, local_reasons = _regression_eligibility(
            local_test_metrics,
            local_baseline,
            local_validation_metrics,
            config,
        )
        local_test_metrics.update(
            {
                "eligible": bool(local_eligible),
                "eligibility_reasons": local_reasons,
                "baseline": local_baseline,
                "validation": local_validation_metrics,
                "correction_weight": correction_weight,
            }
        )
        province_metrics[province_id] = local_test_metrics

    if not np.all(np.isfinite(validation_predictions)) or not np.all(
        np.isfinite(test_predictions)
    ):
        raise RuntimeError("residual LightGBM did not produce complete predictions")

    y_validation = split.validation["target_pm25"].to_numpy(dtype=float)
    validation_metrics = regression_metrics(y_validation, validation_predictions)
    _, validation_baseline = _regression_baseline(split.validation)
    validation_metrics["skill_vs_persistence"] = (
        1.0 - validation_metrics["mae"] / validation_baseline["mae"]
    )
    validation_metrics["selection"] = "per-province validation grid with 0.90 shrinkage"
    y_test = split.test["target_pm25"].to_numpy(dtype=float)
    test_all = regression_metrics(y_test, test_predictions)
    d1_mask = split.test["forecast_horizon_days"].to_numpy(dtype=int) == 1
    d1_rows = split.test.loc[d1_mask]
    d1_metrics = regression_metrics(y_test[d1_mask], test_predictions[d1_mask])
    _, baseline_d1 = _regression_baseline(d1_rows)
    d1_metrics["skill_vs_persistence"] = 1.0 - d1_metrics["mae"] / baseline_d1["mae"]
    d1_metrics["all_horizons"] = test_all
    d1_metrics["by_horizon"] = _metrics_by_horizon(
        split.test, test_predictions, task="regression"
    )
    aggregate_eligible, reasons = _regression_eligibility(
        d1_metrics,
        baseline_d1,
        validation_metrics,
        config,
    )
    failed_provinces = [
        province_id
        for province_id, metrics in province_metrics.items()
        if not metrics["eligible"]
    ]
    global_eligible = bool(aggregate_eligible and not failed_provinces)
    if failed_provinces:
        reasons = [*reasons, f"province_gate_failed:{','.join(failed_provinces)}"]
    _record_global_eligibility_context(province_metrics, global_eligible)

    residuals = y_validation - validation_predictions
    residual_quantiles: dict[str, dict[str, float]] = {}
    validation_horizons = split.validation["forecast_horizon_days"].to_numpy(dtype=int)
    for horizon in DIRECT_HORIZONS:
        values = residuals[validation_horizons == horizon]
        residual_quantiles[str(horizon)] = {
            name: float(value)
            for name, value in zip(
                ("p10", "p50", "p90"),
                np.quantile(values, (0.10, 0.50, 0.90)),
                strict=True,
            )
        }
    return TrainedTask(
        "regression",
        POOLED_REGRESSION_FAMILY,
        models,
        validation_metrics,
        d1_metrics,
        baseline_d1,
        {
            "strategy": "per_province_residual_lightgbm",
            "fixed_hyperparameters": fixed_parameters,
            "by_province": parameters_by_province,
        },
        artifacts,
        residual_quantiles,
        global_eligible,
        reasons,
        province_metrics,
        validation_predictions,
        test_predictions,
    )


def train_regression(
    split: PooledSplit,
    config: PipelineConfig,
    *,
    n_jobs: int = 2,
    province_results: Mapping[str, RegressionProvinceResult] | None = None,
    on_province_complete: Callable[[RegressionProvinceResult], None] | None = None,
) -> TrainedTask:
    """Train or resume province-local regressors and assemble one global task.

    Each province is an independent serializable unit. A caller can load prior
    ``RegressionProvinceResult`` objects from durable storage and persist new
    results through ``on_province_complete`` immediately after each province.
    """
    province_ids = sorted(split.train["province_id"].unique())
    if province_ids != sorted(
        split.validation["province_id"].unique()
    ) or province_ids != sorted(split.test["province_id"].unique()):
        raise ValueError("regression provinces differ across chronological partitions")

    completed = dict(province_results or {})
    unexpected = sorted(set(completed) - set(province_ids))
    if unexpected:
        raise ValueError(f"unexpected regression province checkpoints: {unexpected}")

    validation_predictions = np.full(len(split.validation), np.nan, dtype=float)
    test_predictions = np.full(len(split.test), np.nan, dtype=float)
    results: dict[str, RegressionProvinceResult] = {}

    for province_id in province_ids:
        validation_rows = split.validation[
            split.validation["province_id"] == province_id
        ]
        test_rows = split.test[split.test["province_id"] == province_id]
        result = completed.get(province_id)
        if result is not None:
            if result.province_id != province_id:
                raise ValueError(
                    f"regression checkpoint key {province_id} contains {result.province_id}"
                )
            if len(result.validation_predictions) != len(validation_rows):
                raise ValueError(
                    f"regression checkpoint validation rows changed for {province_id}"
                )
            if len(result.test_predictions) != len(test_rows):
                raise ValueError(
                    f"regression checkpoint test rows changed for {province_id}"
                )
            print(f"[Regression] resume completed province {province_id}", flush=True)
        else:
            local_split = PooledSplit(
                train=split.train[split.train["province_id"] == province_id].copy(),
                validation=validation_rows.copy(),
                test=test_rows.copy(),
                dropped_embargo_dates=list(split.dropped_embargo_dates),
            )
            local_task = _train_regression_batch(local_split, config, n_jobs)
            if (
                local_task.validation_predictions is None
                or local_task.test_predictions is None
            ):
                raise RuntimeError("province regression did not retain predictions")
            result = RegressionProvinceResult(
                province_id=province_id,
                model=local_task.model[province_id],
                runtime_artifact=local_task.runtime_artifact[province_id],
                parameters=local_task.parameters["by_province"][province_id],
                validation_predictions=np.asarray(
                    local_task.validation_predictions, dtype=float
                ),
                test_predictions=np.asarray(local_task.test_predictions, dtype=float),
                province_metrics=local_task.province_metrics[province_id],
            )
            if on_province_complete is not None:
                on_province_complete(result)
            print(f"[Regression] completed province {province_id}", flush=True)

        validation_mask = split.validation["province_id"].to_numpy() == province_id
        test_mask = split.test["province_id"].to_numpy() == province_id
        validation_predictions[validation_mask] = result.validation_predictions
        test_predictions[test_mask] = result.test_predictions
        results[province_id] = result

    if not np.all(np.isfinite(validation_predictions)) or not np.all(
        np.isfinite(test_predictions)
    ):
        raise RuntimeError("residual LightGBM did not produce complete predictions")

    y_validation = split.validation["target_pm25"].to_numpy(dtype=float)
    validation_metrics = regression_metrics(y_validation, validation_predictions)
    _, validation_baseline = _regression_baseline(split.validation)
    validation_metrics["skill_vs_persistence"] = (
        1.0 - validation_metrics["mae"] / validation_baseline["mae"]
    )
    validation_metrics["selection"] = "per-province validation grid with 0.90 shrinkage"
    y_test = split.test["target_pm25"].to_numpy(dtype=float)
    test_all = regression_metrics(y_test, test_predictions)
    d1_mask = split.test["forecast_horizon_days"].to_numpy(dtype=int) == 1
    d1_rows = split.test.loc[d1_mask]
    d1_metrics = regression_metrics(y_test[d1_mask], test_predictions[d1_mask])
    _, baseline_d1 = _regression_baseline(d1_rows)
    d1_metrics["skill_vs_persistence"] = 1.0 - d1_metrics["mae"] / baseline_d1["mae"]
    d1_metrics["all_horizons"] = test_all
    d1_metrics["by_horizon"] = _metrics_by_horizon(
        split.test, test_predictions, task="regression"
    )
    aggregate_eligible, reasons = _regression_eligibility(
        d1_metrics,
        baseline_d1,
        validation_metrics,
        config,
    )
    province_metrics = {
        province_id: result.province_metrics for province_id, result in results.items()
    }
    failed_provinces = [
        province_id
        for province_id, metrics in province_metrics.items()
        if not metrics["eligible"]
    ]
    global_eligible = bool(aggregate_eligible and not failed_provinces)
    if failed_provinces:
        reasons = [*reasons, f"province_gate_failed:{','.join(failed_provinces)}"]
    _record_global_eligibility_context(province_metrics, global_eligible)

    residuals = y_validation - validation_predictions
    validation_horizons = split.validation["forecast_horizon_days"].to_numpy(dtype=int)
    residual_quantiles = {
        str(horizon): {
            name: float(value)
            for name, value in zip(
                ("p10", "p50", "p90"),
                np.quantile(
                    residuals[validation_horizons == horizon],
                    (0.10, 0.50, 0.90),
                ),
                strict=True,
            )
        }
        for horizon in DIRECT_HORIZONS
    }
    return TrainedTask(
        "regression",
        POOLED_REGRESSION_FAMILY,
        {province_id: result.model for province_id, result in results.items()},
        validation_metrics,
        d1_metrics,
        baseline_d1,
        {
            "strategy": "per_province_residual_lightgbm",
            "fixed_hyperparameters": {
                key: value
                for key, value in next(iter(results.values())).parameters.items()
                if key
                not in {
                    "n_estimators",
                    "validation_selected_correction_weight",
                    "correction_weight",
                    "selection_shrinkage",
                    "target",
                    "residual_quantiles_by_horizon",
                }
            },
            "by_province": {
                province_id: result.parameters
                for province_id, result in results.items()
            },
        },
        {
            province_id: result.runtime_artifact
            for province_id, result in results.items()
        },
        residual_quantiles,
        global_eligible,
        reasons,
        province_metrics,
        validation_predictions,
        test_predictions,
    )
