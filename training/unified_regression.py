"""Shared PM2.5 regression stages. Each instance owns a single training session."""

from __future__ import annotations

import gzip
import json
import uuid
from importlib.metadata import version as _u_version
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import training.train_pooled_models as pooled_training
import xgboost as xgb
from api.ml.portable_trees import (
    decode_artifact,
    encode_artifact,
    evaluate_lightgbm_regressor,
    evaluate_random_forest_classifier,
    export_lightgbm_regressor,
)
from training import unified_runtime as _urt
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    POOLED_FEATURE_VERSION,
)
from training.pm25_classes import THRESHOLD_VERSION
from training.train_dual_models import (
    _json_safe,
    _regression_eligibility,
    regression_metrics,
)
from training.train_pooled_models import (
    DIRECT_HORIZONS,
)
from training.unified_lightgbm import train_regression
from training.unified_runtime import evaluate_challenger


class RegressionStages:
    def _v574_expanding_walk_forward_folds(
        self, rows, n_splits, *, minimum_training_days=365, embargo_days=7
    ):
        """Expanding chronological folds with a full-year initial training window.

        The source helper intentionally permits a 30-day first fold. For v5.7.4
        stability evaluation that is too short and materially distorts the earliest
        fold, so all regression/RF/hybrid searches start with at least 365 origin
        dates when the dataset permits it.
        """
        dates = pd.Index(sorted(pd.to_datetime(rows["date"]).unique()))
        minimum_training_days = int(minimum_training_days)
        n_splits = int(n_splits)
        embargo_days = int(embargo_days)
        available = len(dates) - minimum_training_days - n_splits * embargo_days
        validation_days = available // n_splits
        if validation_days < 30:
            raise ValueError(
                f"v5.7.4 requires at least 30 validation origin dates per walk-forward fold; got {validation_days}"
            )
        initial_training_days = len(dates) - n_splits * (validation_days + embargo_days)
        if initial_training_days < minimum_training_days:
            raise RuntimeError(
                "v5.7.4 walk-forward initial training window is too short"
            )
        folds = []
        for fold_index in range(n_splits):
            train_end = initial_training_days + fold_index * (
                validation_days + embargo_days
            )
            validation_start = train_end + embargo_days
            validation_end = validation_start + validation_days
            train_dates = set(dates[:train_end])
            validation_dates = set(dates[validation_start:validation_end])
            train_rows = rows[rows["date"].isin(train_dates)].copy()
            validation_rows = rows[rows["date"].isin(validation_dates)].copy()
            if train_rows["target_date"].max() >= validation_rows["date"].min():
                raise ValueError(
                    "v5.7.4 walk-forward training target overlaps validation features"
                )
            folds.append((train_rows, validation_rows))
        return folds

    def _v574_pretest_rows(self):
        return (
            pd.concat([self.split.train, self.split.validation], ignore_index=True)
            .sort_values(["date", "province_id", "forecast_horizon_days"])
            .reset_index(drop=True)
        )

    def _v574_d1_mask(self, frame):
        return frame["forecast_horizon_days"].to_numpy(dtype=int) == 1

    def _v574_regression_horizon_mae(self, frame, predictions):
        truth = frame["target_pm25"].to_numpy(dtype=float)
        horizons = frame["forecast_horizon_days"].to_numpy(dtype=int)
        values = {}
        for horizon in DIRECT_HORIZONS:
            mask = horizons == horizon
            if np.any(mask):
                values[int(horizon)] = float(
                    np.mean(np.abs(truth[mask] - np.asarray(predictions)[mask]))
                )
        return values

    def _v574_regression_skill(self, frame, predictions, *, horizons=(1,)):
        horizon_values = frame["forecast_horizon_days"].to_numpy(dtype=int)
        mask = np.isin(horizon_values, list(horizons))
        truth = frame.loc[mask, "target_pm25"].to_numpy(dtype=float)
        persistence = frame.loc[mask, "pm25_mean"].to_numpy(dtype=float)
        candidate = np.asarray(predictions, dtype=float)[mask]
        candidate_mae = float(np.mean(np.abs(truth - candidate)))
        baseline_mae = float(np.mean(np.abs(truth - persistence)))
        return 1.0 - candidate_mae / baseline_mae if baseline_mae > 0 else 0.0

    def _v574_regression_profile_fold_cache(self, province_id, profile):
        pretest = self._v574_pretest_rows()
        folds = self._v574_expanding_walk_forward_folds(
            pretest,
            self.ROBUST_REGRESSION_CV_SPLITS,
            minimum_training_days=self.WALK_FORWARD_MIN_TRAIN_DAYS,
            embargo_days=self.POOLED_EMBARGO_DAYS,
        )
        cache = []
        model_params = {
            key: value for key, value in profile.items() if key != "profile"
        }
        for fold_index, (fold_train, fold_validation) in enumerate(folds):
            train_rows = fold_train[fold_train["province_id"] == province_id].copy()
            validation_rows = fold_validation[
                fold_validation["province_id"] == province_id
            ].copy()
            if train_rows.empty or validation_rows.empty:
                raise RuntimeError(
                    f"v5.7.4 regression fold {fold_index + 1} is empty for {province_id}"
                )
            X_train, y_train_raw = pooled_training._xy(train_rows, "target_pm25")
            X_validation, y_validation_raw = pooled_training._xy(
                validation_rows, "target_pm25"
            )
            persistence_train = train_rows["pm25_mean"].to_numpy(dtype=float)
            persistence_validation = validation_rows["pm25_mean"].to_numpy(dtype=float)
            y_train = y_train_raw - persistence_train
            y_validation = y_validation_raw - persistence_validation
            model = lgb.LGBMRegressor(
                n_estimators=1200,
                random_state=self.config.random_seed,
                n_jobs=self.U_CONFIG["n_jobs"],
                verbose=-1,
                **model_params,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_validation, y_validation)],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            raw_validation = np.asarray(model.predict(X_validation), dtype=float)
            cache.append(
                {
                    "fold_index": int(fold_index),
                    "validation_rows": validation_rows,
                    "persistence": persistence_validation,
                    "raw": raw_validation,
                    "best_iteration": int(model.best_iteration_ or 1200),
                }
            )
        return cache

    def _v574_regression_candidate_summary(
        self, province_id, profile, correction_weight, fold_cache
    ):
        fold_rows = []
        for item in fold_cache:
            validation_rows = item["validation_rows"]
            predictions = item["persistence"] + float(correction_weight) * item["raw"]
            d1_skill = self._v574_regression_skill(
                validation_rows, predictions, horizons=(1,)
            )
            long_skill = self._v574_regression_skill(
                validation_rows, predictions, horizons=(2, 3, 4, 5, 6, 7)
            )
            horizon_mae = self._v574_regression_horizon_mae(
                validation_rows, predictions
            )
            persistence_horizon_mae = self._v574_regression_horizon_mae(
                validation_rows, validation_rows["pm25_mean"].to_numpy(dtype=float)
            )
            max_long_ratio = max(
                (
                    horizon_mae[h] / max(persistence_horizon_mae[h], 1e-12)
                    for h in range(2, 8)
                )
            )
            fold_rows.append(
                {
                    "province_id": province_id,
                    "profile": profile["profile"],
                    "correction_weight": float(correction_weight),
                    "fold": int(item["fold_index"] + 1),
                    "d1_skill": float(d1_skill),
                    "long_skill": float(long_skill),
                    "max_long_horizon_mae_ratio": float(max_long_ratio),
                    "best_iteration": int(item["best_iteration"]),
                }
            )
        d1 = np.asarray([row["d1_skill"] for row in fold_rows], dtype=float)
        long_skill = np.asarray([row["long_skill"] for row in fold_rows], dtype=float)
        summary = {
            "province_id": province_id,
            "profile": profile["profile"],
            "model_params": {
                key: value for key, value in profile.items() if key != "profile"
            },
            "correction_weight": float(correction_weight),
            "folds": len(fold_rows),
            "median_d1_skill": float(np.median(d1)),
            "mean_d1_skill": float(np.mean(d1)),
            "worst_d1_skill": float(np.min(d1)),
            "strict_skill_folds": int(np.sum(d1 >= self.REGRESSION_MINIMUM_SKILL)),
            "positive_d1_folds": int(np.sum(d1 > 0.0)),
            "median_long_skill": float(np.median(long_skill)),
            "worst_long_skill": float(np.min(long_skill)),
            "median_best_iteration": int(
                max(
                    20,
                    round(
                        float(np.median([row["best_iteration"] for row in fold_rows]))
                    ),
                )
            ),
            "robust_eligible": bool(
                np.sum(d1 > 0.0) >= self.ROBUST_REGRESSION_MIN_POSITIVE_FOLDS
                and np.sum(d1 >= self.REGRESSION_MINIMUM_SKILL)
                >= self.ROBUST_REGRESSION_MIN_STRICT_FOLDS
                and (np.median(d1) >= self.ROBUST_REGRESSION_MEDIAN_D1_FLOOR)
                and (np.min(d1) >= self.ROBUST_REGRESSION_WORST_D1_FLOOR)
                and (np.median(long_skill) >= self.ROBUST_REGRESSION_LONG_MEDIAN_FLOOR)
                and (np.min(long_skill) >= self.ROBUST_REGRESSION_LONG_WORST_FLOOR)
            ),
            "fold_rows": fold_rows,
        }
        return summary

    def _v574_select_regression_candidate(self, result, province_id):
        profile_caches = {}
        candidate_summaries = []
        for profile in self.ROBUST_REGRESSION_PROFILES:
            cache = self._v574_regression_profile_fold_cache(province_id, profile)
            profile_caches[profile["profile"]] = cache
            for correction_weight in self.ROBUST_REGRESSION_CORRECTION_WEIGHTS:
                candidate_summaries.append(
                    self._v574_regression_candidate_summary(
                        province_id, profile, correction_weight, cache
                    )
                )
        reviewed_profile = next(
            (
                profile
                for profile in self.ROBUST_REGRESSION_PROFILES
                if profile["profile"] == "reviewed_baseline"
            )
        )
        reviewed_weight = float(
            result.parameters["by_province"][province_id].get("correction_weight", 0.9)
        )
        reviewed_reference = self._v574_regression_candidate_summary(
            province_id,
            reviewed_profile,
            reviewed_weight,
            profile_caches["reviewed_baseline"],
        )
        robust = [
            candidate
            for candidate in candidate_summaries
            if candidate["robust_eligible"]
        ]
        if not robust:
            return (None, reviewed_reference, candidate_summaries)
        best = max(
            robust,
            key=lambda candidate: (
                candidate["median_d1_skill"],
                candidate["worst_d1_skill"],
                candidate["mean_d1_skill"],
                candidate["median_long_skill"],
                -abs(candidate["correction_weight"] - reviewed_weight),
            ),
        )
        improves_median = (
            best["median_d1_skill"]
            >= reviewed_reference["median_d1_skill"]
            + self.ROBUST_REGRESSION_MIN_MEDIAN_GAIN_VS_REVIEWED
        )
        preserves_worst = (
            best["worst_d1_skill"]
            >= reviewed_reference["worst_d1_skill"]
            - self.ROBUST_REGRESSION_MAX_WORST_SKILL_LOSS_VS_REVIEWED
        )
        if not (improves_median and preserves_worst):
            return (None, reviewed_reference, candidate_summaries)
        return (best, reviewed_reference, candidate_summaries)

    def _v574_fit_selected_regression(self, province_id, selection):
        model_params = dict(selection["model_params"])
        n_estimators = int(selection["median_best_iteration"])
        correction_weight = float(selection["correction_weight"])
        train_rows = self.split.train[
            self.split.train["province_id"] == province_id
        ].copy()
        validation_rows = self.split.validation[
            self.split.validation["province_id"] == province_id
        ].copy()
        test_rows = self.split.test[
            self.split.test["province_id"] == province_id
        ].copy()
        X_train, y_train_raw = pooled_training._xy(train_rows, "target_pm25")
        persistence_train = train_rows["pm25_mean"].to_numpy(dtype=float)
        calibration_model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=self.config.random_seed,
            n_jobs=self.U_CONFIG["n_jobs"],
            verbose=-1,
            **model_params,
        ).fit(X_train, y_train_raw - persistence_train)
        X_validation, _ = pooled_training._xy(validation_rows, "target_pm25")
        validation_predictions = validation_rows["pm25_mean"].to_numpy(
            dtype=float
        ) + correction_weight * np.asarray(
            calibration_model.predict(X_validation), dtype=float
        )
        fit_rows = pd.concat([train_rows, validation_rows], ignore_index=True)
        X_fit, y_fit_raw = pooled_training._xy(fit_rows, "target_pm25")
        persistence_fit = fit_rows["pm25_mean"].to_numpy(dtype=float)
        final_model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=self.config.random_seed,
            n_jobs=self.U_CONFIG["n_jobs"],
            verbose=-1,
            **model_params,
        ).fit(X_fit, y_fit_raw - persistence_fit)
        X_test, _ = pooled_training._xy(test_rows, "target_pm25")
        test_predictions = test_rows["pm25_mean"].to_numpy(
            dtype=float
        ) + correction_weight * np.asarray(final_model.predict(X_test), dtype=float)
        artifact = export_lightgbm_regressor(
            final_model,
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
        if not np.allclose(portable, test_predictions[:100], atol=1e-10, rtol=1e-10):
            raise RuntimeError(
                f"v5.7.4 portable LightGBM differs from native predictions for {province_id}"
            )
        return {
            "model": final_model,
            "artifact": artifact,
            "validation_predictions": validation_predictions,
            "test_predictions": test_predictions,
            "validation_rows": validation_rows,
        }

    def _v574_recompute_regression(self, result):
        validation_predictions = np.asarray(result.validation_predictions, dtype=float)
        test_predictions = np.asarray(result.test_predictions, dtype=float)
        province_metrics = {}
        for province_id in sorted(self.selected_provinces):
            validation_mask = (
                self.split.validation["province_id"].to_numpy() == province_id
            )
            test_mask = self.split.test["province_id"].to_numpy() == province_id
            validation_rows = self.split.validation.loc[validation_mask]
            test_rows = self.split.test.loc[test_mask]
            d1_validation = self._v574_d1_mask(validation_rows)
            d1_test = self._v574_d1_mask(test_rows)
            local_validation = regression_metrics(
                validation_rows.loc[d1_validation, "target_pm25"].to_numpy(dtype=float),
                validation_predictions[validation_mask][d1_validation],
            )
            local_test = regression_metrics(
                test_rows.loc[d1_test, "target_pm25"].to_numpy(dtype=float),
                test_predictions[test_mask][d1_test],
            )
            _, local_baseline = pooled_training._regression_baseline(
                test_rows.loc[d1_test]
            )
            local_test["skill_vs_persistence"] = (
                1.0 - local_test["mae"] / local_baseline["mae"]
                if local_baseline["mae"] > 0
                else 0.0
            )
            local_eligible, local_reasons = _regression_eligibility(
                local_test, local_baseline, local_validation, self.config
            )
            local_test.update(
                {
                    "eligible": bool(local_eligible),
                    "eligibility_reasons": local_reasons,
                    "baseline": local_baseline,
                    "validation": local_validation,
                    "correction_weight": result.parameters["by_province"][
                        province_id
                    ].get("correction_weight"),
                    "robust_tuning": result.parameters.get("v5_7_4_robust_tuning", {})
                    .get("province", {})
                    .get(province_id, {}),
                }
            )
            province_metrics[province_id] = local_test
        y_validation = self.split.validation["target_pm25"].to_numpy(dtype=float)
        validation_metrics = regression_metrics(y_validation, validation_predictions)
        _, validation_baseline = pooled_training._regression_baseline(
            self.split.validation
        )
        validation_metrics["skill_vs_persistence"] = (
            1.0 - validation_metrics["mae"] / validation_baseline["mae"]
        )
        validation_metrics["selection"] = (
            "walk_forward_pretest_candidate_selection; validation_used_for_calibration_report_only"
        )
        y_test = self.split.test["target_pm25"].to_numpy(dtype=float)
        test_all = regression_metrics(y_test, test_predictions)
        d1_mask = self._v574_d1_mask(self.split.test)
        d1_rows = self.split.test.loc[d1_mask]
        d1_metrics = regression_metrics(y_test[d1_mask], test_predictions[d1_mask])
        _, baseline_d1 = pooled_training._regression_baseline(d1_rows)
        d1_metrics["skill_vs_persistence"] = (
            1.0 - d1_metrics["mae"] / baseline_d1["mae"]
        )
        d1_metrics["all_horizons"] = test_all
        d1_metrics["by_horizon"] = pooled_training._metrics_by_horizon(
            self.split.test, test_predictions, task="regression"
        )
        aggregate_eligible, reasons = _regression_eligibility(
            d1_metrics, baseline_d1, validation_metrics, self.config
        )
        failed_provinces = [
            province_id
            for province_id, metrics in province_metrics.items()
            if not metrics["eligible"]
        ]
        global_eligible = bool(aggregate_eligible and (not failed_provinces))
        if failed_provinces:
            reasons = [*reasons, f"province_gate_failed:{','.join(failed_provinces)}"]
        pooled_training._record_global_eligibility_context(
            province_metrics, global_eligible
        )
        residuals = y_validation - validation_predictions
        validation_horizons = self.split.validation["forecast_horizon_days"].to_numpy(
            dtype=int
        )
        residual_quantiles = {}
        for horizon in DIRECT_HORIZONS:
            values = residuals[validation_horizons == horizon]
            residual_quantiles[str(horizon)] = {
                name: float(value)
                for name, value in zip(
                    ("p10", "p50", "p90"),
                    np.quantile(values, (0.1, 0.5, 0.9)),
                    strict=True,
                )
            }
        result.validation_predictions = validation_predictions
        result.test_predictions = test_predictions
        result.validation_metrics = validation_metrics
        result.test_metrics = d1_metrics
        result.baseline_metrics = baseline_d1
        result.province_metrics = province_metrics
        result.residual_quantiles_by_horizon = residual_quantiles
        result.global_eligible = global_eligible
        result.global_reasons = reasons
        result.parameters["strategy"] = (
            "per_province_residual_lightgbm_with_walk_forward_robust_tuning"
        )
        return result

    def _apply_walkforward_regression_tuning(self, result):
        if not self.ROBUST_REGRESSION_TUNING_ENABLED:
            return result
        state = result.parameters.setdefault("v5_7_4_robust_tuning", {})
        if (
            state.get("revision") == self.TARGETED_TUNING_REVISION
            and state.get("split_fingerprint") == self.training_split_fingerprint
            and state.get("completed")
        ):
            print(
                {
                    "robust_regression_tuning": "already_completed",
                    "revision": self.TARGETED_TUNING_REVISION,
                }
            )
            return result
        state.clear()
        state.update(
            {
                "revision": self.TARGETED_TUNING_REVISION,
                "split_fingerprint": self.training_split_fingerprint,
                "selection_data": "train_plus_validation_walk_forward_only",
                "current_run_test_used_for_candidate_selection": False,
                "target_provinces": list(self.TARGETED_REGRESSION_PROVINCES),
                "cv_splits": int(self.ROBUST_REGRESSION_CV_SPLITS),
                "minimum_positive_folds": int(
                    self.ROBUST_REGRESSION_MIN_POSITIVE_FOLDS
                ),
                "minimum_strict_skill_folds": int(
                    self.ROBUST_REGRESSION_MIN_STRICT_FOLDS
                ),
                "median_d1_skill_floor": float(self.ROBUST_REGRESSION_MEDIAN_D1_FLOOR),
                "worst_d1_floor": float(self.ROBUST_REGRESSION_WORST_D1_FLOOR),
                "long_median_floor": float(self.ROBUST_REGRESSION_LONG_MEDIAN_FLOOR),
                "long_worst_floor": float(self.ROBUST_REGRESSION_LONG_WORST_FLOOR),
                "minimum_median_gain_vs_reviewed": float(
                    self.ROBUST_REGRESSION_MIN_MEDIAN_GAIN_VS_REVIEWED
                ),
                "province": {},
                "completed": False,
            }
        )
        validation_predictions = np.asarray(
            result.validation_predictions, dtype=float
        ).copy()
        test_predictions = np.asarray(result.test_predictions, dtype=float).copy()
        diagnostic_rows = []
        for province_id in self.TARGETED_REGRESSION_PROVINCES:
            selection, reviewed_reference, candidates = (
                self._v574_select_regression_candidate(result, province_id)
            )
            for candidate in candidates:
                for fold_row in candidate["fold_rows"]:
                    diagnostic_rows.append(
                        {
                            **fold_row,
                            "robust_eligible": candidate["robust_eligible"],
                            "candidate_median_d1_skill": candidate["median_d1_skill"],
                            "candidate_worst_d1_skill": candidate["worst_d1_skill"],
                            "candidate_median_long_skill": candidate[
                                "median_long_skill"
                            ],
                        }
                    )
            province_state = {
                "attempted": True,
                "selected": False,
                "selected_profile": "reviewed_baseline_checkpoint",
                "reviewed_reference": {
                    key: value
                    for key, value in reviewed_reference.items()
                    if key != "fold_rows"
                },
            }
            state["province"][province_id] = province_state
            if selection is None:
                province_state["reason"] = (
                    "no_walk_forward_candidate_improved_reviewed_reference_with_robust_guards"
                )
                print(
                    {
                        "robust_regression": province_id,
                        "selected": False,
                        "reason": province_state["reason"],
                        "reviewed_median_d1_skill": reviewed_reference[
                            "median_d1_skill"
                        ],
                        "reviewed_worst_d1_skill": reviewed_reference["worst_d1_skill"],
                    }
                )
                continue
            fitted = self._v574_fit_selected_regression(province_id, selection)
            validation_mask = (
                self.split.validation["province_id"].to_numpy() == province_id
            )
            test_mask = self.split.test["province_id"].to_numpy() == province_id
            validation_predictions[validation_mask] = np.asarray(
                fitted["validation_predictions"], dtype=float
            )
            test_predictions[test_mask] = np.asarray(
                fitted["test_predictions"], dtype=float
            )
            result.model[province_id] = fitted["model"]
            result.runtime_artifact[province_id] = fitted["artifact"]
            validation_rows = fitted["validation_rows"]
            local_residuals = (
                validation_rows["target_pm25"].to_numpy(dtype=float)
                - fitted["validation_predictions"]
            )
            local_horizons = validation_rows["forecast_horizon_days"].to_numpy(
                dtype=int
            )
            local_quantiles = {
                str(horizon): {
                    name: float(value)
                    for name, value in zip(
                        ("p10", "p50", "p90"),
                        np.quantile(
                            local_residuals[local_horizons == horizon], (0.1, 0.5, 0.9)
                        ),
                        strict=True,
                    )
                }
                for horizon in DIRECT_HORIZONS
            }
            result.parameters["by_province"][province_id] = {
                **selection["model_params"],
                "profile": selection["profile"],
                "n_estimators": int(selection["median_best_iteration"]),
                "correction_weight": float(selection["correction_weight"]),
                "target": "target_pm25_minus_pm25_mean",
                "selection": "walk_forward_robust_d1_skill_with_d2_d7_guards",
                "residual_quantiles_by_horizon": local_quantiles,
            }
            province_state.update(
                {
                    "selected": True,
                    "selected_profile": selection["profile"],
                    "correction_weight": float(selection["correction_weight"]),
                    "median_best_iteration": int(selection["median_best_iteration"]),
                    "median_d1_skill": float(selection["median_d1_skill"]),
                    "mean_d1_skill": float(selection["mean_d1_skill"]),
                    "worst_d1_skill": float(selection["worst_d1_skill"]),
                    "strict_skill_folds": int(selection["strict_skill_folds"]),
                    "positive_d1_folds": int(selection["positive_d1_folds"]),
                    "median_long_skill": float(selection["median_long_skill"]),
                    "worst_long_skill": float(selection["worst_long_skill"]),
                    "robust_eligible": bool(selection["robust_eligible"]),
                    "median_gain_vs_reviewed": float(
                        selection["median_d1_skill"]
                        - reviewed_reference["median_d1_skill"]
                    ),
                    "worst_skill_delta_vs_reviewed": float(
                        selection["worst_d1_skill"]
                        - reviewed_reference["worst_d1_skill"]
                    ),
                }
            )
            print(
                {
                    "robust_regression": province_id,
                    "selected": True,
                    "profile": selection["profile"],
                    "correction_weight": selection["correction_weight"],
                    "median_d1_skill": selection["median_d1_skill"],
                    "worst_d1_skill": selection["worst_d1_skill"],
                    "median_gain_vs_reviewed": province_state[
                        "median_gain_vs_reviewed"
                    ],
                }
            )
        result.validation_predictions = validation_predictions
        result.test_predictions = test_predictions
        self._v574_recompute_regression(result)
        state["completed"] = True
        self.robust_regression_cv_diagnostics = pd.DataFrame(diagnostic_rows)
        return result

    def _v574_profile_by_name(self, profile_name):
        for profile in self.ROBUST_REGRESSION_PROFILES:
            if profile["profile"] == profile_name:
                return profile
        raise KeyError(f"Unknown regression profile: {profile_name}")

    def _v574_fit_fixed_regression_champion(self, province_id, champion):
        profile = self._v574_profile_by_name(champion["profile"])
        model_params = {
            key: value for key, value in profile.items() if key != "profile"
        }
        n_estimators = int(champion["n_estimators"])
        correction_weight = float(champion["correction_weight"])
        train_rows = self.split.train[
            self.split.train["province_id"] == province_id
        ].copy()
        validation_rows = self.split.validation[
            self.split.validation["province_id"] == province_id
        ].copy()
        test_rows = self.split.test[
            self.split.test["province_id"] == province_id
        ].copy()
        X_train, y_train_raw = pooled_training._xy(train_rows, "target_pm25")
        baseline_train = train_rows["pm25_mean"].to_numpy(dtype=float)
        calibration_model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=self.config.random_seed,
            n_jobs=self.U_CONFIG["n_jobs"],
            verbose=-1,
            **model_params,
        ).fit(X_train, y_train_raw - baseline_train)
        X_validation, _ = pooled_training._xy(validation_rows, "target_pm25")
        validation_predictions = validation_rows["pm25_mean"].to_numpy(
            dtype=float
        ) + correction_weight * np.asarray(
            calibration_model.predict(X_validation), dtype=float
        )
        fit_rows = pd.concat([train_rows, validation_rows], ignore_index=True)
        X_fit, y_fit_raw = pooled_training._xy(fit_rows, "target_pm25")
        baseline_fit = fit_rows["pm25_mean"].to_numpy(dtype=float)
        final_model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            random_state=self.config.random_seed,
            n_jobs=self.U_CONFIG["n_jobs"],
            verbose=-1,
            **model_params,
        ).fit(X_fit, y_fit_raw - baseline_fit)
        X_test, _ = pooled_training._xy(test_rows, "target_pm25")
        test_predictions = test_rows["pm25_mean"].to_numpy(
            dtype=float
        ) + correction_weight * np.asarray(final_model.predict(X_test), dtype=float)
        artifact = export_lightgbm_regressor(
            final_model,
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
        if not np.allclose(portable, test_predictions[:100], atol=1e-10, rtol=1e-10):
            raise RuntimeError(
                f"v5.7.4 frozen champion parity failed for {province_id}"
            )
        return {
            "model": final_model,
            "artifact": artifact,
            "validation_predictions": validation_predictions,
            "test_predictions": test_predictions,
            "validation_rows": validation_rows,
            "model_params": model_params,
            "n_estimators": n_estimators,
            "correction_weight": correction_weight,
        }

    def _v574_apply_frozen_regression_champions(self, result):
        if not self.FROZEN_REGRESSION_CHAMPIONS:
            return result
        validation_predictions = np.asarray(
            result.validation_predictions, dtype=float
        ).copy()
        test_predictions = np.asarray(result.test_predictions, dtype=float).copy()
        frozen_state = result.parameters.setdefault("v5_7_4_frozen_champions", {})
        frozen_state.clear()
        frozen_state.update(
            {
                "source": "previous_v5.7.3_pretest_selected_champions",
                "prior_evaluation_used_to_freeze": True,
                "current_run_test_used_for_selection": False,
                "province": {},
            }
        )
        for province_id, champion in self.FROZEN_REGRESSION_CHAMPIONS.items():
            fitted = self._v574_fit_fixed_regression_champion(province_id, champion)
            validation_mask = (
                self.split.validation["province_id"].to_numpy() == province_id
            )
            test_mask = self.split.test["province_id"].to_numpy() == province_id
            validation_predictions[validation_mask] = fitted["validation_predictions"]
            test_predictions[test_mask] = fitted["test_predictions"]
            result.model[province_id] = fitted["model"]
            result.runtime_artifact[province_id] = fitted["artifact"]
            validation_rows = fitted["validation_rows"]
            local_residuals = (
                validation_rows["target_pm25"].to_numpy(dtype=float)
                - fitted["validation_predictions"]
            )
            local_horizons = validation_rows["forecast_horizon_days"].to_numpy(
                dtype=int
            )
            local_quantiles = {
                str(horizon): {
                    name: float(value)
                    for name, value in zip(
                        ("p10", "p50", "p90"),
                        np.quantile(
                            local_residuals[local_horizons == horizon], (0.1, 0.5, 0.9)
                        ),
                        strict=True,
                    )
                }
                for horizon in DIRECT_HORIZONS
            }
            result.parameters["by_province"][province_id] = {
                **fitted["model_params"],
                "profile": champion["profile"],
                "n_estimators": fitted["n_estimators"],
                "correction_weight": fitted["correction_weight"],
                "target": "target_pm25_minus_pm25_mean",
                "selection": "frozen_v5_7_3_pretest_champion",
                "residual_quantiles_by_horizon": local_quantiles,
            }
            frozen_state["province"][province_id] = {**champion, "applied": True}
        result.validation_predictions = validation_predictions
        result.test_predictions = test_predictions
        return self._v574_recompute_regression(result)

    def _v575_float(self, value, default=float("nan")):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) else default

    def _v575_strict_regression_candidate(self, metrics):
        skill = self._v575_float(metrics.get("skill_vs_persistence"))
        mae = self._v575_float(metrics.get("mae"))
        baseline = metrics.get("baseline") or {}
        baseline_mae = self._v575_float(baseline.get("mae"))
        test_rows = int(metrics.get("test_rows") or 0)
        reasons = []
        if not np.isfinite(skill):
            reasons.append("skill_non_finite")
        elif skill < self.REGRESSION_MINIMUM_SKILL:
            reasons.append(
                f"skill_below_threshold:{skill:.6f}<{self.REGRESSION_MINIMUM_SKILL:.6f}"
            )
        if self.HYSTERESIS_REQUIRE_MAE_BELOW_PERSISTENCE:
            if not np.isfinite(mae) or not np.isfinite(baseline_mae):
                reasons.append("mae_or_baseline_non_finite")
            elif mae >= baseline_mae:
                reasons.append(
                    f"mae_not_below_persistence:{mae:.6f}>={baseline_mae:.6f}"
                )
        if test_rows < self.FULL_YEAR_HOLDOUT_DAYS:
            reasons.append(
                f"insufficient_test_rows:{test_rows}<{self.FULL_YEAR_HOLDOUT_DAYS}"
            )
        return {
            "strict_pass": not reasons,
            "skill": skill,
            "mae": mae,
            "baseline_mae": baseline_mae,
            "test_rows": test_rows,
            "reasons": reasons or ["eligible"],
        }

    def _u_check(self, *phases):
        s = self._U_SESSION
        if (
            not s
            or s["token"] != self._U_TOKEN
            or s["run_id"] != self.FRESH_RF_RUN_ID
            or (s["path"] != self.FRESH_RF_OUTPUT)
        ):
            raise RuntimeError("Stale run. Execute Cells 12–17 in order.")
        if (
            self.U_CONFIG != self._u_cfg()
            or s["config"] != self._u_sha(self._u_json(self.U_CONFIG).encode())
            or s["split"] != self.training_split_fingerprint
        ):
            raise RuntimeError(
                "Training configuration or split changed. Start a fresh PREVIEW."
            )
        if phases and s["phase"] not in phases:
            raise RuntimeError(
                "Out of order or repeated fit. Start again from Cell 13."
            )
        return s

    def _u_X(self, f):
        x = f.loc[:, self.U_COLS].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite features")
        return x

    def _u_native_prob(self, model, X):
        prob = np.zeros((len(X), 5))
        labels = np.asarray(model.classes_, int)
        if not set(labels) <= set(self.U_LABELS):
            raise ValueError("Invalid class schema")
        prob[:, labels - 1] = model.predict_proba(X)
        if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1):
            raise ValueError("Invalid classifier output")
        return prob

    def _u_save(self, name, model, artifact, X, expected):
        folder = self.U_PRIVATE / name
        folder.mkdir(parents=True, exist_ok=True)
        isreg = artifact["task_type"] == "regression"
        if not isreg:
            if set(X[:, self.U_COLS.index(self.U_H)]) != set(self.U_HORIZONS):
                raise RuntimeError(
                    "Missing classification horizon in runtime verification"
                )
            artifact.update(
                classification_contract=_urt.CLASSIFICATION_CONTRACT,
                run_id=self.FRESH_RF_RUN_ID,
                province_id="ALL",
                trained_horizons=list(self.U_HORIZONS),
            )
        joblib.dump(model, folder / "model.joblib", compress=2)
        if artifact["model_family"] in ("lightgbm", "random_forest"):
            blob = encode_artifact(artifact)
            check = decode_artifact(blob)
            fn = (
                evaluate_lightgbm_regressor
                if isreg
                else evaluate_random_forest_classifier
            )
        else:
            artifact.update(
                artifact_schema=_urt.SCHEMA,
                run_id=self.FRESH_RF_RUN_ID,
                trained_horizons=list(range(1, 8)) if isreg else list(self.U_HORIZONS),
                province_id=name.split("/")[1] if isreg else "ALL",
            )
            blob = encode_artifact(artifact)
            check = _urt.validate_artifact(json.loads(gzip.decompress(blob)))
            fn = evaluate_challenger
        if (
            list(check["feature_cols"]) != self.U_COLS
            or check["feature_version"] != POOLED_FEATURE_VERSION
        ):
            raise ValueError("Feature contract changed")
        portable = [fn(row, check) for row in X]
        if not isreg:
            portable = [[p[str(k)] for k in self.U_LABELS] for p in portable]
        if not np.allclose(
            expected, portable, rtol=1e-06, atol=1e-05 if isreg else 1e-08
        ):
            raise RuntimeError("Native/portable predictions differ for " + name)
        self._U_FITS[name] = (model, artifact)
        (folder / "runtime.json.gz").write_bytes(blob)
        self.U_INVENTORY[name] = {
            "family": artifact["model_family"],
            "parity_rows": len(X),
            "parity_horizons": sorted(
                set(X[:, self.U_COLS.index(self.U_H)].astype(int).tolist())
            ),
            "max_abs_error": float(
                np.max(np.abs(np.asarray(expected) - np.asarray(portable)))
            ),
            "runtime_bytes": len(blob),
            "schema": artifact["artifact_schema"],
            "runtime_sha256": self._u_sha(blob),
            "native_sha256": self._u_sha((folder / "model.joblib").read_bytes()),
        }

    def _u_xgb_artifact(self, model, weight):
        raw = json.loads(model.get_booster().save_raw(raw_format="json"))["learner"]
        if (
            raw["gradient_booster"]["name"] != "gbtree"
            or raw["objective"]["name"] != "reg:squarederror"
        ):
            raise ValueError("Unsupported XGB objective")
        if float(str(raw["learner_model_param"]["base_score"]).strip("[]")) != 0:
            raise ValueError("XGB bias changed")
        trees = []
        for t in raw["gradient_booster"]["model"]["trees"]:
            if any(t["split_type"]):
                raise ValueError("Categorical splits unsupported")
            trees.append(
                [
                    t[k]
                    for k in (
                        "left_children",
                        "right_children",
                        "split_indices",
                        "split_conditions",
                    )
                ]
            )
        return dict(
            artifact_schema=_urt.SCHEMA,
            task_type="regression",
            objective="reg:squarederror",
            booster="gbtree",
            base_score=0.0,
            model_family="xgboost",
            feature_cols=self.U_COLS,
            feature_version=POOLED_FEATURE_VERSION,
            trees=trees,
            prediction_transform={
                "kind": "persistence_residual_blend",
                "persistence_feature": self.U_M,
                "correction_weight": weight,
            },
        )

    def _u_reg_model(self, family, params):
        common = dict(
            n_jobs=self.U_CONFIG["n_jobs"], random_state=self.U_CONFIG["seed"]
        )
        if family == self.U_LGB:
            return lgb.LGBMRegressor(
                objective="regression_l1",
                verbosity=-1,
                reg_lambda=2.0,
                subsample=0.9,
                colsample_bytree=0.9,
                **common,
                **params,
            )
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            base_score=0.0,
            booster="gbtree",
            tree_method="hist",
            **common,
            **params,
        )

    def _u_reg_grid(self, train, pid):
        p = self.U_CONFIG["xgb"]
        if self.XGB_TUNING == "FIXED":
            return dict(p)
        dates = np.sort(pd.to_datetime(train.date).unique())
        days = min(90, (len(dates) - 365 - 28) // 4)
        if days < 21:
            raise ValueError("Need at least 4 purged training folds")
        X = self._u_X(train)
        y = (train[self.U_Y] - train[self.U_M]).to_numpy(float)
        scores = []
        for factor in [1.0, 0.5, 1.5, 0.75][: self.U_CONFIG["grid_size"]]:
            param = dict(p, n_estimators=max(1, round(p["n_estimators"] * factor)))
            losses = []
            for i in range(4):
                end = len(dates) - (4 - i) * (days + 7)
                fit = train.date.isin(dates[:end]).to_numpy()
                val = train.date.isin(dates[end + 7 : end + 7 + days]).to_numpy()
                if not (
                    fit.any()
                    and val.any()
                    and (train.target_date[fit].max() < train.date[val].min())
                ):
                    raise ValueError("XGB temporal overlap")
                estimator = self._u_reg_model(self.U_XGB, param).fit(X[fit], y[fit])
                losses.append(
                    float(np.mean(np.abs(estimator.predict(X[val]) - y[val])))
                )
            scores.append((float(np.mean(losses)), param))
            self.U_TUNING.append(
                dict(
                    model=self.U_XGB,
                    province=pid,
                    parameter="n_estimators",
                    value=param["n_estimators"],
                    metric="train_cv_residual_mae",
                    score=scores[-1][0],
                    folds=losses,
                )
            )
        return min(scores, key=lambda v: v[0])[1]

    def _u_reg_pair(self, family, params, tr, va, te):
        X = self._u_X(tr)
        y = (tr[self.U_Y] - tr[self.U_M]).to_numpy(float)
        V = self._u_X(va)
        yv = (va[self.U_Y] - va[self.U_M]).to_numpy(float)
        estimator = self._u_reg_model(family, params).fit(X, y)
        raw = np.asarray(estimator.predict(V), float)
        d1 = va[self.U_H].eq(1).to_numpy()
        weights = np.linspace(0.0, 1.5, 31)
        mae = np.abs(yv[d1] - weights[:, None] * raw[d1]).mean(axis=1)
        weight = float(0.9 * weights[mae.argmin()])
        pred = va[self.U_M].to_numpy(float) + weight * raw
        final = self._u_reg_model(family, params).fit(np.vstack([X, V]), np.r_[y, yv])
        out = te[self.U_M].to_numpy(float) + weight * final.predict(self._u_X(te))
        transform = dict(
            kind="persistence_residual_blend",
            persistence_feature=self.U_M,
            correction_weight=weight,
        )
        artifact = (
            self._u_xgb_artifact(final, weight)
            if family == self.U_XGB
            else export_lightgbm_regressor(
                final,
                self.U_COLS,
                feature_version=POOLED_FEATURE_VERSION,
                prediction_transform=transform,
            )
        )
        q = {
            str(h): np.quantile(
                (va[self.U_Y].to_numpy() - pred)[va[self.U_H].eq(h).to_numpy()],
                [0.1, 0.5, 0.9],
            ).tolist()
            for h in range(1, 8)
        }
        return (
            pred,
            out,
            final,
            artifact,
            dict(params, correction_weight=weight, validation_residual_p10_p50_p90=q),
        )

    def _u_train_reg(self):
        predictions = {
            part: {m: np.full(len(frame), np.nan) for m in self.U_REG}
            for part, frame in self.U_SPLITS.items()
        }
        for part, frame in self.U_SPLITS.items():
            predictions[part][self.U_BASE] = frame[self.U_M].to_numpy(float)
            if self.LIGHTGBM_PROFILE == "FROZEN":
                source = (
                    self.regression.validation_predictions
                    if part == "validation"
                    else self.regression.test_predictions
                )
                predictions[part][self.U_LGB] = np.asarray(source, dtype=float).copy()
        settings = {}
        for pid in self.U_PROVINCES:
            tr = self.split.train[self.split.train[self.U_P].eq(pid)]
            va = self.split.validation[self.split.validation[self.U_P].eq(pid)]
            te = self.split.test[self.split.test[self.U_P].eq(pid)]
            for frame in (tr, va, te):
                if (
                    set(frame[self.U_H]) != set(range(1, 8))
                    or frame.duplicated(["date", self.U_H]).any()
                ):
                    raise ValueError("Invalid horizon keys for " + pid)
            settings[pid] = {}
            for name in (self.U_LGB, self.U_XGB):
                if name == self.U_LGB and self.LIGHTGBM_PROFILE == "FROZEN":
                    fitted = self.regression.model[pid]
                    art = self.regression.runtime_artifact[pid]
                    conf = self.regression.parameters["by_province"][pid]
                    exp = predictions["historical_test"][name][
                        self.split.test[self.U_P].eq(pid).to_numpy()
                    ]
                else:
                    params = (
                        self._u_reg_grid(tr, pid)
                        if name == self.U_XGB
                        else self.U_CONFIG["lightgbm"]
                    )
                    val, exp, fitted, art, conf = self._u_reg_pair(
                        name, params, tr, va, te
                    )
                    for k, arr in zip(self.U_PARTS, (val, exp)):
                        predictions[k][name][
                            self.U_SPLITS[k][self.U_P].eq(pid).to_numpy()
                        ] = arr
                sample = np.unique(np.linspace(0, len(te) - 1, 64, dtype=int))
                self._u_save(
                    "regression/" + pid + "/" + name,
                    fitted,
                    art,
                    self._u_X(te.iloc[sample]),
                    exp[sample],
                )
                settings[pid][name] = _json_safe(conf)
            print("Regression complete", pid, flush=True)
        if not all(
            (
                np.isfinite(a).all()
                for part in predictions.values()
                for a in part.values()
            )
        ):
            raise ValueError("Missing or nonfinite predictions")
        return (predictions, settings)

    def train_regression(
        self,
    ):
        self.ROBUST_REGRESSION_PROFILES = (
            {
                "profile": "reviewed_baseline",
                "objective": "regression_l1",
                "num_leaves": 31,
                "max_depth": 7,
                "min_child_samples": 30,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 2.0,
                "learning_rate": 0.025,
            },
            {
                "profile": "balanced_capacity",
                "objective": "regression_l1",
                "num_leaves": 39,
                "max_depth": 7,
                "min_child_samples": 24,
                "subsample": 0.92,
                "colsample_bytree": 0.9,
                "reg_lambda": 2.5,
                "reg_alpha": 0.05,
                "learning_rate": 0.022,
            },
            {
                "profile": "smooth_generalization",
                "objective": "regression_l1",
                "num_leaves": 25,
                "max_depth": 6,
                "min_child_samples": 42,
                "subsample": 0.95,
                "colsample_bytree": 0.88,
                "reg_lambda": 4.0,
                "reg_alpha": 0.1,
                "learning_rate": 0.025,
            },
            {
                "profile": "responsive_regularized",
                "objective": "huber",
                "alpha": 0.85,
                "num_leaves": 31,
                "max_depth": 7,
                "min_child_samples": 28,
                "subsample": 0.9,
                "colsample_bytree": 0.92,
                "reg_lambda": 3.0,
                "reg_alpha": 0.08,
                "learning_rate": 0.025,
            },
            {
                "profile": "conservative_regularized",
                "objective": "regression_l1",
                "num_leaves": 21,
                "max_depth": 5,
                "min_child_samples": 50,
                "subsample": 0.95,
                "colsample_bytree": 0.85,
                "reg_lambda": 6.0,
                "reg_alpha": 0.15,
                "learning_rate": 0.02,
            },
            {
                "profile": "shallow_smooth",
                "objective": "regression_l1",
                "num_leaves": 15,
                "max_depth": 4,
                "min_child_samples": 60,
                "subsample": 0.98,
                "colsample_bytree": 0.82,
                "reg_lambda": 8.0,
                "reg_alpha": 0.2,
                "learning_rate": 0.018,
            },
        )
        self.ROBUST_REGRESSION_CORRECTION_WEIGHTS = tuple(
            (float(value) for value in np.linspace(0.25, 0.85, 25))
        )
        self.ROBUST_REGRESSION_MIN_POSITIVE_FOLDS = 6
        self.ROBUST_REGRESSION_WORST_D1_FLOOR = 0.0
        self.ROBUST_REGRESSION_LONG_MEDIAN_FLOOR = 0.0
        self.ROBUST_REGRESSION_LONG_WORST_FLOOR = -0.01
        self.ROBUST_REGRESSION_MIN_MEDIAN_GAIN_VS_REVIEWED = 0.002
        self.ROBUST_REGRESSION_MAX_WORST_SKILL_LOSS_VS_REVIEWED = 0.0
        if (
            self.WORKFLOW_MODE != "PREVIEW"
            or self._U_SESSION is not None
            or self.U_CONFIG != self._u_cfg()
            or (self.training_split_fingerprint != self._split_fingerprint(self.split))
        ):
            raise RuntimeError("Configure a fresh preview on an unchanged split")
        self.FRESH_RF_RUN_ID = str(uuid.uuid4())
        self.FRESH_RF_OUTPUT = self.root / self.FRESH_RF_RUN_ID
        self.FRESH_RF_OUTPUT.mkdir(parents=True, exist_ok=False)
        self.regression = train_regression(
            self.split, self.config, n_jobs=self.U_CONFIG["n_jobs"]
        )
        self.regression = self._v574_apply_frozen_regression_champions(self.regression)
        self.regression = self._apply_walkforward_regression_tuning(self.regression)
        self._U_SESSION = dict(
            token=self._U_TOKEN,
            run_id=self.FRESH_RF_RUN_ID,
            path=self.FRESH_RF_OUTPUT,
            config=self.U_CONFIG_SHA,
            split=self.training_split_fingerprint,
            phase="fitting",
            original_regression=self.regression,
        )
        self.U_ROOT = Path(self.FRESH_RF_OUTPUT)
        self.U_PRIVATE = self.U_ROOT / "models"
        self.U_REPORT = self.U_ROOT / "comparison"
        self.U_PRIVATE.mkdir(exist_ok=False)
        self.U_REPORT.mkdir(exist_ok=False)
        self.U_PARTS = ("validation", "historical_test")
        self.U_SPLITS = {
            "validation": self.split.validation,
            "historical_test": self.split.test,
        }
        self.U_H = "forecast_horizon_days"
        self.U_P = "province_id"
        self.U_Y = "target_pm25"
        self.U_CC = "target_air_quality_class"
        self.U_M = "pm25_mean"
        self.U_TUNING = []
        self.U_INVENTORY = {}
        self._U_FITS = {}
        self.U_SPEC = {
            "run_id": self.FRESH_RF_RUN_ID,
            "configuration": self.U_CONFIG,
            "config_sha256": self.U_CONFIG_SHA,
            "split_sha256": self.training_split_fingerprint,
            "source_archive": self._REVIEWED_SOURCE_ARCHIVE_SHA256,
            "reviewed_module_commit": self.APPROVED_CODE_SHA,
            "pipeline_version": self.NOTEBOOK_VERSION,
            "unified_runtime_sha256": self._U_RUNTIME_SHA,
            "data_fingerprint": self.canonical_reconciliation_summary.get(
                "semantic_dataset_fingerprint"
            ),
            "feature_version": POOLED_FEATURE_VERSION,
            "feature_cols": self.U_COLS,
            "threshold_version": THRESHOLD_VERSION,
            "source_reference": "Open-Meteo/CAMS, not independent ground-station data",
            "versions": {
                k: _u_version(k)
                for k in ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib")
            },
            "historical_test_independent": False,
            "training_end": str(self.split.train.date.max()),
            "validation_start": str(self.split.validation.date.min()),
            "validation_end": str(self.split.validation.date.max()),
            "historical_start": str(self.split.test.date.min()),
            "historical_end": str(self.split.test.date.max()),
            "frozen_rf_source_run": self.RF_B_FROZEN_FROM_RUN_ID,
            "regression_horizons": list(range(1, 8)),
            "classification_horizons": list(self.U_HORIZONS),
            "classification_contract": _urt.CLASSIFICATION_CONTRACT,
            "embargo_days": 7,
        }
        self.U_SPEC["versions"]["xgboost"] = xgb.__version__
        self._u_write(self.U_REPORT / "configuration.json", self.U_SPEC)
        self.U_REG_PRED, self.U_REG_PARAMS = self._u_train_reg()
        self._u_write(self.U_REPORT / "regression_parameters.json", self.U_REG_PARAMS)
        self._U_SESSION["phase"] = "reg_ready"
        print(
            "Unified run", self.FRESH_RF_RUN_ID, "| regression ready for 20 provinces"
        )
