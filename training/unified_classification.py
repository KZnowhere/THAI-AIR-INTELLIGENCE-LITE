"""Shared PM2.5 classification stages. Each instance owns a single training session."""

from __future__ import annotations

import gzip
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from api.ml.portable_trees import (
    decode_artifact,
    evaluate_lightgbm_regressor,
    evaluate_random_forest_classifier,
    export_random_forest_classifier,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training import unified_runtime as _urt
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    POOLED_FEATURE_VERSION,
)
from training.pm25_classes import CLASS_IDS, THRESHOLD_VERSION, classes_for_pm25
from training.train_dual_models import (
    classification_metrics,
)
from training.train_pooled_models import TrainedTask
from training.unified_lightgbm import REGRESSION_MODEL_NAME
from training.unified_runtime import evaluate_challenger


class ClassificationStages:
    def _rfsg_season(self, months):
        return np.select(
            [
                pd.Series(months).isin([1, 2, 3, 4]),
                pd.Series(months).isin([5, 6, 7, 8, 9, 10]),
            ],
            ["jan_apr_haze", "may_oct_wet"],
            default="nov_dec_cool",
        )

    def prepare_classification(
        self,
    ):
        self._u_check("reg_ready")
        self._U_SESSION["phase"] = "building_cell_14"
        if not bool(self.canonical_reconciliation_summary.get("training_ready")):
            raise RuntimeError("RF research requires verified canonical Training data")
        if not self.canonical_reconciliation_summary.get(
            "semantic_dataset_fingerprint"
        ):
            raise RuntimeError("Canonical Training data fingerprint is missing")
        self._rfsg_folder = Path(self.FRESH_RF_OUTPUT) / "rf_b_grid_only_v3"
        self._rfsg_folder.mkdir(parents=True, exist_ok=True)
        _rfsg_features = tuple(POOLED_FEATURE_COLUMNS)
        _rfsg_labels = tuple((int(v) for v in CLASS_IDS))
        if not _rfsg_labels == (1, 2, 3, 4, 5):
            raise ValueError("Failed check: _rfsg_labels == (1, 2, 3, 4, 5)")
        if not set(_rfsg_features).issubset(self.split.train.columns) or any(
            (
                c.startswith("target_") or c in {"date", "target_date", "province_id"}
                for c in _rfsg_features
            )
        ):
            raise RuntimeError(
                "Target, timestamp, province identifier, or missing Feature in RF schema"
            )
        self._rfsg_parts = {}
        for _name, _frame in (
            ("train", self.split.train),
            ("validation", self.split.validation),
            ("historical_test", self.split.test),
        ):
            self._check_cls_keys(_frame, _name)
            _d = (
                _frame.loc[_frame[self.U_H].isin(self.U_HORIZONS)]
                .copy()
                .sort_values(["date", "province_id", self.U_H])
                .reset_index(drop=True)
            )
            if _d.empty or _d[["province_id", "date", self.U_H]].duplicated().any():
                raise RuntimeError(
                    f"{_name}: D+1…D+7 province-day rows missing or duplicated"
                )
            if _d["province_id"].nunique() != self.PRODUCTION_REQUIRED_PROVINCES:
                raise RuntimeError(f"{_name}: expected 20 distinct provinces")
            if not (
                np.isfinite(_d.loc[:, _rfsg_features].to_numpy(dtype=float)).all()
                and np.isfinite(_d["target_pm25"].to_numpy(dtype=float)).all()
            ):
                raise RuntimeError(
                    f"{_name}: nonfinite Features/target; no imputation permitted after split"
                )
            _expected = classes_for_pm25(_d["target_pm25"].to_numpy(dtype=float))
            if not np.array_equal(
                _expected, _d["target_air_quality_class"].to_numpy(dtype=int)
            ):
                raise RuntimeError(
                    f"{_name}: observed PM2.5 target and five-class labels disagree"
                )
            for pid in self.U_PROVINCES:
                if (
                    not _d["province_" + pid.replace("-", "_")]
                    .eq(_d[self.U_P].eq(pid).astype(int))
                    .all()
                ):
                    raise ValueError(f"Province indicator mismatch for {pid}")
            _d["research_season"] = self._rfsg_season(
                pd.to_datetime(_d["date"]).dt.month
            )
            self._rfsg_parts[_name] = _d
        if not (
            self._rfsg_parts["train"]["target_date"].max()
            < self._rfsg_parts["validation"]["date"].min()
            and self._rfsg_parts["validation"]["target_date"].max()
            < self._rfsg_parts["historical_test"]["date"].min()
        ):
            raise RuntimeError(
                "Temporal labels overlap Validation/Test; refusing research"
            )
        if (
            self._rfsg_parts["validation"]["date"].nunique() != 365
            or self._rfsg_parts["historical_test"]["date"].nunique() != 365
        ):
            raise RuntimeError(
                "D+1…D+7 holdout must contain 365 unique origin days per partition"
            )
        if set(self._rfsg_parts["train"]["province_id"].unique()) != set(
            self.selected_provinces
        ):
            raise RuntimeError(
                "RF research does not cover the exact 20 selected provinces"
            )
        self._rfsg_data = pd.concat(
            [f.assign(partition=name) for name, f in self._rfsg_parts.items()],
            ignore_index=True,
        )
        _support = (
            self._rfsg_data.groupby(["partition", self.U_H, self.U_P, self.U_CC])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=self.U_LABELS, fill_value=0)
        )
        _support.to_csv(self.U_REPORT / "classification_support.csv")
        self.display(_support.groupby(level=[0, 1]).sum())
        self._U_SESSION["phase"] = "cls_rows"

    def _u_lr_fit(self, x, y, c):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                **dict(self.U_CONFIG["logreg"], C=c),
                solver="lbfgs",
                random_state=self.U_CONFIG["seed"],
            ),
        )
        with (
            warnings.catch_warnings(),
            threadpool_limits(limits=self.U_CONFIG["n_jobs"]),
        ):
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                pipe.fit(x, y)
            except ConvergenceWarning as exc:
                raise ValueError(
                    "Logistic Regression did not converge. Increase max_iter and rerun a fresh preview."
                ) from exc
        return pipe

    def _u_rf_fit(self, x, y, params):
        return RandomForestClassifier(
            **params,
            random_state=self.RF_SMOTE_GRID_RANDOM_SEED,
            class_weight="balanced_subsample",
            n_jobs=self.U_CONFIG["n_jobs"],
        ).fit(x, y)

    def _u_cls_search(self):
        f = self._rfsg_parts["train"]
        X = self._u_X(f)
        y = f[self.U_CC].to_numpy(int)
        hs = f[self.U_H].to_numpy()
        grid = list(
            ParameterGrid(
                dict(
                    n_estimators=[160, 280],
                    max_depth=[12, 20],
                    min_samples_leaf=[2, 5],
                    min_samples_split=[5],
                    max_features=["sqrt"],
                )
            )
        )
        if len(grid) > self.RF_SMOTE_GRID_MAX_GRID_CANDIDATES:
            raise RuntimeError("RF grid budget exceeded")
        if self.CLASSIFICATION_RF_SEARCH == "PROFILE_ONLY":
            grid = []
        if self.U_CONFIG["rf"] not in grid:
            grid.append(self.U_CONFIG["rf"])
        factors = (
            [1.0, 0.1, 10.0, 0.01][: self.U_CONFIG["grid_size"]]
            if self.LOGREG_TUNING == "GRID"
            else [1.0]
        )
        trials = [(self.U_RF, p) for p in grid] + [
            (self.U_LR, self.U_CONFIG["logreg"]["C"] * a) for a in factors
        ]
        log = []
        lr = []
        rf = []
        for name, params in trials:
            scores = []
            for fold, (tr, va) in enumerate(self._rfsg_cv, 1):
                if set(hs[tr]) != set(self.U_HORIZONS) or set(hs[va]) != set(
                    self.U_HORIZONS
                ):
                    raise ValueError("Missing horizon in purged walk-forward")
                model = (self._u_rf_fit if name == self.U_RF else self._u_lr_fit)(
                    X[tr], y[tr], params
                )
                pred = model.predict(X[va])
                by_h = []
                for h in self.U_HORIZONS:
                    mask = hs[va] == h
                    score = float(
                        f1_score(
                            y[va][mask],
                            pred[mask],
                            labels=self.U_LABELS,
                            average="macro",
                            zero_division=0,
                        )
                    )
                    by_h.append(score)
                    log.append(
                        dict(
                            model=name,
                            parameters=json.dumps(params, sort_keys=True),
                            fold=fold,
                            horizon=h,
                            rows=int(mask.sum()),
                            macro_f1=score,
                            last_train_target=self._rfsg_cv_contract[fold - 1][
                                "last_train_target"
                            ],
                            first_validation_origin=self._rfsg_cv_contract[fold - 1][
                                "validation_start"
                            ],
                        )
                    )
                scores.append(float(np.mean(by_h)))
                del model
            mean = float(np.mean(scores))
            (rf if name == self.U_RF else lr).append((mean, params))
            self.U_TUNING.append(
                dict(
                    model=name,
                    province="ALL",
                    parameter="C" if name == self.U_LR else "diagnostic_rf_grid",
                    value=json.dumps(params, sort_keys=True),
                    metric="train_cv_mean_macro_f1_d1_d7",
                    score=mean,
                    folds=scores,
                )
            )
            print(name, params, "CV", round(mean, 5))
        pd.DataFrame(log).to_csv(
            self.U_REPORT / "classification_walk_forward.csv", index=False
        )
        print(
            "Diagnostic RF maximum",
            max(rf, key=lambda x: x[0]),
            "| retained profile",
            self.U_CONFIG["rf"],
        )
        return (
            next((s for s, p in rf if p == self.U_CONFIG["rf"])),
            *max(lr, key=lambda x: x[0]),
        )

    def tune_classification(
        self,
    ):
        self._u_check("cls_rows")
        self._U_SESSION["phase"] = "building_cell_15"
        _rfsg_train_frame = self._rfsg_parts["train"]
        _rfsg_date_values = pd.DatetimeIndex(
            sorted(pd.to_datetime(_rfsg_train_frame["date"]).dt.normalize().unique())
        )
        _rfsg_n_folds = int(self.RF_SMOTE_GRID_CV_FOLDS)
        _rfsg_gap = int(self.RF_SMOTE_GRID_EMBARGO_DAYS)
        _rfsg_val_days = min(
            int(self.RF_SMOTE_GRID_MAX_FOLD_VALIDATION_DAYS),
            (
                len(_rfsg_date_values)
                - int(self.RF_SMOTE_GRID_MIN_TRAIN_DAYS)
                - _rfsg_n_folds * _rfsg_gap
            )
            // _rfsg_n_folds,
        )
        if _rfsg_val_days < 21:
            raise RuntimeError(
                "Not enough pre-validation training days for purged RF grid search"
            )
        self._rfsg_cv = []
        self._rfsg_cv_contract = []
        for _k in range(_rfsg_n_folds):
            _train_end = len(_rfsg_date_values) - (_rfsg_n_folds - _k) * (
                _rfsg_val_days + _rfsg_gap
            )
            _val_start = _train_end + _rfsg_gap
            _val_end = _val_start + _rfsg_val_days
            _train_dates = _rfsg_date_values[:_train_end]
            _val_dates = _rfsg_date_values[_val_start:_val_end]
            _tr = np.flatnonzero(
                _rfsg_train_frame["date"].isin(_train_dates).to_numpy()
            )
            _va = np.flatnonzero(_rfsg_train_frame["date"].isin(_val_dates).to_numpy())
            if not len(_tr) or not len(_va):
                raise RuntimeError(f"Empty RF walk-forward fold {_k + 1}")
            _t = _rfsg_train_frame.iloc[_tr]
            _v = _rfsg_train_frame.iloc[_va]
            if (
                _t["date"].nunique() < self.RF_SMOTE_GRID_MIN_TRAIN_DAYS
                or _t["target_date"].max() >= _v["date"].min()
                or set(_t["date"]).intersection(set(_v["date"]))
            ):
                raise RuntimeError(
                    f"RF CV fold {_k + 1} lacks min training days or leaks target"
                )
            self._rfsg_cv.append((_tr, _va))
            self._rfsg_cv_contract.append(
                {
                    "fold": _k + 1,
                    "train_rows": int(len(_tr)),
                    "validation_rows": int(len(_va)),
                    "train_end": str(_t["date"].max()),
                    "last_train_target": str(_t["target_date"].max()),
                    "validation_start": str(_v["date"].min()),
                    "validation_end": str(_v["date"].max()),
                    "train_class4_support": int(
                        (_t["target_air_quality_class"] == 4).sum()
                    ),
                    "train_class5_support": int(
                        (_t["target_air_quality_class"] == 5).sum()
                    ),
                    "validation_class4_support": int(
                        (_v["target_air_quality_class"] == 4).sum()
                    ),
                    "validation_class5_support": int(
                        (_v["target_air_quality_class"] == 5).sum()
                    ),
                }
            )
        pd.DataFrame(self._rfsg_cv_contract).to_csv(
            self._rfsg_folder / "phase3_walk_forward_folds.csv", index=False
        )
        self.display(pd.DataFrame(self._rfsg_cv_contract))
        self.U_RF_CV, self.U_LR_CV, self.U_LR_C = self._u_cls_search()
        pd.DataFrame(self.U_TUNING).to_csv(self.U_REPORT / "tuning.csv", index=False)
        self._U_SESSION["phase"] = "cls_cv"

    def _u_cls_fit(self, frame):
        X = self._u_X(frame)
        y = frame[self.U_CC].to_numpy(int)
        if set(frame[self.U_H]) != set(self.U_HORIZONS) or set(y) != set(self.U_LABELS):
            raise ValueError(
                "Training needs seven horizons and all five target classes"
            )
        return {
            self.U_RF: self._u_rf_fit(X, y, self.U_CONFIG["rf"]),
            self.U_LR: self._u_lr_fit(X, y, self.U_LR_C),
        }

    def _u_validate(self):
        models = self._u_cls_fit(self._rfsg_parts["train"])
        val = self._rfsg_parts["validation"]
        X = self._u_X(val)
        prob = {m: self._u_native_prob(est, X) for m, est in models.items()}
        summaries = []
        for h, g in val.groupby(self.U_H):
            y = g[self.U_CC].to_numpy(int)
            preds = {k: p[g.index].argmax(1) + 1 for k, p in prob.items()}
            preds[self.U_BASE] = classes_for_pm25(g[self.U_M])
            for k, p in preds.items():
                metrics = classification_metrics(y, p, None)
                summaries.append(
                    dict(
                        horizon=h,
                        model=k,
                        rows=len(g),
                        macro_f1=metrics["macro_f1"],
                        balanced_accuracy=metrics["balanced_accuracy"],
                    )
                )
        self.display(pd.DataFrame(summaries))
        return {"validation": prob}

    def validate_classification(
        self,
    ):
        self._u_check("cls_cv")
        self.U_CLS_PROB = self._u_validate()
        self._U_SESSION["phase"] = "cls_validation"

    def _rfb_fixed_horizon_fold_indices(self, train, season_windows=None):
        """Pre-specified chronological windows, never selected for high observed PM."""
        date_series = pd.to_datetime(train["date"]).dt.normalize()
        target_series = pd.to_datetime(train["target_date"]).dt.normalize()
        dates = pd.DatetimeIndex(sorted(date_series.unique()))
        ntrain = self.RF_B_MIN_FOLD_TRAIN_DAYS
        if len(dates) < ntrain + self.RF_B_EMBARGO_DAYS + 30:
            raise RuntimeError("Not enough origin dates for high-season review")
        predefined = (
            ("haze", 1, 1, 4, 30),
            ("wet", 5, 1, 8, 31),
            ("cool", 9, 1, 12, 31),
        )
        windows = predefined if season_windows is None else season_windows
        for year in sorted(set(dates.year)):
            for name, m1, d1, m2, d2 in windows:
                start = pd.Timestamp(year=year, month=m1, day=d1)
                end = pd.Timestamp(year=year, month=m2, day=d2)
                window_dates = dates[(dates >= start) & (dates <= end)]
                if (
                    len(window_dates) < self.RF_B_MIN_FOLD_VAL_DAYS
                    or window_dates.min() != start
                    or window_dates.max() != end
                ):
                    continue
                first_val = window_dates.min()
                earlier = dates[
                    dates < first_val - pd.Timedelta(days=self.RF_B_EMBARGO_DAYS)
                ]
                if len(earlier) < ntrain:
                    continue
                train_idx = np.flatnonzero(date_series.isin(earlier).to_numpy())
                val_idx = np.flatnonzero(date_series.isin(window_dates).to_numpy())
                if not len(train_idx) or not len(val_idx):
                    continue
                tr = train.iloc[train_idx]
                va = train.iloc[val_idx]
                if (
                    target_series.iloc[train_idx].max()
                    >= date_series.iloc[val_idx].min()
                    or len(set(tr["date"]).intersection(set(va["date"]))) > 0
                ):
                    raise RuntimeError(
                        "RF-B high-season embargo/target leakage detected"
                    )
                yield {
                    "name": name,
                    "year": year,
                    "start": start,
                    "end": end,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                }

    def _u_cls_finalize(self):
        models = self._u_cls_fit(
            pd.concat(
                [self._rfsg_parts["train"], self._rfsg_parts["validation"]],
                ignore_index=True,
            )
        )
        test = self._rfsg_parts["historical_test"]
        X = self._u_X(test)
        self.U_CLS_PROB["historical_test"] = {
            k: self._u_native_prob(m, X) for k, m in models.items()
        }
        rf_art = export_random_forest_classifier(
            models[self.U_RF],
            self.U_COLS,
            feature_version=POOLED_FEATURE_VERSION,
            threshold_version=THRESHOLD_VERSION,
        )
        scaler, clf = (models[self.U_LR].steps[0][1], models[self.U_LR].steps[1][1])
        lr_art = dict(
            artifact_schema=_urt.SCHEMA,
            task_type="classification",
            model_family="logistic_regression",
            feature_cols=self.U_COLS,
            feature_version=POOLED_FEATURE_VERSION,
            threshold_version=THRESHOLD_VERSION,
            classes=clf.classes_.astype(int).tolist(),
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=clf.coef_.tolist(),
            intercept=clf.intercept_.tolist(),
        )
        ix = test.groupby([self.U_P, self.U_H]).head(2).index.to_numpy()
        for k, artifact in [(self.U_LR, lr_art), (self.U_RF, rf_art)]:
            self._u_save(
                "classification/" + k,
                models[k],
                artifact,
                X[ix],
                self.U_CLS_PROB["historical_test"][k][ix],
            )
        out = {}
        for part in self.U_PARTS:
            frame = self._rfsg_parts[part]
            out[part] = {
                k: np.argmax(self.U_CLS_PROB[part][k], axis=1) + 1
                for k in (self.U_RF, self.U_LR)
            }
            out[part][self.U_BASE] = classes_for_pm25(frame[self.U_M].to_numpy(float))
        return out

    def _u_key_for(self, pid, task):
        return (
            "regression/" + pid + "/" if task == "regression" else "classification/"
        ) + self._u_winner(pid, task)

    def _u_runtime_status(self):
        import re

        import requests

        try:
            resp = requests.get(
                "https://northeastthailand-airquality.vercel.app/api/ml/capabilities",
                timeout=10,
                allow_redirects=False,
            )
            caps = resp.json()
            if (
                resp.status_code == 200
                and caps.get("status") == "ok"
                and (caps.get("service") == "pm25-ml-serving")
                and (
                    caps.get("classification_contract") == _urt.CLASSIFICATION_CONTRACT
                )
                and (caps.get("classification_horizons") == list(self.U_HORIZONS))
                and (caps.get("unified_schema") == _urt.SCHEMA)
                and (caps.get("unified_runtime_sha256") == self._U_RUNTIME_SHA)
                and (
                    caps.get("unified_models")
                    == {f: s[0] for f, s in _urt.MODELS.items()}
                )
                and re.fullmatch("[0-9a-f]{40}", str(caps.get("build_sha")))
            ):
                return dict(
                    verified=True,
                    build=caps["build_sha"],
                    runtime_sha256=self._U_RUNTIME_SHA,
                )
        except (TypeError, AttributeError, ValueError, requests.RequestException):
            pass
        return dict(verified=False, build=None, runtime_sha256=self._U_RUNTIME_SHA)

    def _u_deployed(self, pid, task):
        return (
            task == "regression"
            and self._u_winner(pid, task) == self.U_LGB
            or self.U_DEPLOYED["verified"]
        )

    def _u_codec(self, blob):
        doc = json.loads(gzip.decompress(blob))
        if doc.get("artifact_schema") == _urt.SCHEMA:
            return _urt.validate_artifact(doc)
        return decode_artifact(blob)

    def _u_serving_reg(self, row, a):
        if a.get("artifact_schema") == _urt.SCHEMA:
            return evaluate_challenger(row, a)
        return evaluate_lightgbm_regressor(row, a)

    def _u_serving_cls(self, row, a, class_ids=(1, 2, 3, 4, 5)):
        if (
            a.get("trained_horizons") != list(self.U_HORIZONS)
            or a.get("classification_contract") != _urt.CLASSIFICATION_CONTRACT
            or row[self.U_COLS.index(self.U_H)] not in self.U_HORIZONS
        ):
            raise ValueError("Invalid classification horizon binding")
        if a.get("artifact_schema") == _urt.SCHEMA:
            return evaluate_challenger(row, a)
        return evaluate_random_forest_classifier(row, a, class_ids=class_ids)

    def _u_seasons(self):
        f = self._rfsg_parts["train"]
        season = []
        for w in self._rfb_fixed_horizon_fold_indices(f):
            train = f.iloc[w["train_idx"]]
            val = f.iloc[w["val_idx"]].reset_index(drop=True)
            models = self._u_cls_fit(train)
            for name, model in models.items():
                prob = self._u_native_prob(model, self._u_X(val))
                for h, g in val.groupby(self.U_H):
                    y = g[self.U_CC].to_numpy(int)
                    p = prob[g.index]
                    m = classification_metrics(y, p.argmax(1) + 1, p)
                    b = classification_metrics(y, classes_for_pm25(g[self.U_M]), None)
                    season.append(
                        dict(
                            model=name,
                            horizon=h,
                            year=w["year"],
                            window=w["name"],
                            train_rows=len(train),
                            last_train_target=train.target_date.max(),
                            first_origin=g.date.min(),
                            validation_rows=len(g),
                            macro_f1=m["macro_f1"],
                            persistence_macro_f1=b["macro_f1"],
                            delta_macro_f1=m["macro_f1"] - b["macro_f1"],
                            balanced_accuracy=m["balanced_accuracy"],
                            persistence_balanced_accuracy=b["balanced_accuracy"],
                            **{
                                k + str(c): m["per_class"][str(c)][k]
                                for k in ["support", "recall"]
                                for c in [4, 5]
                            },
                        )
                    )
            del models
        if not season:
            raise RuntimeError("No seasonal training windows")
        return pd.DataFrame(season)

    def _u_candidate(self, name, season):

        def evaluate(part, mask=slice(None)):
            y = self._rfsg_parts[part][self.U_CC].to_numpy(int)[mask]
            return (
                classification_metrics(
                    y,
                    self.U_CLS_PRED[part][name][mask],
                    self.U_CLS_PROB[part][name][mask],
                ),
                classification_metrics(
                    y, self.U_CLS_PRED[part][self.U_BASE][mask], None
                ),
            )

        v, _ = evaluate("validation")
        t, tb = evaluate("historical_test")
        for x in (v, t, tb):
            x["by_horizon"] = {}
        gates = []
        reasons = []
        for h in self.U_HORIZONS:
            vh, bh = evaluate(
                "validation", self._rfsg_parts["validation"][self.U_H].eq(h).to_numpy()
            )
            th, bt = evaluate(
                "historical_test",
                self._rfsg_parts["historical_test"][self.U_H].eq(h).to_numpy(),
            )
            for x, a in [(v, vh), (t, th), (tb, bt)]:
                x["by_horizon"][str(h)] = a
            s = season[season.horizon == h]
            delta = s.delta_macro_f1
            checks = {
                "seasonal_cv_macro_f1": len(s) > 0
                and len(s) == len(season) // 7
                and np.isfinite(s.macro_f1).all()
                and (s.macro_f1.mean() >= 0.4),
                "validation_macro_f1": vh["macro_f1"] >= 0.5,
                "balanced_accuracy": vh["balanced_accuracy"] >= 0.45,
            }
            row = dict(
                model=name,
                horizon=h,
                seasonal_folds=len(s),
                seasonal_macro_f1=s.macro_f1.mean(),
                validation_macro_f1=vh["macro_f1"],
                validation_balanced_accuracy=vh["balanced_accuracy"],
                persistence_macro_f1=bh["macro_f1"],
                seasonal_mean_delta=delta.mean(),
                worst_delta=delta.min(),
            )
            for k, minimum in [
                (4, self.RF_B_MIN_CLASS4_PER_FOLD),
                (5, self.RF_B_MIN_CLASS5_PER_FOLD),
            ]:
                val = vh["per_class"][str(k)]
                test = th["per_class"][str(k)]
                checks[f"class_{k}_support"] = (
                    val["support"] >= 5 and test["support"] >= 5
                )
                checks[f"class_{k}_recall"] = val["recall"] >= 0.35
                row.update(
                    {
                        f"validation_support_{k}": val["support"],
                        f"test_support_{k}": test["support"],
                        f"validation_recall_{k}": val["recall"],
                    }
                )
                if self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY:
                    checks[f"class_{k}_folds"] = (
                        s[f"support{k}"] >= minimum
                    ).sum() >= self.RF_B_MIN_CRITICAL_SUPPORTED_FOLDS
            if self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY:
                checks.update(
                    validation_baseline=vh["macro_f1"] >= bh["macro_f1"]
                    and vh["balanced_accuracy"] >= bh["balanced_accuracy"],
                    cv_baseline=delta.mean() >= 0,
                    seasonal_stability=(
                        delta >= -self.RF_B_MAX_WORST_FOLD_F1_DROP
                    ).all()
                    and (delta > 0).sum() >= self.RF_B_MIN_POSITIVE_FOLDS,
                )
            failed = [k for k, ok in checks.items() if not ok]
            reasons.extend((f"D+{h} {k}" for k in failed))
            gates.append(dict(row, passed=not failed, blockers=" | ".join(failed)))
        local = {}
        f = self._rfsg_parts["historical_test"]
        for pid in self.U_PROVINCES:
            mask = f[self.U_P].eq(pid).to_numpy()
            lm, b = evaluate("historical_test", mask)
            counts = f.loc[mask].groupby(self.U_H).size().to_dict()
            coverage = all(
                (366 - h <= counts.get(h, 0) <= 365 for h in self.U_HORIZONS)
            )
            ok = not reasons and coverage
            local[pid] = dict(
                lm,
                eligible=ok,
                local_eligible=ok,
                baseline=b,
                test_rows=int(mask.sum()),
                horizon_rows={str(k): int(n) for k, n in counts.items()},
            )
        model, a = self._U_FITS["classification/" + name]
        params = (
            dict(
                self.U_CONFIG["rf"],
                experiment="B_RF_GRID_NO_SMOTE"
                if self.RF_B_PROFILE == "FROZEN"
                else "CUSTOM_RF",
                temperature=1.0,
                train_cv_macro_f1=self.U_RF_CV,
                class_weight="balanced_subsample",
            )
            if name == self.U_RF
            else dict(
                self.U_CONFIG["logreg"],
                C=self.U_LR_C,
                solver="lbfgs",
                scaler="StandardScaler",
                train_cv_macro_f1=self.U_LR_CV,
                experiment="LOGISTIC_STANDARDIZED",
            )
        )
        params.update(
            resampling="none",
            model_scope="regional_pool",
            historical_test_independent=False,
            classification_contract=_urt.CLASSIFICATION_CONTRACT,
            trained_horizons=list(self.U_HORIZONS),
            selection="mean_validation_fixed5_macro_f1_d1_d7",
            horizon_checks=gates,
            persistence_superiority_required=self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
        )
        return TrainedTask(
            task_type="classification",
            family=a["model_family"],
            model=model,
            validation_metrics=v,
            test_metrics=t,
            baseline_metrics=tb,
            parameters=params,
            runtime_artifact=a,
            residual_quantiles_by_horizon={},
            global_eligible=not reasons,
            global_reasons=reasons or ["all_seven_horizons_passed"],
            province_metrics=local,
        )

    def _u_horizon_gates(self):
        return pd.DataFrame(
            self.classification.parameters["horizon_checks"]
            + self.U_LOGISTIC.parameters["horizon_checks"]
        )

    def _u_selected_tasks(self):
        import copy

        cls = (
            self.U_LOGISTIC
            if self._u_winner(self.U_PROVINCES[0], "classification") == self.U_LR
            else self.classification
        )
        if self.U_CUSTOM:
            return (self.regression, cls)
        r = copy.copy(self.regression)
        r.model = dict(self.regression.model)
        r.runtime_artifact = dict(self.regression.runtime_artifact)
        r.parameters = copy.deepcopy(self.regression.parameters)
        r.validation_predictions = np.array(
            self.U_REG_PRED["validation"][self.U_LGB], float, copy=True
        )
        r.test_predictions = np.array(
            self.U_REG_PRED["historical_test"][self.U_LGB], float, copy=True
        )
        for pid in self.U_PROVINCES:
            if self._u_winner(pid, "regression") != self.U_XGB:
                continue
            r.model[pid], r.runtime_artifact[pid] = self._U_FITS[
                self._u_key_for(pid, "regression")
            ]
            params = copy.deepcopy(self.U_REG_PARAMS[pid][self.U_XGB])
            quantiles = params.pop("validation_residual_p10_p50_p90")
            params.update(
                residual_quantiles_by_horizon={
                    h: dict(zip(("p10", "p50", "p90"), values, strict=True))
                    for h, values in quantiles.items()
                },
                model_scope="province",
                objective="reg:squarederror",
                base_score=0.0,
            )
            r.parameters["by_province"][pid] = params
            for part, pred in zip(
                self.U_PARTS, [r.validation_predictions, r.test_predictions]
            ):
                mask = self.U_SPLITS[part][self.U_P].eq(pid).to_numpy()
                pred[mask] = self.U_REG_PRED[part][self.U_XGB][mask]
        r = self._v574_recompute_regression(r)
        r.parameters["strategy"] = "validation_selected_regression_by_province"
        r.validation_metrics["selection"] = (
            "equal_horizon_validation_mae_with_d1_calibration"
        )
        for pid in self.U_PROVINCES:
            if self._u_winner(pid, "regression") == self.U_XGB:
                r.province_metrics[pid].pop("robust_tuning", None)
        return (r, cls)

    def _u_proof(self):
        h = hashlib.sha256()
        for data in (self.U_REG_PRED, self.U_CLS_PRED, self.U_CLS_PROB):
            for part in self.U_PARTS:
                for k in sorted(data[part]):
                    h.update(np.ascontiguousarray(data[part][k]).tobytes())
        for a in (self.classification, self.U_LOGISTIC):
            h.update(
                self._u_json(
                    [
                        a.parameters,
                        a.province_metrics,
                        a.global_eligible,
                        a.global_reasons,
                        a.validation_metrics,
                        a.test_metrics,
                    ]
                ).encode()
            )
        h.update(
            self._u_json(
                [
                    self.U_REG_PARAMS,
                    self.U_INVENTORY,
                    self.U_SPEC,
                    self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
                ]
            ).encode()
        )
        return h.hexdigest()

    def fit_classification(
        self,
    ):
        self._u_check("cls_validation")
        self.U_CLS_PRED = self._u_cls_finalize()
        self._u_write(
            self.U_REPORT / "classification_parameters.json",
            {
                "trained_horizons": list(self.U_HORIZONS),
                "selection": "equal_horizon_validation_macro_f1",
                self.U_RF: dict(
                    self.U_CONFIG["rf"],
                    train_cv_macro_f1=self.U_RF_CV,
                    class_weight="balanced_subsample",
                ),
                self.U_LR: dict(
                    self.U_CONFIG["logreg"],
                    C=self.U_LR_C,
                    train_cv_macro_f1=self.U_LR_CV,
                    scaler="StandardScaler",
                    solver="lbfgs",
                ),
            },
        )
        self._u_write(self.U_PRIVATE / "inventory.json", self.U_INVENTORY)
        self._u_write(self.U_PRIVATE / "configuration.json", self.U_SPEC)
        (self.U_PRIVATE / "unified_runtime.py").write_text(
            Path(_urt.__file__).read_text(encoding="utf-8"), encoding="utf-8"
        )
        self._U_SESSION.update(
            phase="collecting",
            inventory=self._u_sha(self._u_json(self.U_INVENTORY).encode()),
        )
        print(
            "Unified models ready",
            self.FRESH_RF_RUN_ID,
            "| parity checks passed",
            len(self.U_INVENTORY),
        )
        self.U_NAMES = {
            self.U_LGB: REGRESSION_MODEL_NAME,
            self.U_XGB: _urt.XGB_NAME,
            self.U_RF: self.RF_B_PRODUCTION_MODEL_NAME,
            self.U_LR: _urt.LR_NAME,
        }
        U_SEASONS = self._u_seasons()
        self._rfb_primary = U_SEASONS.loc[U_SEASONS.model.eq(self.U_RF)]
        self.U_LR_SEASONS = U_SEASONS.loc[U_SEASONS.model.eq(self.U_LR)]
        self._rfb_support = self._rfb_primary[
            ["year", "window", "horizon", "validation_rows", "support4", "support5"]
        ]
        self.classification = self._u_candidate(self.U_RF, self._rfb_primary)
        self.U_LOGISTIC = self._u_candidate(self.U_LR, self.U_LR_SEASONS)
        _rf_b_classification_pending = False
        self.display(self._u_horizon_gates())
        self._U_SESSION.update(
            original_classifier=self.classification,
            proof=self._u_proof(),
            phase="fitted",
        )
