"""Shared PM2.5 config stages. Each instance owns a single training session."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from training import unified_runtime as _urt
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    POOLED_MINIMUM_ORIGIN_DAYS,
    POOLED_PROVINCE_IDS,
    PipelineConfig,
)
from training.unified_source import source_digest

DEFAULT_SETTINGS = {
    "LIGHTGBM_PROFILE": "FROZEN",
    "LGBM_REG_TREES": 1000,
    "LGBM_REG_MAX_DEPTH": 7,
    "LGBM_REG_NUM_LEAVES": 31,
    "LGBM_REG_MIN_CHILD_SAMPLES": 30,
    "LGBM_REG_LEARNING_RATE": 0.025,
    "XGB_TUNING": "GRID",
    "XGB_REG_TREES": 250,
    "XGB_REG_MAX_DEPTH": 6,
    "XGB_REG_MIN_CHILD_WEIGHT": 1,
    "XGB_REG_LEARNING_RATE": 0.05,
    "XGB_REG_SUBSAMPLE": 0.8,
    "XGB_REG_COLSAMPLE_BYTREE": 0.9,
    "CLASSIFICATION_RF_SEARCH": "FULL_GRID",
    "RF_B_PROFILE": "FROZEN",
    "RF_CLS_TREES": 160,
    "RF_CLS_MAX_DEPTH": 12,
    "RF_CLS_MIN_SAMPLES_LEAF": 5,
    "RF_CLS_MIN_SAMPLES_SPLIT": 5,
    "RF_CLS_MAX_FEATURES": "sqrt",
    "LOGREG_TUNING": "GRID",
    "LOGREG_C": 1.0,
    "LOGREG_MAX_ITER": 1500,
    "LOGREG_CLASS_WEIGHT": "balanced",
    "UNIFIED_GRID_SIZE": 2,
    "UNIFIED_N_JOBS": 2,
    "UNIFIED_MAKE_GRAPHS": True,
    "UNIFIED_PROVINCIAL_HEATMAPS": True,
    "UNIFIED_AUTO_DOWNLOAD": True,
}


class ConfigStages:
    def _u_bounded(self, name, value, lo, hi, integer=False):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(float(value))
            or not lo <= value <= hi
            or (integer and (isinstance(value, bool) or int(value) != value))
        ):
            raise ValueError(f"{name} must be in [{lo}, {hi}]")
        return int(value) if integer else float(value)

    def _u_int(self, name, value, lo, hi):
        return self._u_bounded(name, value, lo, hi, True)

    def _u_cfg(self):
        if self.LIGHTGBM_PROFILE not in (
            "CUSTOM",
            "FROZEN",
        ) or self.RF_B_PROFILE not in ("CUSTOM", "FROZEN"):
            raise ValueError("Unknown original profile")
        if {self.XGB_TUNING, self.LOGREG_TUNING} - {
            "FIXED",
            "GRID",
        } or self.LOGREG_CLASS_WEIGHT not in ("balanced", "none"):
            raise ValueError("Unknown tuning mode or class weight")
        if self.RF_CLS_MAX_FEATURES not in ("sqrt", "log2"):
            raise ValueError("RF max_features")
        lgb_config = dict(
            n_estimators=self._u_int("LGBM trees", self.LGBM_REG_TREES, 50, 1500),
            max_depth=self._u_int("LGBM depth", self.LGBM_REG_MAX_DEPTH, 3, 16),
            num_leaves=self._u_int("leaves", self.LGBM_REG_NUM_LEAVES, 3, 127),
            min_child_samples=self._u_int(
                "min_child_samples", self.LGBM_REG_MIN_CHILD_SAMPLES, 5, 100
            ),
            learning_rate=self._u_bounded(
                "LGBM rate", self.LGBM_REG_LEARNING_RATE, 1e-08, 1
            ),
        )
        if (
            self.LIGHTGBM_PROFILE == "CUSTOM"
            and lgb_config["num_leaves"] > 2 ** lgb_config["max_depth"]
        ):
            raise ValueError("num_leaves must be <= 2 ** max_depth")
        rf_config = dict(
            n_estimators=self._u_int("RF trees", self.RF_CLS_TREES, 100, 1000),
            max_depth=self._u_int("RF depth", self.RF_CLS_MAX_DEPTH, 2, 30),
            min_samples_leaf=self._u_int(
                "RF leaf", self.RF_CLS_MIN_SAMPLES_LEAF, 2, 30
            ),
            min_samples_split=self._u_int(
                "RF split", self.RF_CLS_MIN_SAMPLES_SPLIT, 2, 40
            ),
            max_features=self.RF_CLS_MAX_FEATURES,
        )
        if tuple(self.V576_CLASSIFICATION_TRAINING_HORIZONS) != tuple(
            range(1, 8)
        ) or self.CLASSIFICATION_RF_SEARCH not in ("PROFILE_ONLY", "FULL_GRID"):
            raise ValueError("Invalid D+1–7 classification configuration")
        return dict(
            version="unified-2026.12.23-v4",
            classification_horizons=list(self.V576_CLASSIFICATION_TRAINING_HORIZONS),
            classification_rf_search=self.CLASSIFICATION_RF_SEARCH,
            classification_selection="mean_fixed5_macro_f1",
            seed=int(self.config.random_seed),
            n_jobs=self._u_int("n_jobs", self.UNIFIED_N_JOBS, 1, 8),
            grid_size=self._u_int("grid", self.UNIFIED_GRID_SIZE, 2, 4),
            lightgbm_profile=self.LIGHTGBM_PROFILE,
            rf_b_profile=self.RF_B_PROFILE,
            lightgbm=lgb_config
            if self.LIGHTGBM_PROFILE == "CUSTOM"
            else "reviewed_province_profiles",
            rf=rf_config
            if self.RF_B_PROFILE == "CUSTOM"
            else dict(self.RF_B_FROZEN_GRID_PARAMS),
            xgb_tuning=self.XGB_TUNING,
            logreg_tuning=self.LOGREG_TUNING,
            xgb=dict(
                n_estimators=self._u_int("XGB trees", self.XGB_REG_TREES, 50, 1000),
                max_depth=self._u_int("XGB depth", self.XGB_REG_MAX_DEPTH, 2, 16),
                learning_rate=self._u_bounded(
                    "XGB rate", self.XGB_REG_LEARNING_RATE, 1e-08, 1
                ),
                min_child_weight=self._u_int(
                    "min_child_weight", self.XGB_REG_MIN_CHILD_WEIGHT, 1, 20
                ),
                subsample=self._u_bounded("subsample", self.XGB_REG_SUBSAMPLE, 0.5, 1),
                colsample_bytree=self._u_bounded(
                    "colsample", self.XGB_REG_COLSAMPLE_BYTREE, 0.5, 1
                ),
            ),
            logreg=dict(
                C=self._u_bounded("C", self.LOGREG_C, 1e-10, 10000000000.0),
                max_iter=self._u_int("max_iter", self.LOGREG_MAX_ITER, 500, 3000),
                class_weight=None
                if self.LOGREG_CLASS_WEIGHT == "none"
                else self.LOGREG_CLASS_WEIGHT,
            ),
            graphs=bool(self.UNIFIED_MAKE_GRAPHS),
            heatmaps=bool(self.UNIFIED_PROVINCIAL_HEATMAPS),
            auto_download=bool(self.UNIFIED_AUTO_DOWNLOAD),
        )

    def _u_json(self, obj):
        return json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
            default=lambda x: (
                x.tolist()
                if isinstance(x, np.ndarray)
                else x.item()
                if isinstance(x, np.generic)
                else str(x)
            ),
        )

    def _u_sha(self, data):
        return hashlib.sha256(data).hexdigest()

    def _u_write(self, path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._u_json(obj), encoding="utf-8")

    def configure(self, settings=None):
        options = {**DEFAULT_SETTINGS, **(settings or {})}
        if set(options) != set(DEFAULT_SETTINGS):
            raise ValueError("Unknown training setting")
        for k, v in DEFAULT_SETTINGS.items():
            if isinstance(v, bool) and type(options[k]) is not bool:
                raise ValueError(k)
        self.LIGHTGBM_PROFILE = options["LIGHTGBM_PROFILE"]
        self.LGBM_REG_TREES = options["LGBM_REG_TREES"]
        self.LGBM_REG_MAX_DEPTH = options["LGBM_REG_MAX_DEPTH"]
        self.LGBM_REG_NUM_LEAVES = options["LGBM_REG_NUM_LEAVES"]
        self.LGBM_REG_MIN_CHILD_SAMPLES = options["LGBM_REG_MIN_CHILD_SAMPLES"]
        self.LGBM_REG_LEARNING_RATE = options["LGBM_REG_LEARNING_RATE"]
        self.XGB_TUNING = options["XGB_TUNING"]
        self.XGB_REG_TREES = options["XGB_REG_TREES"]
        self.XGB_REG_MAX_DEPTH = options["XGB_REG_MAX_DEPTH"]
        self.XGB_REG_MIN_CHILD_WEIGHT = options["XGB_REG_MIN_CHILD_WEIGHT"]
        self.XGB_REG_LEARNING_RATE = options["XGB_REG_LEARNING_RATE"]
        self.XGB_REG_SUBSAMPLE = options["XGB_REG_SUBSAMPLE"]
        self.XGB_REG_COLSAMPLE_BYTREE = options["XGB_REG_COLSAMPLE_BYTREE"]
        self.CLASSIFICATION_RF_SEARCH = options["CLASSIFICATION_RF_SEARCH"]
        self.RF_B_PROFILE = options["RF_B_PROFILE"]
        self.RF_CLS_TREES = options["RF_CLS_TREES"]
        self.RF_CLS_MAX_DEPTH = options["RF_CLS_MAX_DEPTH"]
        self.RF_CLS_MIN_SAMPLES_LEAF = options["RF_CLS_MIN_SAMPLES_LEAF"]
        self.RF_CLS_MIN_SAMPLES_SPLIT = options["RF_CLS_MIN_SAMPLES_SPLIT"]
        self.RF_CLS_MAX_FEATURES = options["RF_CLS_MAX_FEATURES"]
        self.LOGREG_TUNING = options["LOGREG_TUNING"]
        self.LOGREG_C = options["LOGREG_C"]
        self.LOGREG_MAX_ITER = options["LOGREG_MAX_ITER"]
        self.LOGREG_CLASS_WEIGHT = options["LOGREG_CLASS_WEIGHT"]
        self.UNIFIED_GRID_SIZE = options["UNIFIED_GRID_SIZE"]
        self.UNIFIED_N_JOBS = options["UNIFIED_N_JOBS"]
        self.UNIFIED_MAKE_GRAPHS = options["UNIFIED_MAKE_GRAPHS"]
        self.UNIFIED_PROVINCIAL_HEATMAPS = options["UNIFIED_PROVINCIAL_HEATMAPS"]
        self.UNIFIED_AUTO_DOWNLOAD = options["UNIFIED_AUTO_DOWNLOAD"]
        self._U_SESSION = None
        if (
            self.WORKFLOW_MODE != "PREVIEW"
            or self.SELECTIVE_RELEASE_MODE != "PREVIEW"
            or self.RELEASE_RESUME_RUN_ID
        ):
            raise PermissionError(
                "Training requires PREVIEW. To release an existing run use Cells 02, 02A and 24 only."
            )
        if not (
            self.FORCE_RETRAIN
            and self.RF_SMOTE_GRID_RESEARCH_ENABLED
            and self.RF_B_NEXT_ENABLED
        ):
            raise ValueError(
                "Unified training requires fresh regression and RF-B phases."
            )
        if not self.v592_qa.get("passed") or len(set(self.selected_provinces)) != 20:
            raise ValueError("Canonical data QA and 20 provinces are required.")
        if self._split_fingerprint(self.split) != self.training_split_fingerprint:
            raise RuntimeError("Input split changed. Rebuild Cell 11.")
        self.U_CONFIG = self._u_cfg()
        self.U_HORIZONS = tuple(self.U_CONFIG["classification_horizons"])
        self.U_CONFIG_SHA = self._u_sha(self._u_json(self.U_CONFIG).encode())
        self.U_COLS = list(POOLED_FEATURE_COLUMNS)
        self.U_PROVINCES = tuple(sorted(map(str, self.selected_provinces)))
        self.U_LABELS = (1, 2, 3, 4, 5)
        self.U_LGB = (
            "LightGBM" if self.LIGHTGBM_PROFILE == "FROZEN" else "LightGBM custom"
        )
        self.U_RF = "RF-B" if self.RF_B_PROFILE == "FROZEN" else "RF custom"
        self.U_XGB = "XGBoost"
        self.U_LR = "Logistic Regression"
        self.U_BASE = "Persistence"
        self.U_REG = (self.U_LGB, self.U_XGB, self.U_BASE)
        self.U_CLS = (self.U_RF, self.U_LR, self.U_BASE)
        self.U_CUSTOM = (
            self.LIGHTGBM_PROFILE == "CUSTOM" or self.RF_B_PROFILE == "CUSTOM"
        )
        self._U_TOKEN = uuid.uuid4().hex
        print(self._u_json(self.U_CONFIG))
        print(
            "Selection: mean validation MAE, D+1…D+7 per province | fixed-five macro F1, pooled mean D+1…D+7"
        )
        print(
            "CUSTOM preview only"
            if self.U_CUSTOM
            else "Original reviewed profiles preserved"
        )
        self._U_RUNTIME_SHA = self._u_sha(Path(_urt.__file__).read_bytes())

    def controls(
        self,
        mode="PREVIEW",
        run_id="",
        approval="LOCKED",
        e2e="PENDING",
        rollback="PENDING",
    ):
        (
            self.WORKFLOW_MODE,
            self.RELEASE_RUN_ID_UI,
            self.OPERATOR_APPROVAL_UI,
            self.RUNTIME_E2E_UI,
            self.STAGING_ROLLBACK_UI,
        ) = (mode, run_id, approval, e2e, rollback)
        if self.WORKFLOW_MODE not in {"PREVIEW", "REGISTER", "ACTIVATE"}:
            raise ValueError("Unsupported WORKFLOW_MODE")
        if self.OPERATOR_APPROVAL_UI not in {"LOCKED", "APPROVED"}:
            raise ValueError("Unsupported OPERATOR_APPROVAL_UI")
        if self.RUNTIME_E2E_UI not in {
            "PENDING",
            "VERIFIED",
        } or self.STAGING_ROLLBACK_UI not in {"PENDING", "VERIFIED"}:
            raise ValueError("Unsupported test evidence status")
        if self.RELEASE_RUN_ID_UI.strip():
            try:
                uuid.UUID(self.RELEASE_RUN_ID_UI.strip())
            except (ValueError, AttributeError) as _ui_error:
                raise ValueError(
                    "RELEASE_RUN_ID_UI must be an exact UUID"
                ) from _ui_error
        if self.WORKFLOW_MODE != "PREVIEW" and (not self.RELEASE_RUN_ID_UI.strip()):
            raise ValueError(
                "Specify the exact reviewed training UUID to REGISTER/ACTIVATE"
            )
        if self.WORKFLOW_MODE == "PREVIEW" and self.OPERATOR_APPROVAL_UI == "APPROVED":
            raise ValueError(
                "PREVIEW should remain LOCKED; choose REGISTER or ACTIVATE deliberately"
            )
        print(
            {
                "workflow": self.WORKFLOW_MODE,
                "run_id_for_release": self.RELEASE_RUN_ID_UI.strip()
                or "new UUID created by training",
                "production_write_unlock": self.WORKFLOW_MODE != "PREVIEW"
                and self.OPERATOR_APPROVAL_UI == "APPROVED",
                "runtime_e2e_attested": self.RUNTIME_E2E_UI == "VERIFIED",
                "rollback_attested": self.STAGING_ROLLBACK_UI == "VERIFIED",
            }
        )
        self.SELECTIVE_RELEASE_MODE = self.WORKFLOW_MODE
        self.SELECTIVE_PROMOTION_WRITE_UNLOCK = (
            self.WORKFLOW_MODE != "PREVIEW" and self.OPERATOR_APPROVAL_UI == "APPROVED"
        )
        self.SELECTIVE_PROMOTION_APPROVED_RUN_ID = self.RELEASE_RUN_ID_UI.strip()
        self.SELECTIVE_PROMOTION_RUNTIME_E2E_VERIFIED = (
            self.RUNTIME_E2E_UI == "VERIFIED"
        )
        self.SELECTIVE_PROMOTION_ROLLBACK_STAGING_VERIFIED = (
            self.STAGING_ROLLBACK_UI == "VERIFIED"
        )

    def __init__(self, client, root, *, as_of=None, display_fn=None, revision=None):
        self.V580_ALLOWED_ORIGINS = frozenset(
            {
                "supabase-open-meteo-cams-historical-weather-archive",
                "supabase-trusted-hourly-v2",
            }
        )
        self.V580_ARCHIVE_END_DATE = "2025-07-18"
        self.OBSERVATION_FINALIZATION_LAG_DAYS = 2
        self.V580_MAX_DATA_STALENESS_DAYS = 7
        self.V580_MIN_DATA_YEARS = 3
        self.V580_MIN_TRUSTED_HOURS = 18
        self.V580_TRAINING_VIEW = "training_daily_summary_v3"
        self.HYSTERESIS_REQUIRE_MAE_BELOW_PERSISTENCE = True
        self.V576_CLASSIFICATION_TRAINING_HORIZONS = tuple(range(1, 8))
        self.WALK_FORWARD_MIN_TRAIN_DAYS = 365
        self.FROZEN_REGRESSION_CHAMPIONS = {
            "TH-32": {
                "profile": "balanced_capacity",
                "correction_weight": 0.45,
                "n_estimators": 87,
                "source": "v5.7.3_walkforward_pretest_selection",
            },
            "TH-41": {
                "profile": "responsive_regularized",
                "correction_weight": 0.55,
                "n_estimators": 893,
                "source": "v5.7.3_walkforward_pretest_selection",
            },
        }
        self.ROBUST_REGRESSION_MIN_STRICT_FOLDS = 4
        self.ROBUST_REGRESSION_MEDIAN_D1_FLOOR = 0.045
        self.ROBUST_REGRESSION_CV_SPLITS = 7
        self.TARGETED_TUNING_REVISION = "v5.7.4-th34-sevenfold-stability-v1"
        self.TARGETED_REGRESSION_PROVINCES = ("TH-34",)
        self.ROBUST_REGRESSION_TUNING_ENABLED = True
        CLASSIFICATION_DEPLOYMENT_THRESHOLDS = {
            "validation_macro_f1": 0.45,
            "validation_balanced_accuracy": 0.45,
            "test_accuracy": 0.65,
            "test_macro_f1": 0.5,
            "test_balanced_accuracy": 0.5,
            "test_weighted_f1": 0.6,
            "critical_recall": 0.35,
            "critical_support": 5,
        }
        self.POOLED_EMBARGO_DAYS = 7
        self.FULL_YEAR_HOLDOUT_DAYS = 365
        self.MINIMUM_ANNUAL_CYCLES = 3
        self.ARCHIVE_START_DATE = "2022-08-01"
        self.REGRESSION_RELEASE_POLICY_VERSION = "balanced-selective-province-v1"
        self.REGRESSION_STANDARD_SKILL = 0.045
        self.REGRESSION_RELEASE_CONDITIONAL_FLOOR = 0.04
        self.REGRESSION_MINIMUM_SKILL = 0.045
        self.PRODUCTION_REQUIRED_PROVINCES = 20
        self.ALLOWED_SOURCES = {"open-meteo"}
        CV_SPLITS = 5
        PROVINCE = "all"
        self.SELECTIVE_PROMOTION_REQUEST = True
        self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY = False
        self.RELEASE_RESUME_RUN_ID = ""
        self.CANONICAL_RECONCILIATION_AUTO_SYNC_PRODUCTION = False
        self.CANONICAL_RECONCILIATION_HOURLY_WINDOW_DAYS = 10
        self.CANONICAL_RECONCILIATION_MAX_VERIFIED_DELTA = 5.0
        self.CANONICAL_RECONCILIATION_ROUNDING_TOLERANCE = 0.01
        self.CANONICAL_RECONCILIATION_REQUIRED_HOURS = 24
        self.CANONICAL_RECONCILIATION_SOURCE = "open-meteo"
        self.CANONICAL_RECONCILIATION_ENABLED = True
        self.RF_B_MIN_POSITIVE_FOLDS = 2
        self.RF_B_MAX_WORST_FOLD_F1_DROP = 0.02
        self.RF_B_MIN_CRITICAL_SUPPORTED_FOLDS = 2
        self.RF_B_MIN_CLASS5_PER_FOLD = 5
        self.RF_B_MIN_CLASS4_PER_FOLD = 20
        self.RF_B_EMBARGO_DAYS = 7
        self.RF_B_MIN_FOLD_VAL_DAYS = 60
        self.RF_B_MIN_FOLD_TRAIN_DAYS = 365
        self.RF_B_FROZEN_GRID_PARAMS = {
            "n_estimators": 160,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "min_samples_split": 5,
            "max_features": "sqrt",
        }
        self.RF_B_FROZEN_FROM_RUN_ID = "ebd41ee8-461b-42f4-8049-ddbf1e55b98e"
        self.RF_B_NEXT_ENABLED = True
        self.RF_SMOTE_GRID_RANDOM_SEED = 42
        self.RF_SMOTE_GRID_MAX_GRID_CANDIDATES = 8
        self.RF_SMOTE_GRID_MAX_FOLD_VALIDATION_DAYS = 90
        self.RF_SMOTE_GRID_MIN_TRAIN_DAYS = 365
        self.RF_SMOTE_GRID_EMBARGO_DAYS = 7
        self.RF_SMOTE_GRID_CV_FOLDS = 4
        self.RF_SMOTE_GRID_RESEARCH_ENABLED = True
        self.RF_B_PRODUCTION_MODEL_NAME = "rf-b-grid-no-smote-v1"
        self.FORCE_RETRAIN = True
        self.root = Path(root)
        self.as_of = pd.Timestamp(
            as_of if as_of is not None else pd.Timestamp.now(tz="Asia/Bangkok").date()
        ).normalize()
        if pd.isna(self.as_of) or self.as_of.tzinfo is not None:
            raise ValueError("Use a Bangkok local date")
        self.interactive = display_fn is not None
        self.display = display_fn or (lambda *args, **kwargs: None)
        self.sb = client
        self.controls()
        ARTIFACT_DIRECTORY = self.root
        self.APPROVED_CODE_SHA = revision or source_digest()
        self._REVIEWED_SOURCE_ARCHIVE_SHA256 = source_digest()
        self.NOTEBOOK_VERSION = "unified-2026.12.23-v4"
        self.config = PipelineConfig(
            minimum_rows=POOLED_MINIMUM_ORIGIN_DAYS,
            minimum_validation_rows=self.FULL_YEAR_HOLDOUT_DAYS,
            minimum_test_rows=self.FULL_YEAR_HOLDOUT_DAYS,
            cv_splits=CV_SPLITS,
            regression_minimum_skill=self.REGRESSION_MINIMUM_SKILL,
            classifier_minimum_macro_f1=CLASSIFICATION_DEPLOYMENT_THRESHOLDS[
                "test_macro_f1"
            ],
            classifier_minimum_critical_recall=CLASSIFICATION_DEPLOYMENT_THRESHOLDS[
                "critical_recall"
            ],
            critical_class_minimum_support=CLASSIFICATION_DEPLOYMENT_THRESHOLDS[
                "critical_support"
            ],
            artifact_directory=Path(ARTIFACT_DIRECTORY),
        )
        self.config.validate()
        self.context_provinces = tuple(POOLED_PROVINCE_IDS)
        self.selected_provinces = (
            self.context_provinces if PROVINCE == "all" else (PROVINCE,)
        )
        if any(
            (
                province_id not in POOLED_PROVINCE_IDS
                for province_id in self.selected_provinces
            )
        ):
            raise ValueError(f"Unknown province selection: {self.selected_provinces}")
