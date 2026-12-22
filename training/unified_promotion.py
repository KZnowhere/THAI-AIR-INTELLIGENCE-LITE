"""Compare the validation winners with the *serving* models on matching keys.

This retrospective gate does not change which candidate wins. It only vetoes
replacement. The latest complete post-fit origins are used, with equal weight
for each forecast horizon. Never compare registry scores from different dates.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from api.ml.portable_trees import evaluate_random_forest_classifier
from sklearn.metrics import f1_score
from training import unified_runtime as runtime
from training.dual_model_config import POOLED_FEATURE_COLUMNS, POOLED_FEATURE_VERSION
from training.pm25_classes import CLASS_IDS, THRESHOLD_VERSION, class_for_pm25

H = "forecast_horizon_days"
P = "province_id"
HORIZONS = tuple(range(1, 8))
MIN_ORIGINS = 30
MAX_ORIGINS = 365


def fit_end(row):
    """Registry validation_end is the last target used in the final refit."""
    params = row.get("model_params") or {}
    dates = [row.get("train_end"), row.get("validation_end")]
    if "fit_through" in params:
        dates.append(params["fit_through"])
    if any(not d or pd.isna(pd.Timestamp(d)) for d in dates):
        raise ValueError("Missing incumbent fit boundary")
    return max(map(pd.Timestamp, dates))


def paired_origins(frame, provinces, cutoff):
    if pd.isna(cutoff):
        raise ValueError("Missing candidate fit boundary")
    f = frame.loc[frame[P].isin(provinces) & frame.date.gt(cutoff)].copy()
    if (
        f.duplicated([P, "date", H]).any()
        or set(f[H]) != set(HORIZONS)
        or not (f.target_date == f.date + pd.to_timedelta(f[H], unit="D")).all()
    ):
        raise ValueError("Invalid paired keys")
    counts = f.groupby("date").size()
    dates = counts[counts == len(provinces) * len(HORIZONS)].index[-MAX_ORIGINS:]
    if len(dates) < MIN_ORIGINS:
        raise ValueError("Insufficient complete post-fit origins")
    return f.loc[f.date.isin(dates)].sort_values(["date", P, H])


def compare_scores(frame, task):
    cls = task == "classification"
    metric = "fixed5_macro_f1" if cls else "mae"
    scores = []
    if not np.isfinite(
        frame[["truth", "candidate", "incumbent"]].to_numpy(float)
    ).all():
        raise ValueError("Non-finite paired predictions")
    if (
        cls
        and not frame[["truth", "candidate", "incumbent"]].isin(CLASS_IDS).all().all()
    ):
        raise ValueError("Invalid class")
    for h in HORIZONS:
        part = frame.loc[frame[H].eq(h)]
        if part.empty:
            raise ValueError("Missing paired horizon")

        def score(pred):
            if cls:
                return float(
                    f1_score(
                        part.truth,
                        pred,
                        labels=CLASS_IDS,
                        average="macro",
                        zero_division=0,
                    )
                )
            return float((part.truth - pred).abs().mean())

        scores.append(
            dict(
                horizon=h,
                rows=len(part),
                candidate=score(part.candidate),
                incumbent=score(part.incumbent),
            )
        )
    new, old = [
        float(np.mean([r[k] for r in scores])) for k in ("candidate", "incumbent")
    ]
    win = (new > old if cls else new < old) and not bool(
        np.isclose(new, old, rtol=1e-6, atol=1e-5)
    )
    return dict(
        passed=win,
        reason="improvement" if win else "hold_no_improvement",
        metric=metric,
        candidate=new,
        incumbent=old,
        by_horizon=scores,
        origins=int(frame.date.nunique()),
        start=str(frame.date.min().date()),
        end=str(frame.date.max().date()),
        paired_sha256=sha256(
            frame[["date", P, H, "target_date", "truth", "candidate", "incumbent"]]
            .to_csv(index=False)
            .encode()
        ).hexdigest(),
    )


class Comparison:
    def __init__(self, run):
        self.run = run
        self.active = run._sa_active_map
        self.blobs = {}
        self.predictions = {}
        self.cutoff = run.split.validation.target_date.max()

    def artifact(self, row):
        uri = row.get("runtime_artifact_uri") or ""
        prefix = "storage://model-artifacts/"
        if (
            not uri.startswith(prefix)
            or row.get("eligibility_status") is not True
            or row.get("evidence_status") != "validated"
            or row.get("feature_version") != POOLED_FEATURE_VERSION
        ):
            raise ValueError("Unsupported incumbent metadata")
        if uri not in self.blobs:
            raw = self.run.sb.storage.from_("model-artifacts").download(
                uri[len(prefix) :]
            )
            if sha256(raw).hexdigest() != row.get("runtime_artifact_sha256"):
                raise ValueError("Checksum mismatch")
            self.blobs[uri] = (
                len(raw),
                sha256(raw).hexdigest(),
                self.run._u_codec(raw),
            )
        size, digest, a = self.blobs[uri]
        if (
            digest != row.get("runtime_artifact_sha256")
            or size != row.get("runtime_artifact_byte_size")
            or a.get("feature_version") != POOLED_FEATURE_VERSION
            or a.get("feature_cols") != list(POOLED_FEATURE_COLUMNS)
            or a.get("model_family") != row.get("serving_model_family")
            or a.get("task_type") != row["task_type"]
            or not row.get("run_id")
            or a.get("run_id", row["run_id"]) != row["run_id"]
        ):
            raise ValueError("Incumbent artifact binding mismatch")
        if a.get("artifact_schema") == runtime.SCHEMA:
            runtime.validate_binding(row, a)
        if row["task_type"] == "classification":
            if (
                row.get("threshold_version") != THRESHOLD_VERSION
                or a.get("province_id", "ALL") != "ALL"
            ):
                raise ValueError("Classifier schema mismatch")
        elif a.get("province_id", row[P]) != row[P] or row["model_params"].get(
            "trained_horizons"
        ) != list(HORIZONS):
            raise ValueError("Regression coverage mismatch")
        return a

    def regression(self, pid, frame):
        row = self.active[pid, "regression"]
        a = self.artifact(row)
        x = self.run._u_X(frame)
        values = []
        for date, h, v in zip(frame.date, frame[H], x, strict=True):
            key = (pid, date, h)
            if key not in self.predictions:
                self.predictions[key] = self.run._u_serving_reg(v, a)
            values.append(self.predictions[key])
        return values

    def compare(self, pid=None):
        cls = pid is None
        task = "classification" if cls else "regression"
        provinces = self.run.U_PROVINCES if cls else (pid,)
        if not any((p, task) in self.active for p in provinces):
            return dict(passed=True, reason="no_active_model", by_horizon=[])
        cutoff = self.cutoff
        classifiers = {}
        for p in provinces:
            row = self.active.get((p, task))
            if row:
                cutoff = max(cutoff, fit_end(row))
            if cls:
                a = self.artifact(row) if row else None
                supported = set()
                if (
                    row
                    and row["model_params"].get("serving_policy")
                    != "regression_threshold"
                ):
                    supported = {
                        h for h in HORIZONS if runtime.classifier_supports(row, a, h)
                    }
                    if 1 not in supported or (
                        a.get("classification_contract") and len(supported) != 7
                    ):
                        raise ValueError("Unverifiable classifier coverage")
                classifiers[p] = a, supported
                if len(supported) < 7:
                    cutoff = max(cutoff, fit_end(self.active[p, "regression"]))
        if cls:
            data = self.run._rfsg_parts["historical_test"]
            winner = self.run._u_winner(provinces[0], task)
            new = self.run.U_CLS_PRED["historical_test"][winner]
            truth = data.target_air_quality_class
        else:
            data = self.run.split.test
            new = self.run._U_REG_TASK.test_predictions
            truth = data.target_pm25
        frame = paired_origins(
            data.assign(candidate=np.asarray(new), truth=truth), provinces, cutoff
        ).reset_index(drop=True)
        frame["incumbent"] = np.nan
        for p, part in frame.groupby(P):
            if not cls:
                frame.loc[part.index, "incumbent"] = self.regression(p, part)
                continue
            a, supported = classifiers[p]
            direct = part[H].isin(supported)
            if direct.any():

                def label(v):
                    probs = (
                        runtime.evaluate_challenger(v, a)
                        if a.get("artifact_schema") == runtime.SCHEMA
                        else evaluate_random_forest_classifier(
                            v, a, class_ids=CLASS_IDS
                        )
                    )
                    if not np.isfinite([probs[str(c)] for c in CLASS_IDS]).all():
                        raise ValueError("Invalid probabilities")
                    return max(CLASS_IDS, key=lambda c: probs[str(c)])

                frame.loc[part[direct].index, "incumbent"] = [
                    label(v) for v in self.run._u_X(part[direct])
                ]
            if (~direct).any():
                other = part[~direct]
                frame.loc[other.index, "incumbent"] = [
                    class_for_pm25(v) for v in self.regression(p, other)
                ]
        return dict(compare_scores(frame, task), fit_through=str(cutoff.date()))

    def guarded(self, pid=None):
        try:
            return self.compare(pid)
        except Exception as exc:
            # Never surface credentials, storage URLs, or backend details in public evidence.
            return dict(
                passed=False,
                reason="hold_unverifiable_incumbent",
                error=type(exc).__name__,
                detail=str(exc)
                if type(exc) is ValueError
                and str(exc)
                in {
                    "Missing incumbent fit boundary",
                    "Insufficient complete post-fit origins",
                    "Invalid paired keys",
                    "Checksum mismatch",
                    "Unverifiable classifier coverage",
                    "Incumbent artifact binding mismatch",
                }
                else "Check active model metadata, coverage and storage",
                by_horizon=[],
            )
