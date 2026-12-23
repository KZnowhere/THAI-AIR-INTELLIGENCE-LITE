"""Shared PM2.5 selection stages. Each instance owns a single training session."""

from __future__ import annotations

import numpy as np
import pandas as pd
from api.ml.portable_trees import (
    evaluate_lightgbm_regressor,
)
from sklearn.metrics import precision_recall_fscore_support, r2_score
from training.dual_model_config import (
    POOLED_FEATURE_VERSION,
)
from training.unified_runtime import evaluate_challenger


class SelectionStages:
    def _u_score(self):
        rows = []
        for task, models in [
            ("regression", self.U_REG),
            ("classification", self.U_CLS),
        ]:
            isreg = task == "regression"
            for part in self.U_PARTS:
                source = self.U_SPLITS[part] if isreg else self._rfsg_parts[part]
                ykey = self.U_Y if isreg else self.U_CC
                frame = (
                    source[[self.U_P, "date", "target_date", self.U_H, ykey]]
                    .copy()
                    .reset_index(drop=True)
                )
                if frame.duplicated([self.U_P, "date", self.U_H]).any():
                    raise ValueError("Duplicate forecast keys")
                preds = (self.U_REG_PRED if isreg else self.U_CLS_PRED)[part]
                for name in models:
                    frame[name] = preds[name]
                if not np.isfinite(frame[[ykey, *models]].to_numpy(float)).all():
                    raise ValueError("Missing paired values")
                frame.to_csv(
                    self.U_REPORT / f"{part}_{task}_pairs.csv.gz",
                    compression="gzip",
                    index=False,
                )
                for h, block in frame.groupby(self.U_H):
                    for pid, group in [("ALL", block), *block.groupby(self.U_P)]:
                        y = group[ykey].to_numpy()
                        for name in models:
                            p = group[name].to_numpy()
                            rec = dict(
                                run_id=self.FRESH_RF_RUN_ID,
                                partition=part,
                                task=task,
                                province_id=pid,
                                horizon=int(h),
                                model=name,
                                rows=len(y),
                            )
                            if isreg:
                                d = np.abs(p - y)
                                base = np.abs(group[self.U_BASE].to_numpy() - y).mean()
                                high = y > 37.5
                                rec.update(
                                    mae=float(d.mean()),
                                    rmse=float(np.sqrt(np.mean(d**2))),
                                    r2=float(r2_score(y, p))
                                    if len(y) > 1 and np.ptp(y) > 0
                                    else None,
                                    skill=1.0 - d.mean() / base if base > 0 else None,
                                    high_count=int(high.sum()),
                                    high_mae=d[high].mean() if high.any() else None,
                                )
                            else:
                                pr, rc, f1, support = precision_recall_fscore_support(
                                    y, p, labels=self.U_LABELS, zero_division=0
                                )
                                rec.update(
                                    accuracy=np.mean(y == p),
                                    macro_precision=pr.mean(),
                                    macro_recall=rc.mean(),
                                    macro_f1=f1.mean(),
                                    balanced_accuracy=rc.mean(),
                                    weighted_f1=np.average(f1, weights=support),
                                )
                                for i in range(5):
                                    rec.update(
                                        {
                                            f"support_{i + 1}": int(support[i]),
                                            f"recall_{i + 1}": float(rc[i]),
                                            f"precision_{i + 1}": float(pr[i]),
                                            f"f1_{i + 1}": float(f1[i]),
                                        }
                                    )
                            rows.append(rec)
        return pd.DataFrame(rows)

    def _u_export_hashes(self):
        return {
            p.name: self._u_sha(p.read_bytes())
            for p in self.U_REPORT.iterdir()
            if p.is_file() and (not p.name.startswith("selection"))
        }

    def evaluate(
        self,
    ):
        self._u_check("fitted", "scored", "selected", "reported", "ready")
        if self._split_fingerprint(self.split) != self.training_split_fingerprint:
            raise RuntimeError("Split changed after fitting")
        if self._u_proof() != self._U_SESSION["proof"]:
            raise RuntimeError("Model evidence changed")
        self.U_METRICS = self._u_score()
        if len(self.U_METRICS) != 2 * 21 * (7 + len(self.U_HORIZONS)) * 3:
            raise ValueError("Missing paired results")
        for part in self.U_PARTS:
            self.U_METRICS[self.U_METRICS["partition"].eq(part)].to_csv(
                self.U_REPORT / f"{part}_metrics.csv", index=False
            )
        self._U_SESSION.update(
            phase="scored",
            metrics=self._u_sha(self.U_METRICS.to_csv(index=False).encode()),
        )
        self.display(
            self.U_METRICS.query("province_id == 'ALL' and partition == 'validation'")[
                [
                    "task",
                    "model",
                    "horizon",
                    "rows",
                    "mae",
                    "rmse",
                    "r2",
                    "accuracy",
                    "macro_f1",
                ]
            ].reset_index(drop=True)
        )
        self._U_SESSION["exports"] = self._u_export_hashes()

    def _u_select(self, table):
        v = table.loc[table["partition"].eq("validation")]
        rr = v[v.task.eq("regression")]
        cs = v[(v.task == "classification") & (v.province_id == "ALL")]
        decisions = []
        for pid in self.U_PROVINCES:
            local = rr.loc[rr.province_id.eq(pid)]
            if (
                not np.isfinite(local["mae"]).all()
                or len(local) != 21
                or local.duplicated(["model", "horizon"]).any()
            ) or any(
                (
                    set(local.loc[local.model.eq(m), "horizon"]) != set(range(1, 8))
                    for m in self.U_REG
                )
            ):
                raise ValueError("Missing validation horizon")
            scores = local.groupby("model")["mae"].mean().to_dict()
            if not np.isfinite(list(scores.values())).all():
                raise ValueError("Invalid validation MAE")
            winner = min(self.U_REG[:2], key=scores.get)
            decisions.append(
                dict(
                    task="regression",
                    province_id=pid,
                    metric="mean_mae_d1_d7",
                    winner=winner,
                    original=self.U_LGB,
                    original_score=scores[self.U_LGB],
                    challenger=self.U_XGB,
                    challenger_score=scores[self.U_XGB],
                    persistence=scores[self.U_BASE],
                    beats_persistence=scores[winner] < scores[self.U_BASE],
                    runtime_supported=winner == self.U_LGB
                    or self.U_DEPLOYED["verified"],
                    release_profile_allowed=not self.U_CUSTOM,
                    registry_model=self.U_NAMES[winner] if not self.U_CUSTOM else None,
                )
            )
        if (
            not np.isfinite(cs["macro_f1"]).all()
            or cs.duplicated(["model", "horizon"]).any()
            or not np.isfinite(cs.macro_f1).all()
            or any(
                (
                    set(cs.loc[cs.model.eq(m), "horizon"]) != set(self.U_HORIZONS)
                    for m in self.U_CLS
                )
            )
        ):
            raise ValueError(
                "Missing or duplicate validation horizon for classification"
            )
        scores = cs.groupby("model")["macro_f1"].mean().to_dict()
        if (
            set(scores) != set(self.U_CLS)
            or not np.isfinite(list(scores.values())).all()
        ):
            raise ValueError("Invalid Macro F1")
        winner = max(self.U_CLS[:2], key=scores.get)
        decisions.append(
            dict(
                task="classification",
                province_id="ALL",
                metric="mean_macro_f1_d1_d7",
                winner=winner,
                original=self.U_RF,
                original_score=scores[self.U_RF],
                challenger=self.U_LR,
                challenger_score=scores[self.U_LR],
                persistence=scores[self.U_BASE],
                beats_persistence=scores[winner] > scores[self.U_BASE],
                runtime_supported=self.U_DEPLOYED["verified"],
                release_profile_allowed=not self.U_CUSTOM,
                registry_model=self.U_NAMES[winner] if not self.U_CUSTOM else None,
            )
        )
        return decisions

    def _u_verify_selection(self):
        self._u_check("selected", "reported", "ready")
        if (
            self._U_SESSION["proof"] != self._u_proof()
            or self._U_SESSION["exports"] != self._u_export_hashes()
            or self._U_SESSION["metrics"]
            != self._u_sha(self.U_METRICS.to_csv(index=False).encode())
            or (
                (self.U_REPORT / "selection.csv").read_bytes()
                != pd.DataFrame(self.U_SELECTION["decisions"])
                .to_csv(index=False)
                .encode()
            )
            or (
                self._U_SESSION["selection"]
                != self._u_sha(self._u_json(self.U_SELECTION).encode())
            )
            or (
                self._U_SESSION["selection"]
                != self._u_sha((self.U_REPORT / "selection_manifest.json").read_bytes())
            )
            or (
                self._U_SESSION["inventory"]
                != self._u_sha(self._u_json(self.U_INVENTORY).encode())
            )
            or (self.U_SELECTION["run_id"] != self.FRESH_RF_RUN_ID)
            or (self._U_SESSION["original_regression"] is not self.regression)
            or (self._U_SESSION["original_classifier"] is not self.classification)
        ):
            raise RuntimeError(
                "Stale or modified selection or model. Refusing to mix runs."
            )

    def _u_winner(self, pid, task):
        if pid not in self.U_PROVINCES or task not in ("regression", "classification"):
            raise ValueError("Unknown province or task")
        key = pid if task == "regression" else "ALL"
        return next(
            (
                r["winner"]
                for r in self.U_SELECTION["decisions"]
                if r["province_id"] == key and r["task"] == task
            )
        )

    def predict_unified(self, province_id, task, features):
        """One prepared feature row (Series or mapping). Returns the winning final refit prediction in Colab."""
        self._u_verify_selection()
        model = self._u_winner(province_id, task)
        x = np.asarray([features[c] for c in self.U_COLS], float)
        h = features[self.U_H]
        if h not in (range(1, 8) if task == "regression" else self.U_HORIZONS):
            raise ValueError("Untrained forecast horizon")
        for p in self.U_PROVINCES:
            if features["province_" + p.replace("-", "_")] != int(p == province_id):
                raise ValueError("Province one-hot mismatch")
        key = (
            "regression/" + province_id + "/"
            if task == "regression"
            else "classification/"
        ) + model
        blob = (self.U_PRIVATE / key / "runtime.json.gz").read_bytes()
        if self._u_sha(blob) != self.U_INVENTORY[key]["runtime_sha256"]:
            raise ValueError("Artifact hash mismatch")
        art = self._u_codec(blob)
        if (
            art["feature_cols"] != self.U_COLS
            or art["feature_version"] != POOLED_FEATURE_VERSION
        ):
            raise ValueError("Feature schema mismatch")
        if model in (self.U_XGB, self.U_LR):
            pred = evaluate_challenger(x, art)
        elif task == "regression":
            pred = evaluate_lightgbm_regressor(x, art)
        else:
            pred = self._u_serving_cls(x, art)
        result = {
            "run_id": self.FRESH_RF_RUN_ID,
            "model": model,
            "province_id": province_id,
            "horizon": int(h),
        }
        if task == "regression":
            result["pm25"] = float(pred)
        else:
            result.update(probabilities=pred, class_id=int(max(pred, key=pred.get)))
        return result

    def _u_apply_winners(self):
        self._u_verify_selection()
        return self._u_selected_tasks()

    def select(
        self,
    ):
        self._u_check("scored", "selected", "reported", "ready")
        if self._U_SESSION["metrics"] != self._u_sha(
            self.U_METRICS.to_csv(index=False).encode()
        ):
            raise RuntimeError("Metrics were modified")
        self.U_DEPLOYED = self._u_runtime_status()
        self.U_SELECTION = {
            "run_id": self.FRESH_RF_RUN_ID,
            "config_sha256": self.U_CONFIG_SHA,
            "split_sha256": self.training_split_fingerprint,
            "metric_sha256": self._U_SESSION["metrics"],
            "partition": "validation",
            "tie_break": "original",
            "deployed_runtime": self.U_DEPLOYED,
            "test_used_to_rank": False,
            "winner_is_not_activation": True,
            "decisions": self._u_select(self.U_METRICS),
        }
        self._U_SESSION.update(
            phase="selected",
            selection=self._u_sha(self._u_json(self.U_SELECTION).encode()),
        )
        self._u_write(self.U_REPORT / "selection_manifest.json", self.U_SELECTION)
        pd.DataFrame(self.U_SELECTION["decisions"]).to_csv(
            self.U_REPORT / "selection.csv", index=False
        )
        self.display(pd.DataFrame(self.U_SELECTION["decisions"]))
        print(
            "Local inference: predict_unified(province_id, task, prepared_feature_row)"
        )
        print("Release eligibility and live status are separate. See Cells 23–24.")
        self._U_REG_TASK, self._U_CLS_TASK = self._u_apply_winners()
