"""Shared PM2.5 release stages. Each instance owns a single training session."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from api.ml.portable_trees import (
    ARTIFACT_SCHEMA,
    encode_artifact,
)
from training import unified_runtime as _urt
from training.balanced_activation_policy_v1 import (
    POLICY_VERSION,
    REGRESSION_HIGH_PM_THRESHOLD,
)
from training.balanced_activation_policy_v1 import (
    decide_regression_candidate as _sa_decide_regression_candidate,
)
from training.dual_model_config import (
    POOLED_FEATURE_COLUMNS,
    POOLED_FEATURE_VERSION,
)
from training.train_pooled_models import (
    build_registry_rows,
)
from training.unified_promotion import Comparison
from training.v5_7_5_activation_contract import apply_activation_plan as _sa_apply
from training.v5_7_5_activation_contract import (
    preflight_activation_plan as _sa_preflight,
)
from training.v5_7_5_activation_contract import rollback_activation as _sa_rollback
from training.v5_7_5_activation_contract import (
    validate_activation_plan as _sa_validate_plan,
)


class ReleaseStages:
    def _u_verify_cls_coverage(self):
        if tuple(self.U_HORIZONS) != tuple(range(1, 8)):
            raise RuntimeError("Invalid horizon configuration")
        for task, name in [
            (self.classification, self.U_RF),
            (self.U_LOGISTIC, self.U_LR),
        ]:
            art = task.runtime_artifact
            gates = task.parameters["horizon_checks"]
            if (
                self.U_INVENTORY["classification/" + name]["parity_horizons"]
                != list(self.U_HORIZONS)
                or art.get("trained_horizons") != list(self.U_HORIZONS)
                or art.get("run_id") != self.FRESH_RF_RUN_ID
                or (art.get("classification_contract") != _urt.CLASSIFICATION_CONTRACT)
                or ([g["horizon"] for g in gates] != list(self.U_HORIZONS))
                or (task.global_eligible != all((g["passed"] for g in gates)))
            ):
                raise RuntimeError("Incomplete or inconsistent classifier coverage")

    def _u_slot(self, pid, task):
        winner = self._u_winner(pid, task)
        key = (
            "regression/" + pid + "/" if task == "regression" else "classification/"
        ) + winner
        if self.U_CUSTOM:
            return "CUSTOM_PREVIEW_ONLY"
        if not self._u_deployed(pid, task):
            return "HOLD_EXTERNAL_RUNTIME_UNSUPPORTED"
        a = (
            self._U_REG_TASK.runtime_artifact[pid]
            if task == "regression"
            else self._U_CLS_TASK.runtime_artifact
        )
        if task == "classification" and (not self._U_CLS_TASK.global_eligible):
            return "HOLD_CLASSIFICATION_GATES"
        if self.U_INVENTORY[key]["family"] != a["model_family"]:
            raise RuntimeError("Wrong candidate family")
        return "CHECK_RELEASE_GATES"

    def readiness(
        self,
    ):
        if not vars(self).get("_U_SESSION"):
            raise RuntimeError(
                "ต้องใช้เซสชันที่ฝึกและสร้างรายงานใน Cell 21 หากเซสชันสิ้นสุดแล้ว ให้เริ่มรอบใหม่ใน PREVIEW"
            )
        self._u_verify_selection()
        if (
            self._U_SESSION["phase"] not in ("reported", "ready")
            or self._u_sha(self.U_ZIP.read_bytes()) != self._U_SESSION["zip_sha"]
        ):
            raise RuntimeError("Verify the report for this run in Cell 21 first.")
        if len(self.U_INVENTORY) != 42 or any(
            (r["parity_rows"] < 1 for r in self.U_INVENTORY.values())
        ):
            raise RuntimeError("Incomplete native/portable checks")
        self._u_verify_cls_coverage()
        self.display(
            self._u_horizon_gates()[["model", "horizon", "passed", "blockers"]]
        )
        self.U_READINESS = {
            "run_id": self.FRESH_RF_RUN_ID,
            "selection_sha256": self._U_SESSION["selection"],
            "report_sha256": self._U_SESSION["zip_sha"],
            "production_mutated": False,
            "historical_test_independent": False,
            "classification_gates": self._u_horizon_gates().to_dict("records"),
            "runtime_support": ["lightgbm"]
            + (
                ["random_forest", *list(_urt.MODELS)]
                if self.U_DEPLOYED["verified"]
                else []
            ),
            "deployment": self.U_DEPLOYED,
            "review_pending": True,
            "portable_checks": len(self.U_INVENTORY),
            "slots": [
                dict(
                    province_id=p,
                    task=task,
                    winner=self._u_winner(p, task),
                    state=self._u_slot(p, task),
                )
                for p in self.U_PROVINCES
                for task in ("regression", "classification")
            ],
        }
        self._u_write(self.U_ROOT / "unified_readiness.json", self.U_READINESS)
        self._U_SESSION["phase"] = "ready"
        print(
            "Run ID",
            self.FRESH_RF_RUN_ID,
            "| ตรวจไฟล์โมเดลแล้ว",
            len(self.U_INVENTORY),
            "ชุด",
        )
        self.display(
            pd.DataFrame(self.U_READINESS["slots"])
            .groupby(["task", "winner", "state"])
            .size()
            .rename("provinces")
            .reset_index()
        )
        if self.U_CUSTOM:
            print("CUSTOM ใช้ดูผล PREVIEW เท่านั้น")
        elif not self.U_DEPLOYED["verified"]:
            print(
                "ยังยืนยัน Runtime สำหรับ XGBoost และตัวจำแนกทั้งสองแบบ D+1–7 ไม่ได้ ระบบจะพักโมเดลกลุ่มนี้ไว้"
            )
        print("ตรวจแผนรายจังหวัดใน Cell 24 ด้วย PREVIEW / LOCKED")
        print("ผลตรวจเบื้องต้น", self.U_ROOT / "unified_readiness.json")

    def _u_cls_sample(self, pid):
        f = self._rfsg_parts["validation"]
        x = f.loc[f[self.U_P].eq(pid)].groupby(self.U_H).head(4)
        if set(x[self.U_H]) != set(self.U_HORIZONS):
            raise ValueError("Missing classification horizon in release sample")
        return self._u_X(x)

    def _u_name(self, pid, task):
        return self.U_NAMES[self._u_winner(pid, task)]

    def _u_identity(self, pid, task):
        key = self._u_key_for(pid, task)
        return self.U_INVENTORY[key]["runtime_sha256"]

    _active_columns = (
        "id,province_id,task_type,model_name,run_id,is_active,eligibility_status,evidence_status,"
        "train_end,validation_end,threshold_version,feature_version,runtime_artifact_uri,"
        "runtime_artifact_sha256,runtime_artifact_format,runtime_artifact_byte_size,"
        "serving_model_family,model_params"
    )

    def _active_snapshot(self):
        return sorted(
            (
                self.sb.table("model_registry")
                .select(self._active_columns)
                .eq("is_active", True)
                .execute()
                .data
                or []
            ),
            key=lambda r: str(r["id"]),
        )

    def _sa_check_active_unchanged(self):
        if self._u_json(self._active_snapshot()) != self._u_json(self._sa_active):
            raise RuntimeError(
                "Active champion changed since preview. Refuse production write."
            )

    def _sa_classifier_probabilities_native(self, X):
        matrix = np.asarray(X, dtype=float)
        values = np.asarray(self._U_CLS_TASK.model.predict_proba(matrix), dtype=float)
        labels = [int(i) for i in self._U_CLS_TASK.model.classes_]
        result = np.zeros((len(matrix), 5), dtype=float)
        for j, cid in enumerate(labels):
            if cid not in (1, 2, 3, 4, 5):
                raise RuntimeError("Selected classifier has an unknown target class")
            result[:, cid - 1] = values[:, j]
        return result

    def _sa_inactive_register(self):
        import joblib as _joblib
        from training.train_pooled_models import (
            _upload_or_verify_immutable_artifact as _upload_verified,
        )
        from training.train_pooled_models import _versions as _runtime_versions

        self._sa_check_active_unchanged()
        audit = {
            "release_policy": "unified_manual_inactive_registration_v3",
            "run_id": self.FRESH_RF_RUN_ID,
            "source_code": self.APPROVED_CODE_SHA,
            "source_view": "training_daily_summary_v3",
            "split_fingerprint": self.training_split_fingerprint,
            "canonical_qa": self.v592_qa,
            "classification_policy": self._U_CLS_TASK.parameters["experiment"]
            + "_with_regression_threshold_fallback",
            "unified_selection_sha256": self._U_SESSION["selection"],
            "config_sha256": self.U_CONFIG_SHA,
            "pipeline_version": self.NOTEBOOK_VERSION,
            "plan_sha256": self._u_plan_digest,
            "historical_test_role": "previously_inspected_quality_and_replacement_veto_no_reranking",
            "persistence_superiority_required": self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
            "operator_override_reason": None
            if self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY
            else "manual_release_no_persistence_gate",
            "runtime": self.U_DEPLOYED,
            "report_sha256": self._U_SESSION["zip_sha"],
            "operator_approved_for_inactive_registration": True,
        }
        rows = build_registry_rows(
            self.FRESH_RF_RUN_ID,
            self._sa_ids,
            self.split,
            self._U_REG_TASK,
            self._U_CLS_TASK,
            audit,
        )
        selected = {
            (x["province_id"], x["task_type"])
            for x in self._sa_activities
            if x["action"] == "activate_candidate"
        }
        rows = [r for r in rows if (r["province_id"], r["task_type"]) in selected]
        for _r in rows:
            if (
                self._u_slot(_r["province_id"], _r["task_type"])
                != "CHECK_RELEASE_GATES"
            ):
                raise PermissionError(
                    "Unsupported or CUSTOM winner in registration plan"
                )
            _pid, _task = (_r["province_id"], _r["task_type"])
            _family = self.U_INVENTORY[self._u_key_for(_pid, _task)]["family"]
            _name = self._u_name(_pid, _task)
            _r.update(
                model_name=_name,
                model_version=_name,
                model_family=_family,
                serving_model_family=_family,
                teacher_model_family=_family,
            )
            _r["model_params"].update(
                teacher_model_family=_family,
                serving_model_family=_family,
                runtime_kind=_urt.SCHEMA if _family in _urt.MODELS else ARTIFACT_SCHEMA,
                historical_test_independent=False,
                validation_choice=self._u_winner(_pid, _task),
                fit_through=str(self.split.validation.target_date.max().date()),
                unified_plan_sha256=self._u_plan_digest,
                source_sha256=self._REVIEWED_SOURCE_ARCHIVE_SHA256,
            )
            if _r["task_type"] == "classification":
                _r["model_params"].update(
                    experiment=self._U_CLS_TASK.parameters["experiment"],
                    resampling="none",
                    pooled_model=True,
                    global_test_metrics=self._U_CLS_TASK.test_metrics,
                )
                _r["model_params"].update(
                    trained_horizons=list(self.U_HORIZONS),
                    validated_horizons=list(self.U_HORIZONS),
                    classification_contract=_urt.CLASSIFICATION_CONTRACT,
                )
                _r["training_rows"] = len(self._rfsg_parts["train"])
                _r["validation_rows"] = len(self._rfsg_parts["validation"])
                _r["class_distribution"] = {
                    str(k): int(
                        (self._rfsg_data["target_air_quality_class"] == k).sum()
                    )
                    for k in self.U_LABELS
                }
        if len(rows) != len(selected) or not rows:
            raise RuntimeError("Incomplete or empty unified release registration")
        existing = (
            self.sb.table("model_registry")
            .select(
                "province_id,task_type,is_active,runtime_artifact_sha256,model_name"
            )
            .eq("run_id", self.FRESH_RF_RUN_ID)
            .execute()
            .data
            or []
        )
        if any((bool(x.get("is_active")) for x in existing)):
            raise RuntimeError(
                "Run already active: refusing destructive Registry re-upsert"
            )
        old_rows = {(str(x["province_id"]), str(x["task_type"])): x for x in existing}
        if len(old_rows) != len(existing) or set(old_rows) - selected:
            raise RuntimeError("Existing registry rows outside this plan")
        bucket = self.sb.storage.from_("model-artifacts")
        uploaded = set()
        decoded = {}
        checks = []
        for row in sorted(rows, key=lambda r: (r["province_id"], r["task_type"])):
            pid = row["province_id"]
            task = row["task_type"]
            if task == "regression":
                model = self._U_REG_TASK.model[pid]
                artifact = self._U_REG_TASK.runtime_artifact[pid]
                local = self.U_PRIVATE / self._u_key_for(pid, task)
                X = self._sa_val.loc[
                    self._sa_val["province_id"].eq(pid), POOLED_FEATURE_COLUMNS
                ].to_numpy(dtype=float)[:32]
                weight = float(
                    self._U_REG_TASK.parameters["by_province"][pid]["correction_weight"]
                )
                native = X[
                    :, POOLED_FEATURE_COLUMNS.index("pm25_mean")
                ] + weight * np.asarray(model.predict(X), dtype=float)
                check_served = lambda a: np.asarray(
                    [self._sa_infer(x, a) for x in X], dtype=float
                )
                prefix = f"{self.FRESH_RF_RUN_ID}/{pid}/regression"
            else:
                model = self._U_CLS_TASK.model
                artifact = self._U_CLS_TASK.runtime_artifact
                local = self.U_PRIVATE / self._u_key_for(pid, task)
                X = self._u_cls_sample(pid)
                native = self._sa_classifier_probabilities_native(X)
                check_served = lambda a: np.asarray(
                    [
                        [
                            self._sa_rf_infer(x, a, class_ids=(1, 2, 3, 4, 5))[str(c)]
                            for c in (1, 2, 3, 4, 5)
                        ]
                        for x in X
                    ],
                    dtype=float,
                )
                prefix = f"{self.FRESH_RF_RUN_ID}/pooled/{self._U_CLS_TASK.family}_classification"
            if artifact.get("feature_version") != POOLED_FEATURE_VERSION or list(
                artifact.get("feature_cols") or []
            ) != list(POOLED_FEATURE_COLUMNS):
                raise RuntimeError(f"{pid}/{task}: feature schema parity failed")
            local.mkdir(parents=True, exist_ok=True)
            native_file = local / "model.joblib"
            portable_file = local / "runtime.json.gz"
            expected = self.U_INVENTORY[self._u_key_for(pid, task)]
            if prefix not in decoded:
                native_bytes = native_file.read_bytes()
                portable_bytes = portable_file.read_bytes()
                if (
                    self._u_sha(native_bytes) != expected["native_sha256"]
                    or self._u_sha(portable_bytes) != expected["runtime_sha256"]
                ):
                    raise RuntimeError("Candidate files changed after PREVIEW")
                decoded[prefix] = (
                    _joblib.load(io.BytesIO(native_bytes)),
                    self._sa_decode(portable_bytes),
                )
            readback_model, unpacked = decoded[prefix]
            if task == "classification":
                test_native = self._u_native_prob(readback_model, X)
            else:
                test_native = X[
                    :, POOLED_FEATURE_COLUMNS.index("pm25_mean")
                ] + weight * np.asarray(readback_model.predict(X), dtype=float)
            if not np.allclose(test_native, native, rtol=1e-08, atol=1e-08):
                raise RuntimeError(f"{pid}/{task}: saved native Artifact mismatch")
            served = check_served(unpacked)
            if not np.allclose(
                native,
                served,
                atol=1e-08 if task == "classification" else 1e-05,
                rtol=1e-08 if task == "classification" else 1e-06,
            ):
                raise RuntimeError(f"{pid}/{task}: native vs portable serving mismatch")
            hashes = {
                "native": expected["native_sha256"],
                "portable": expected["runtime_sha256"],
            }
            old = old_rows.get((pid, task))
            if old and (
                old.get("model_name") != row["model_name"]
                or old.get("runtime_artifact_sha256") != hashes["portable"]
            ):
                raise RuntimeError(f"{pid}/{task}: immutable Registry SHA conflict")
            for basename, path, sha in [
                ("model.joblib", native_file, hashes["native"]),
                ("runtime.json.gz", portable_file, hashes["portable"]),
            ]:
                if (prefix, basename) not in uploaded:
                    _upload_verified(bucket, f"{prefix}/{basename}", path, sha)
                    uploaded.add((prefix, basename))
            row["artifact_ref"] = f"artifacts/{prefix}/model.joblib"
            row.update(
                {
                    "artifact_uri": f"storage://model-artifacts/{prefix}/model.joblib",
                    "artifact_sha256": hashes["native"],
                    "artifact_byte_size": native_file.stat().st_size,
                    "artifact_content_type": "application/octet-stream",
                    "runtime_artifact_uri": f"storage://model-artifacts/{prefix}/runtime.json.gz",
                    "runtime_artifact_sha256": hashes["portable"],
                    "runtime_artifact_byte_size": portable_file.stat().st_size,
                    "runtime_artifact_format": "json+gzip",
                    "dependency_lock": dict(
                        _runtime_versions(), xgboost=xgb.__version__
                    ),
                    "eligibility_status": True,
                    "evidence_status": "validated",
                    "eligibility_reason": row["model_name"]
                    + "_passed_selected_release_policy",
                    "source": "training_daily_summary_v3",
                    "code_version": self.APPROVED_CODE_SHA,
                    "is_active": False,
                }
            )
            if row["serving_model_family"] in _urt.MODELS:
                _urt.validate_binding(row, unpacked)
            if task == "classification" and (
                not all(
                    (
                        _urt.classifier_supports(row, unpacked, h)
                        for h in self.U_HORIZONS
                    )
                )
            ):
                raise RuntimeError("Invalid seven-day registry binding")
            checks.append(
                {
                    "province_id": pid,
                    "task_type": task,
                    "model_name": row["model_name"],
                    "portable_sha256": hashes["portable"],
                    "runtime_bytes": portable_file.stat().st_size,
                }
            )
        self._sa_check_active_unchanged()
        self.sb.rpc("fn_upsert_model_registry", {"rows": rows}).execute()
        registered = (
            self.sb.table("model_registry")
            .select(
                "province_id,task_type,run_id,model_name,is_active,eligibility_status,evidence_status,runtime_artifact_sha256"
            )
            .eq("run_id", self.FRESH_RF_RUN_ID)
            .execute()
            .data
            or []
        )
        bykey = {(str(x["province_id"]), str(x["task_type"])): x for x in registered}
        for row in rows:
            key = (row["province_id"], row["task_type"])
            found = bykey.get(key)
            if (
                not found
                or found.get("is_active")
                or found.get("eligibility_status") is not True
                or (found.get("evidence_status") != "validated")
                or (
                    found.get("runtime_artifact_sha256")
                    != row["runtime_artifact_sha256"]
                )
                or (found.get("model_name") != row["model_name"])
            ):
                raise RuntimeError(f"{key}: inactive Registry readback failed")
        receipt = {
            "status": "REGISTERED_INACTIVE",
            "run_id": self.FRESH_RF_RUN_ID,
            "registered": sorted(selected),
            "checks": checks,
            "active_model_changed": False,
        }
        (self._sa_output / "inactive_registration_receipt.json").write_text(
            json.dumps(receipt, indent=2, default=str), encoding="utf-8"
        )
        return receipt

    def _sa_verified_registry_for_activation(self):
        selected = {
            (x["province_id"], x["task_type"])
            for x in self._sa_activities
            if x["action"] == "activate_candidate"
        }
        registered = (
            self.sb.table("model_registry")
            .select(
                "province_id,task_type,run_id,model_name,is_active,eligibility_status,evidence_status,runtime_artifact_uri,runtime_artifact_sha256,runtime_artifact_byte_size,runtime_artifact_format,serving_model_family,feature_version,threshold_version,model_params"
            )
            .eq("run_id", self.FRESH_RF_RUN_ID)
            .execute()
            .data
            or []
        )
        matched = {(str(x["province_id"]), str(x["task_type"])): x for x in registered}
        if set(matched) != selected or len(registered) != len(selected):
            raise RuntimeError("Registry slot mismatch")
        remote_cache = {}
        for pid, task in sorted(selected):
            row = matched.get((pid, task))
            name = self._u_name(pid, task)
            if (
                not row
                or row.get("model_name") != name
                or row.get("is_active")
                or (row.get("eligibility_status") is not True)
                or (row.get("evidence_status") != "validated")
                or (
                    not str(row.get("runtime_artifact_uri") or "").startswith(
                        "storage://model-artifacts/"
                    )
                )
                or (len(str(row.get("runtime_artifact_sha256") or "")) != 64)
            ):
                raise RuntimeError(
                    f"{pid}/{task}: inactive registered candidate not verified"
                )
            uri = row["runtime_artifact_uri"]
            if uri not in remote_cache:
                payload = self.sb.storage.from_("model-artifacts").download(
                    uri.removeprefix("storage://model-artifacts/")
                )
                if self._u_sha(payload) != row["runtime_artifact_sha256"]:
                    raise RuntimeError("Storage hash mismatch")
                remote_cache[uri] = (payload, self._sa_decode(payload))
            blob, artifact = remote_cache[uri]
            if (
                len(blob) != int(row.get("runtime_artifact_byte_size") or -1)
                or hashlib.sha256(blob).hexdigest() != row["runtime_artifact_sha256"]
            ):
                raise RuntimeError(f"{pid}/{task}: Storage-backed Artifact mismatch")
            if artifact.get("artifact_schema") == _urt.SCHEMA:
                _urt.validate_binding(row, artifact)
            if task == "classification" and (
                not all(
                    (
                        _urt.classifier_supports(row, artifact, h)
                        for h in self.U_HORIZONS
                    )
                )
            ):
                raise RuntimeError("Invalid stored classification coverage")
            if (
                row["model_params"].get("audit", {}).get("plan_sha256")
                != self._u_plan_digest
            ):
                raise RuntimeError("Registry plan mismatch")
            _u_path = (
                "regression/" + pid + "/" if task == "regression" else "classification/"
            ) + self._u_winner(pid, task)
            if self._u_sha(blob) != self.U_INVENTORY[_u_path]["runtime_sha256"]:
                raise RuntimeError("Stored artifact does not match selected winner")
            if task == "classification":
                X = self._u_cls_sample(pid)
                native = self._sa_classifier_probabilities_native(X)
                served = np.asarray(
                    [
                        [
                            self._sa_rf_infer(x, artifact, class_ids=(1, 2, 3, 4, 5))[
                                str(c)
                            ]
                            for c in (1, 2, 3, 4, 5)
                        ]
                        for x in X
                    ],
                    dtype=float,
                )
            else:
                X = self._sa_val.loc[
                    self._sa_val["province_id"].eq(pid), POOLED_FEATURE_COLUMNS
                ].to_numpy(dtype=float)[:24]
                weight = float(
                    self._U_REG_TASK.parameters["by_province"][pid]["correction_weight"]
                )
                native = X[
                    :, POOLED_FEATURE_COLUMNS.index("pm25_mean")
                ] + weight * np.asarray(
                    self._U_REG_TASK.model[pid].predict(X), dtype=float
                )
                served = np.asarray(
                    [self._sa_infer(x, artifact) for x in X], dtype=float
                )
            if not np.allclose(
                native,
                served,
                atol=1e-08 if task == "classification" else 1e-05,
                rtol=1e-08 if task == "classification" else 1e-06,
            ):
                raise RuntimeError(f"{pid}/{task}: Production runtime parity mismatch")
        return sorted(selected)

    def release(
        self,
    ):
        if not vars(self).get("_U_SESSION") or "U_READINESS" not in vars(self):
            raise RuntimeError(
                "ให้ตรวจ Production Readiness ใน Cell 23 ของรอบฝึกนี้ก่อน แล้วดูแผนใน PREVIEW"
            )
        self._u_verify_selection()
        self._u_check("ready")
        self._u_verify_cls_coverage()
        if (
            self.U_DEPLOYED != self.U_SELECTION["deployed_runtime"]
            or self._u_runtime_status() != self.U_DEPLOYED
        ):
            raise RuntimeError(
                "Deployment changed. Repeat Cells 20–24 in PREVIEW, then REGISTER the new reviewed plan."
            )
        self._U_REG_TASK, self._U_CLS_TASK = self._u_apply_winners()
        if (
            self.WORKFLOW_MODE != self.SELECTIVE_RELEASE_MODE
            or self.RELEASE_RESUME_RUN_ID
        ):
            raise RuntimeError(
                "Use Cell 02 then 02A in this same session before release."
            )
        if self.U_CUSTOM and self.WORKFLOW_MODE != "PREVIEW":
            raise PermissionError(
                "CUSTOM results are preview only. Original active models remain unchanged."
            )
        if self._split_fingerprint(self.split) != self.training_split_fingerprint:
            raise RuntimeError("Training rows changed after model selection.")
        if self._U_SESSION["zip_sha"] != self._u_sha(self.U_ZIP.read_bytes()):
            raise RuntimeError("Report changed after selection.")
        if self.WORKFLOW_MODE != "PREVIEW":
            if (
                self.OPERATOR_APPROVAL_UI != "APPROVED"
                or self.RELEASE_RUN_ID_UI.strip() != self.FRESH_RF_RUN_ID
                or self.SELECTIVE_PROMOTION_APPROVED_RUN_ID != self.FRESH_RF_RUN_ID
            ):
                raise PermissionError("Explicit approval and reviewed Run ID required.")
            if self.WORKFLOW_MODE == "ACTIVATE" and (
                self.RUNTIME_E2E_UI != "VERIFIED"
                or self.STAGING_ROLLBACK_UI != "VERIFIED"
            ):
                raise PermissionError("Verify E2E and staging rollback first.")
            if "preview" not in self._U_SESSION:
                raise RuntimeError("Review a PREVIEW plan first.")
            _u_checked_keys = set()
            for _u_pid in self.U_PROVINCES:
                for _u_task in ("regression", "classification"):
                    if self._u_slot(_u_pid, _u_task) != "CHECK_RELEASE_GATES":
                        continue
                    _u_key = (
                        "regression/" + _u_pid + "/"
                        if _u_task == "regression"
                        else "classification/"
                    ) + self._u_winner(_u_pid, _u_task)
                    if _u_key in _u_checked_keys:
                        continue
                    _u_checked_keys.add(_u_key)
                    _u_art = (
                        self._U_REG_TASK.runtime_artifact[_u_pid]
                        if _u_task == "regression"
                        else self._U_CLS_TASK.runtime_artifact
                    )
                    if (
                        self._u_sha(encode_artifact(_u_art))
                        != self.U_INVENTORY[_u_key]["runtime_sha256"]
                    ):
                        raise RuntimeError("Fitted candidate changed since comparison.")
        if POLICY_VERSION != self.REGRESSION_RELEASE_POLICY_VERSION:
            raise RuntimeError("Policy version mismatch")
        self._sa_decode, self._sa_infer, self._sa_rf_infer = (
            self._u_codec,
            self._u_serving_reg,
            self._u_serving_cls,
        )
        self._sa_ids = tuple(sorted((str(x) for x in self.selected_provinces)))
        if not (len(self._sa_ids) == 20 and len(set(self._sa_ids)) == 20):
            raise ValueError(
                "Failed check: len(self._sa_ids) == 20 and len(set(self._sa_ids)) == 20"
            )
        if not (
            len(self._U_REG_TASK.province_metrics) == 20
            and set(self._U_REG_TASK.province_metrics) == set(self._sa_ids)
        ):
            raise ValueError(
                "Failed check: len(self._U_REG_TASK.province_metrics) == 20 and set(self._U_REG_TASK.province_metrics) == set(self._sa_ids)"
            )
        if not self._U_REG_TASK.validation_predictions is not None:
            raise ValueError(
                "Failed check: self._U_REG_TASK.validation_predictions is not None"
            )
        if not len(self._U_REG_TASK.validation_predictions) == len(
            self.split.validation
        ):
            raise ValueError(
                "Failed check: len(self._U_REG_TASK.validation_predictions) == len(self.split.validation)"
            )
        if not (str(self.FRESH_RF_RUN_ID) and len(str(self.FRESH_RF_RUN_ID)) == 36):
            raise ValueError(
                "Failed check: str(self.FRESH_RF_RUN_ID) and len(str(self.FRESH_RF_RUN_ID)) == 36"
            )
        if not (
            len(self.split.validation["date"].unique()) == 365
            and len(self.split.test["date"].unique()) == 365
        ):
            raise ValueError(
                "Failed check: len(self.split.validation['date'].unique()) == 365 and len(self.split.test['date'].unique()) == 365"
            )
        if not (isinstance(self._U_CLS_TASK, object) and self._U_CLS_TASK is not None):
            raise ValueError(
                "Failed check: isinstance(self._U_CLS_TASK, object) and self._U_CLS_TASK is not None"
            )
        if not self._U_CLS_TASK.task_type == "classification":
            raise ValueError(
                "Failed check: self._U_CLS_TASK.task_type == 'classification'"
            )
        if not self.U_CUSTOM and (
            self._U_CLS_TASK.family,
            self._U_CLS_TASK.parameters.get("experiment"),
        ) != (
            ("random_forest", "B_RF_GRID_NO_SMOTE")
            if self._u_winner(self._sa_ids[0], "classification") == self.U_RF
            else ("logistic_regression", "LOGISTIC_STANDARDIZED")
        ):
            raise RuntimeError("Incorrect classification candidate")
        if not self._U_CLS_TASK.parameters.get("resampling") == "none":
            raise ValueError(
                "Failed check: self._U_CLS_TASK.parameters.get('resampling') == 'none'"
            )
        if (
            not self._U_CLS_TASK.runtime_artifact["feature_version"]
            == POOLED_FEATURE_VERSION
        ):
            raise ValueError(
                "Failed check: self._U_CLS_TASK.runtime_artifact['feature_version'] == POOLED_FEATURE_VERSION"
            )
        if not self._U_CLS_TASK.runtime_artifact["feature_cols"] == list(
            POOLED_FEATURE_COLUMNS
        ):
            raise ValueError(
                "Failed check: self._U_CLS_TASK.runtime_artifact['feature_cols'] == list(POOLED_FEATURE_COLUMNS)"
            )
        if not (
            self.REGRESSION_MINIMUM_SKILL == 0.045
            and self.REGRESSION_RELEASE_CONDITIONAL_FLOOR == 0.04
            and (self.REGRESSION_STANDARD_SKILL == 0.045)
        ):
            raise ValueError(
                "Failed check: self.REGRESSION_MINIMUM_SKILL == 0.045 and self.REGRESSION_RELEASE_CONDITIONAL_FLOOR == 0.04 and (self.REGRESSION_STANDARD_SKILL == 0.045)"
            )
        _sa_nonlocal = [
            str(x)
            for x in self._U_REG_TASK.global_reasons
            if str(x) not in ("eligible", "skill_below_threshold")
            and (not str(x).startswith("province_gate_failed:"))
            and (not str(x).startswith("warning:"))
        ]
        _sa_train_end = pd.Timestamp(self.split.train["date"].max()).date()
        self._sa_val_start = pd.Timestamp(self.split.validation["date"].min()).date()
        _sa_val_end = pd.Timestamp(self.split.validation["date"].max()).date()
        if not _sa_train_end < self._sa_val_start:
            raise ValueError("Failed check: _sa_train_end < self._sa_val_start")
        _sa_qa_ok = bool(
            isinstance(self.v592_qa, dict) and self.v592_qa.get("passed") is True
        )
        _sa_frozen_qa_ok = _sa_qa_ok
        _sa_canonical_fingerprint_matches = (
            self.canonical_reconciliation_summary.get("semantic_dataset_fingerprint")
            == self.U_SPEC["data_fingerprint"]
        )
        _sa_qa_ok = _sa_qa_ok and bool(
            self.v592_qa.get("production_source_parity_verified", False)
        )
        _sa_qa_ok = _sa_qa_ok and _sa_canonical_fingerprint_matches
        self._sa_val = self.split.validation.loc[
            self.split.validation["forecast_horizon_days"].eq(1)
        ].copy()
        _sa_val_predictions = np.asarray(
            self._U_REG_TASK.validation_predictions, dtype=float
        )[self.split.validation["forecast_horizon_days"].eq(1).to_numpy()]
        if not (
            len(self._sa_val) == 20 * 365
            and len(_sa_val_predictions) == len(self._sa_val)
        ):
            raise ValueError(
                "Failed check: len(self._sa_val) == 20 * 365 and len(_sa_val_predictions) == len(self._sa_val)"
            )
        self._sa_active = self._active_snapshot()
        if any(
            r["province_id"] not in self._sa_ids
            or r["task_type"] not in ("regression", "classification")
            for r in self._sa_active
        ):
            raise RuntimeError("Unexpected active registry scope")
        self._sa_active_map = {
            (str(r["province_id"]), str(r["task_type"])): r for r in self._sa_active
        }
        if not len(self._sa_active_map) == len(self._sa_active):
            raise ValueError(
                "Failed check: len(self._sa_active_map) == len(self._sa_active)"
            )
        self._sa_rows = []
        self._sa_activities = []
        comparator = Comparison(self)
        self.comparisons = {"classification": comparator.guarded(), "regression": {}}
        cls_replace = bool(
            _sa_qa_ok
            and self.comparisons["classification"]["passed"]
            and self._U_CLS_TASK.global_eligible
            and all(
                self._u_slot(p, "classification") == "CHECK_RELEASE_GATES"
                and self._U_CLS_TASK.province_metrics[p].get("eligible") is True
                for p in self._sa_ids
            )
        )

        for _sa_pid in self._sa_ids:
            _sa_metric = self._U_REG_TASK.province_metrics[_sa_pid]
            _sa_local_mask = self._sa_val["province_id"].eq(_sa_pid).to_numpy()
            _sa_local = self._sa_val.loc[_sa_local_mask]
            _sa_truth = _sa_local["target_pm25"].to_numpy(dtype=float)
            _sa_baseline = _sa_local["pm25_mean"].to_numpy(dtype=float)
            _sa_candidate = _sa_val_predictions[_sa_local_mask]
            _sa_base_mae = (
                float(np.mean(np.abs(_sa_truth - _sa_baseline)))
                if len(_sa_local) == 365
                else float("nan")
            )
            _sa_new_mae = (
                float(np.mean(np.abs(_sa_truth - _sa_candidate)))
                if len(_sa_local) == 365
                else float("nan")
            )
            _sa_new_skill = (
                1.0 - _sa_new_mae / _sa_base_mae if _sa_base_mae > 0 else float("nan")
            )
            _sa_historical = self._v575_strict_regression_candidate(_sa_metric)
            _sa_local_original_failures = tuple(
                (
                    str(x)
                    for x in _sa_metric.get("eligibility_reasons", ())
                    if str(x) not in ("eligible", "skill_below_threshold")
                )
            )
            _sa_parity_ok = False
            _sa_parity_reason = ""
            try:
                _sa_artifact = self._U_REG_TASK.runtime_artifact[_sa_pid]
                if not _sa_artifact["feature_version"] == POOLED_FEATURE_VERSION:
                    raise ValueError(
                        "Failed check: _sa_artifact['feature_version'] == POOLED_FEATURE_VERSION"
                    )
                if not list(_sa_artifact["feature_cols"]) == list(
                    POOLED_FEATURE_COLUMNS
                ):
                    raise ValueError(
                        "Failed check: list(_sa_artifact['feature_cols']) == list(POOLED_FEATURE_COLUMNS)"
                    )
                _sa_features = _sa_local.loc[:, POOLED_FEATURE_COLUMNS].to_numpy(
                    dtype=float
                )
                _sa_indices = np.unique(
                    np.linspace(
                        0,
                        len(_sa_features) - 1,
                        num=min(48, len(_sa_features)),
                        dtype=int,
                    )
                )
                _sa_transform = _sa_artifact.get("prediction_transform") or {}
                if _sa_transform.get("kind") != "persistence_residual_blend":
                    raise ValueError(
                        "unsupported serving regression prediction transform"
                    )
                _sa_weight = float(
                    self._U_REG_TASK.parameters["by_province"][_sa_pid][
                        "correction_weight"
                    ]
                )
                if not np.isclose(
                    _sa_weight,
                    float(_sa_transform.get("correction_weight", float("nan"))),
                    atol=1e-12,
                    rtol=1e-12,
                ):
                    raise ValueError(
                        "exported correction weight differs from trained model configuration"
                    )
                _sa_sample = _sa_features[_sa_indices]
                _sa_native = _sa_sample[
                    :, POOLED_FEATURE_COLUMNS.index("pm25_mean")
                ] + _sa_weight * np.asarray(
                    self._U_REG_TASK.model[_sa_pid].predict(_sa_sample), dtype=float
                )
                _sa_portable = np.asarray(
                    [self._sa_infer(v, _sa_artifact) for v in _sa_sample], dtype=float
                )
                _sa_parity_ok = bool(
                    np.allclose(_sa_portable, _sa_native, atol=1e-05, rtol=1e-06)
                )
                if not _sa_parity_ok:
                    _sa_parity_reason = (
                        "final refit native vs exported serving artifact differs"
                    )
            except Exception as _sa_error:
                _sa_parity_reason = f"{type(_sa_error).__name__}: {_sa_error}"[:180]
            _sa_high_mask = _sa_truth > REGRESSION_HIGH_PM_THRESHOLD
            _sa_high_support = int(_sa_high_mask.sum())
            _sa_high_mae = (
                float(
                    np.mean(
                        np.abs(_sa_truth[_sa_high_mask] - _sa_candidate[_sa_high_mask])
                    )
                )
                if _sa_high_support
                else None
            )
            _sa_high_baseline = (
                float(
                    np.mean(
                        np.abs(_sa_truth[_sa_high_mask] - _sa_baseline[_sa_high_mask])
                    )
                )
                if _sa_high_support
                else None
            )
            _sa_active_reg = self._sa_active_map.get((_sa_pid, "regression"))
            paired = self.comparisons["regression"][_sa_pid] = comparator.guarded(
                _sa_pid
            )
            if self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY:
                _sa_policy = _sa_decide_regression_candidate(
                    test_skill=float(_sa_historical["skill"]),
                    validation_skill=float(_sa_new_skill),
                    validation_mae=float(_sa_new_mae),
                    persistence_validation_mae=float(_sa_base_mae),
                    test_rows=int(_sa_historical["test_rows"]),
                    validation_rows=len(_sa_local),
                    high_pm_support=_sa_high_support,
                    high_pm_mae=_sa_high_mae,
                    high_pm_persistence_mae=_sa_high_baseline,
                    native_portable_parity=_sa_parity_ok,
                    source_qa_passed=_sa_qa_ok,
                    other_training_failures=tuple(_sa_local_original_failures)
                    + tuple(_sa_nonlocal),
                    champion_present=False,
                    champion_validation_mae=None,
                )
            else:
                _sa_absolute_reasons = []
                _sa_test_mae = float(_sa_metric.get("mae", float("nan")))
                _sa_test_rmse = float(_sa_metric.get("rmse", float("nan")))
                if len(_sa_local) != 365 or int(_sa_historical["test_rows"]) < 365:
                    _sa_absolute_reasons.append(
                        "incomplete_chronological_validation_or_test"
                    )
                if not (
                    np.isfinite(_sa_new_mae)
                    and _sa_new_mae >= 0
                    and np.isfinite(_sa_test_mae)
                    and (_sa_test_mae >= 0)
                    and np.isfinite(_sa_test_rmse)
                    and (_sa_test_rmse >= 0)
                ):
                    _sa_absolute_reasons.append(
                        "non_finite_or_invalid_absolute_mae_rmse"
                    )
                if not _sa_parity_ok:
                    _sa_absolute_reasons.append(
                        "native_portable_parity_failed:" + _sa_parity_reason
                    )
                _sa_absolute_reasons.extend(
                    (
                        "training:" + x
                        for x in (*_sa_local_original_failures, *_sa_nonlocal)
                        if not any(
                            (
                                k in x.lower()
                                for k in (
                                    "skill_below_threshold",
                                    "not_below_persistence",
                                    "not_above_persistence",
                                    "not_better_than_persistence",
                                )
                            )
                        )
                    )
                )
                _sa_policy = {
                    "eligible": not _sa_absolute_reasons,
                    "grade": "absolute_holdout_baseline_waived",
                    "reasons": _sa_absolute_reasons
                    or ["absolute_holdout_and_runtime_parity_passed"],
                    "high_pm_mae_ratio": None,
                    "champion_relative_gain": None,
                }
            _sa_unified_state = self._u_slot(_sa_pid, "regression")
            if _sa_unified_state != "CHECK_RELEASE_GATES":
                _sa_policy = dict(
                    _sa_policy,
                    eligible=False,
                    grade="hold",
                    reasons=[_sa_unified_state],
                )
            if not paired["passed"] or not _sa_qa_ok:
                _sa_policy = dict(
                    _sa_policy,
                    eligible=False,
                    grade="hold",
                    reasons=[
                        *_sa_policy["reasons"],
                        paired["reason"] if _sa_qa_ok else "source_qa_failed",
                    ],
                )
            _sa_eligible = bool(_sa_policy["eligible"])
            _sa_win = _sa_eligible
            if _sa_win:
                _sa_action = "activate_candidate"
            else:
                _sa_action = (
                    "hold_previous"
                    if _sa_active_reg is not None
                    else "deactivate_to_fallback"
                )
            self._sa_activities.append(
                {
                    "province_id": _sa_pid,
                    "task_type": "regression",
                    "action": _sa_action,
                    **(
                        {"model_name": self._u_name(_sa_pid, "regression")}
                        if _sa_action == "activate_candidate"
                        else {}
                    ),
                }
            )
            _sa_reasons = list(_sa_policy["reasons"])
            if _sa_action == "activate_candidate":
                _sa_reasons = ["candidate_selected_pending_release_gates"]
                if _sa_policy["grade"] == "conditional":
                    _sa_reasons.append(
                        "conditional_4.0_to_4.5_percent_skill_with_high_pm_safety"
                    )
            self._sa_rows.append(
                {
                    "province_id": _sa_pid,
                    "winner": self._u_winner(_sa_pid, "regression"),
                    "winner_runtime_gate": _sa_unified_state,
                    "classification_winner": self._u_winner(_sa_pid, "classification"),
                    "classification_runtime_gate": self._u_slot(
                        _sa_pid, "classification"
                    ),
                    "test_skill": _sa_historical["skill"],
                    "validation_skill": _sa_new_skill,
                    "validation_mae_candidate": _sa_new_mae,
                    "paired_mae_champion": paired.get("incumbent"),
                    "paired_mae_candidate": paired.get("candidate"),
                    "runtime_parity": _sa_parity_ok,
                    "runtime_parity_note": _sa_parity_reason,
                    "candidate_eligible": _sa_eligible,
                    "policy_version": self.REGRESSION_RELEASE_POLICY_VERSION,
                    "policy_grade": _sa_policy["grade"],
                    "high_pm_support": _sa_high_support,
                    "high_pm_mae_ratio": _sa_policy["high_pm_mae_ratio"],
                    "champion_relative_gain": _sa_policy["champion_relative_gain"],
                    "champion_compare": paired["reason"],
                    "classification_compare": self.comparisons["classification"][
                        "reason"
                    ],
                    "action": _sa_action,
                    "decision_reasons": _sa_reasons,
                    "historical_test_rows": _sa_historical["test_rows"],
                }
            )
            _sa_prior_rf = self._sa_active_map.get((_sa_pid, "classification"))
            _sa_rf_ready = cls_replace
            _sa_rf_action = (
                "activate_candidate"
                if _sa_rf_ready
                else "hold_previous"
                if _sa_prior_rf is not None
                else "deactivate_to_regression_threshold"
            )
            self._sa_rows[-1].update(
                classification_action=_sa_rf_action,
                classification_eligible=_sa_rf_ready,
                classification_gate_evidence=self._U_CLS_TASK.global_reasons
                if not self.U_CUSTOM
                else ["CUSTOM_PREVIEW_ONLY"],
            )
            self._sa_activities.append(
                {
                    "province_id": _sa_pid,
                    "task_type": "classification",
                    "action": _sa_rf_action,
                    **(
                        {"model_name": self._u_name(_sa_pid, "classification")}
                        if _sa_rf_ready
                        else {}
                    ),
                }
            )
        _sa_validate_plan(self._sa_activities, expected_provinces=self._sa_ids)
        self._u_plan_digest = self._u_sha(
            self._u_json(
                dict(
                    run=self.FRESH_RF_RUN_ID,
                    selection=self._U_SESSION["selection"],
                    runtime=self.U_DEPLOYED,
                    report=self._U_SESSION["zip_sha"],
                    proof=self._U_SESSION["proof"],
                    inventory=self._U_SESSION["inventory"],
                    actions=self._sa_activities,
                    active=self._sa_active,
                    comparisons=self.comparisons,
                    qa=_sa_qa_ok,
                    source=self._REVIEWED_SOURCE_ARCHIVE_SHA256,
                    persistence_required=self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
                )
            ).encode()
        )
        if self.WORKFLOW_MODE == "PREVIEW":
            self._U_SESSION["preview"] = self._u_plan_digest
        elif self._U_SESSION["preview"] != self._u_plan_digest:
            raise RuntimeError(
                "Active rows, policy or proposed plan changed since PREVIEW. Review again."
            )
        if (
            self.WORKFLOW_MODE == "ACTIVATE"
            and self._U_SESSION.get("registered") != self._u_plan_digest
        ):
            raise RuntimeError(
                "Use approved REGISTER for this exact plan in this session first."
            )
        self._sa_n_activate = sum(
            (x["action"] == "activate_candidate" for x in self._sa_activities)
        )
        _sa_n_rf_activate = sum(
            (
                x["task_type"] == "classification"
                and x["action"] == "activate_candidate"
                for x in self._sa_activities
            )
        )
        _sa_n_hold = sum((x["action"] == "hold_previous" for x in self._sa_activities))
        _sa_n_fallback = sum(
            (x["action"].startswith("deactivate_to_") for x in self._sa_activities)
        )
        _sa_preview = {
            "matched_evidence": self.comparisons,
            "historical_test_independent": False,
            "run_id": str(self.FRESH_RF_RUN_ID),
            "source_code": str(self.APPROVED_CODE_SHA),
            "validation_start": str(self._sa_val_start),
            "validation_end": str(_sa_val_end),
            "qa_passed": _sa_qa_ok,
            "frozen_training_qa_passed": _sa_frozen_qa_ok,
            "qa_mismatches": self.v592_qa.get("mismatches"),
            "regression_policy_version": self.REGRESSION_RELEASE_POLICY_VERSION,
            "persistence_superiority_required": self.RELEASE_REQUIRE_PERSISTENCE_SUPERIORITY,
            "standard_skill": self.REGRESSION_STANDARD_SKILL,
            "conditional_skill_floor": self.REGRESSION_RELEASE_CONDITIONAL_FLOOR,
            "nonlocal_regression_gate_failures": _sa_nonlocal,
            "activate_candidates": self._sa_n_activate,
            "hold_previous": _sa_n_hold,
            "fallback": _sa_n_fallback,
            "classification_activation": _sa_n_rf_activate,
            "classifier_model_name": self._u_name(self._sa_ids[0], "classification")
            if not self.U_CUSTOM
            else None,
            "classification_horizons": list(self.U_HORIZONS),
            "classification_horizon_checks": self._U_CLS_TASK.parameters[
                "horizon_checks"
            ],
            "classifier_release_eligible": bool(self._U_CLS_TASK.global_eligible),
            "classifier_release_blockers": self._U_CLS_TASK.global_reasons,
            "release_mode": self.SELECTIVE_RELEASE_MODE,
            "plan": self._sa_activities,
            "per_province": self._sa_rows,
            "selection_sha256": self._U_SESSION["selection"],
            "plan_sha256": self._u_plan_digest,
            "unified_winners": self.U_READINESS["slots"],
            "deployed_runtime": self.U_DEPLOYED,
            "report_sha256": self._U_SESSION["zip_sha"],
            "custom_preview_only": self.U_CUSTOM,
            "release_blockers": {
                "custom_preview_only": self.U_CUSTOM,
                "write_locked": not self.SELECTIVE_PROMOTION_WRITE_UNLOCK,
                "approved_run_id_missing_or_different": self.SELECTIVE_PROMOTION_APPROVED_RUN_ID
                != self.FRESH_RF_RUN_ID,
                "runtime_e2e_not_verified": not self.SELECTIVE_PROMOTION_RUNTIME_E2E_VERIFIED,
                "rollback_staging_not_verified": not self.SELECTIVE_PROMOTION_ROLLBACK_STAGING_VERIFIED,
                "canonical_data_qa_failed": not _sa_qa_ok,
                "resumed_input_fingerprint_mismatch": not _sa_canonical_fingerprint_matches,
                "global_regression_failures": _sa_nonlocal,
                "no_eligible_candidate": self._sa_n_activate == 0,
            },
            "production_mutated": False,
        }
        self._sa_output = (
            Path(self.FRESH_RF_OUTPUT) / "existing_pipeline_selective_release"
        )
        self._sa_output.mkdir(parents=True, exist_ok=True)
        _sa_path = self._sa_output / (
            "selective_release_" + self.WORKFLOW_MODE.lower() + ".json"
        )
        if self.WORKFLOW_MODE == "PREVIEW":
            pd.DataFrame(self._sa_rows).to_csv(
                self._sa_output / "gate_decisions.csv", index=False
            )
        _sa_path.write_text(
            json.dumps(_sa_preview, indent=2, default=str), encoding="utf-8"
        )
        print("โหมด", self.WORKFLOW_MODE, "| Run ID", self.FRESH_RF_RUN_ID)
        print("แผนรายจังหวัดก่อนดำเนินการ · activate_candidate ยังต้องผ่านขั้นตอนอนุมัติ")
        self.display(
            pd.DataFrame(self._sa_activities)
            .groupby(["task_type", "action"])
            .size()
            .rename("provinces")
            .reset_index()
        )
        self.display(
            pd.DataFrame(self._sa_rows).sort_values("province_id")[
                [
                    "province_id",
                    "winner",
                    "action",
                    "winner_runtime_gate",
                    "classification_winner",
                    "classification_action",
                    "classification_runtime_gate",
                ]
            ]
        )
        print(
            {
                "run": self.FRESH_RF_RUN_ID,
                "activate_candidate": self._sa_n_activate,
                "hold_previous": _sa_n_hold,
                "fallback": _sa_n_fallback,
                "qa_ok": _sa_qa_ok,
                "production_mutated": False,
                "preview_path": str(_sa_path),
            }
        )
        _sa_base_ready = bool(
            self.SELECTIVE_PROMOTION_REQUEST
            and self.SELECTIVE_PROMOTION_WRITE_UNLOCK
            and (self.SELECTIVE_PROMOTION_APPROVED_RUN_ID == self.FRESH_RF_RUN_ID)
            and _sa_qa_ok
            and (self._sa_n_activate > 0)
        )
        _sa_readiness = {
            "release_mode": self.SELECTIVE_RELEASE_MODE,
            "write_unlocked": bool(self.SELECTIVE_PROMOTION_WRITE_UNLOCK),
            "run_id_approved": self.SELECTIVE_PROMOTION_APPROVED_RUN_ID
            == self.FRESH_RF_RUN_ID,
            "canonical_data_qa_pass": _sa_qa_ok,
            "global_regression_gate_pass": not _sa_nonlocal,
            "selected_candidates": self._sa_n_activate,
            "runtime_e2e_approved": bool(self.SELECTIVE_PROMOTION_RUNTIME_E2E_VERIFIED),
            "rollback_staging_approved": bool(
                self.SELECTIVE_PROMOTION_ROLLBACK_STAGING_VERIFIED
            ),
            "production_mutated": False,
        }
        (
            self._sa_output
            / ("release_readiness_" + self.WORKFLOW_MODE.lower() + ".json")
        ).write_text(json.dumps(_sa_readiness, indent=2, default=str), encoding="utf-8")
        print({"manual_release_readiness": _sa_readiness})
        if self.SELECTIVE_RELEASE_MODE == "PREVIEW":
            self.U_PLAN_ZIP = self.U_ROOT / (
                "Esanairligence_Preview_" + self.FRESH_RF_RUN_ID + ".zip"
            )
            with zipfile.ZipFile(
                self.U_PLAN_ZIP, "w", compression=zipfile.ZIP_DEFLATED
            ) as _zp:
                for _item in [
                    "selective_release_preview.json",
                    "release_readiness_preview.json",
                    "gate_decisions.csv",
                ]:
                    _zp.write(self._sa_output / _item, _item)
                _zp.write(
                    self.U_ROOT / "unified_readiness.json", "unified_readiness.json"
                )
            print("ไฟล์แผน PREVIEW และเหตุผลรายจังหวัด", self.U_PLAN_ZIP)
            print(
                {
                    "release_status": "PREVIEW_ONLY",
                    "production_mutated": False,
                    "blockers": _sa_preview["release_blockers"],
                }
            )
        elif not _sa_base_ready:
            print(
                {
                    "release_status": "BLOCKED_NO_PRODUCTION_WRITE",
                    "blockers": _sa_preview["release_blockers"],
                }
            )
        elif self.SELECTIVE_RELEASE_MODE == "REGISTER":
            self.receipt = self._sa_inactive_register()
            self._U_SESSION["registered"] = self._u_plan_digest
            print(self.receipt)
        elif self.SELECTIVE_RELEASE_MODE == "ACTIVATE":
            if not (
                self.SELECTIVE_PROMOTION_RUNTIME_E2E_VERIFIED
                and self.SELECTIVE_PROMOTION_ROLLBACK_STAGING_VERIFIED
            ):
                raise PermissionError(
                    "Runtime E2E and staging rollback evidence required before ACTIVATE"
                )
            self._sa_check_active_unchanged()
            self._sa_verified_registry_for_activation()
            _sa_preflight_result = _sa_preflight(
                self.sb,
                run_id=self.FRESH_RF_RUN_ID,
                plan=self._sa_activities,
                required_provinces=20,
            )
            _sa_applied = None
            try:
                _sa_applied = _sa_apply(
                    self.sb,
                    run_id=self.FRESH_RF_RUN_ID,
                    plan=self._sa_activities,
                    required_provinces=20,
                )
                _sa_id = str(_sa_applied.get("activation_id") or "")
                if not _sa_id:
                    raise RuntimeError("Atomic activation receipt missing")
                after = (
                    self.sb.table("model_registry")
                    .select(
                        "id,province_id,task_type,run_id,is_active,model_name,runtime_artifact_sha256"
                    )
                    .eq("is_active", True)
                    .execute()
                    .data
                    or []
                )
                aftermap = {
                    (str(r["province_id"]), str(r["task_type"])): r for r in after
                }
                if len(aftermap) != len(after):
                    raise RuntimeError("Duplicate active slots after activation")
                for item in self._sa_activities:
                    key = (item["province_id"], item["task_type"])
                    actual = aftermap.get(key)
                    before = self._sa_active_map.get(key)
                    if item["action"] == "activate_candidate":
                        if (
                            actual is None
                            or str(actual["run_id"]) != self.FRESH_RF_RUN_ID
                            or actual.get("model_name") != item["model_name"]
                            or (
                                actual.get("runtime_artifact_sha256")
                                != self._u_identity(*key)
                            )
                        ):
                            raise RuntimeError(f"Activation readback mismatch: {key}")
                    elif item["action"] == "hold_previous":
                        if (
                            actual is None
                            and before is not None
                            or (
                                actual is not None
                                and (
                                    before is None
                                    or str(actual["id"]) != str(before["id"])
                                )
                            )
                        ):
                            raise RuntimeError(f"Champion changed unexpectedly: {key}")
                    elif actual is not None:
                        raise RuntimeError(
                            f"Unexpected active model for fallback: {key}"
                        )
                self.receipt = {
                    "status": "ACTIVATED_AND_VERIFIED",
                    "activation_id": _sa_id,
                    "run_id": self.FRESH_RF_RUN_ID,
                    "preflight": _sa_preflight_result,
                    "plan": self._sa_activities,
                    "readback": after,
                }
                (self._sa_output / "activation_receipt.json").write_text(
                    json.dumps(self.receipt, indent=2, default=str),
                    encoding="utf-8",
                )
                print(
                    {
                        "release_status": self.receipt["status"],
                        "activation_id": _sa_id,
                        "activated_count": self._sa_n_activate,
                    }
                )
            except Exception:
                if _sa_applied is not None and _sa_applied.get("activation_id"):
                    print({"rollback_attempt": str(_sa_applied["activation_id"])})
                    _sa_rollback(
                        self.sb, activation_id=str(_sa_applied["activation_id"])
                    )
                raise
        else:
            raise AssertionError("Unknown release mode; no Production write")
