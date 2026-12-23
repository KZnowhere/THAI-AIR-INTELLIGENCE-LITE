"""Cross-check the monthly dry-run evidence offline. No registration or credentials."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

from training.dual_model_config import POOLED_PROVINCE_IDS
from training.unified_source import source_digest
from training.unified_verify import verify_unified_zip
from training.v5_7_5_activation_contract import validate_activation_plan


def require(ok, label):
    if not ok:
        raise ValueError("Inconsistent preview evidence: " + label)


def check_plan(summary, preview, readiness):
    """Check the three independent descriptions of a dry-run plan."""
    require(summary["dry_run"] is True and summary["promoted"] is False
            and summary["activation_id"] is None, "dry run")
    require(preview["run_id"] == summary["run_id"], "run ID")
    require(preview["release_mode"] == readiness["release_mode"] == "PREVIEW"
            and preview["production_mutated"] is False
            and readiness["production_mutated"] is False
            and readiness["write_unlocked"] is False, "write controls")
    for field in ("plan_sha256", "report_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", summary[field])
                and summary[field] == preview[field], field)
    plan = preview["plan"]
    require(plan == summary["plan"], "action list")
    validate_activation_plan(plan, expected_provinces=POOLED_PROVINCE_IDS)
    activate = [x for x in plan if x["action"] == "activate_candidate"]
    cls = sum(x["task_type"] == "classification" for x in activate)
    holds = sum(x["action"] == "hold_previous" for x in plan)
    require(len(activate) == summary["selected"] == preview["activate_candidates"]
            == readiness["selected_candidates"], "selection count")
    require(cls in (0, len(POOLED_PROVINCE_IDS)) and cls == preview["classification_activation"]
            and (not cls or preview["classifier_release_eligible"] is True), "classifier coverage")
    require(holds == preview["hold_previous"] and
            preview["fallback"] == len(plan) - holds - len(activate), "retained slots")
    require(summary["activation_status"] == ("PREVIEW_ONLY" if activate else "HOLD"), "decision")
    require(summary["comparisons"] == preview["matched_evidence"], "paired results")
    checks = summary["comparisons"]
    require(set(checks["regression"]) == set(POOLED_PROVINCE_IDS), "comparison coverage")
    for slot in activate:
        comparison = checks["classification"] if slot["task_type"] == "classification" else (
            checks["regression"][slot["province_id"]]
        )
        require(comparison["passed"] is True, "selected without winning comparison")
        if comparison["reason"] != "no_active_model":
            require(comparison["origins"] >= 30 and
                    sorted(row["horizon"] for row in comparison["by_horizon"]) == list(range(1, 8)),
                    "paired origins")
    return dict(selected=len(activate), classifier=cls, held=holds, fallback=preview["fallback"])


def verify(folder):
    summary = json.loads((folder / "monthly_promotion.json").read_text())
    uid = str(UUID(summary["run_id"]))
    report = folder / f"Esanairligence_Unified_{uid}.zip"
    preview_file = folder / f"Esanairligence_Preview_{uid}.zip"
    require(hashlib.sha256(report.read_bytes()).hexdigest() == summary["report_sha256"], "report")
    # Use the exact same ZIP validation as Cell 22, with its per-UUID directory layout.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / uid
        out.mkdir()
        shutil.copyfile(report, out / report.name)
        verify_unified_zip(tmp, uid)
    with ZipFile(report) as z:
        config = json.loads(z.read("configuration.json"))
        selection = hashlib.sha256(z.read("selection_manifest.json")).hexdigest()
    with ZipFile(preview_file) as z:
        require(len(z.namelist()) == 4 and set(z.namelist()) == {
            "selective_release_preview.json", "release_readiness_preview.json",
            "unified_readiness.json", "gate_decisions.csv",
        } and z.testzip() is None, "preview ZIP")
        preview = json.loads(z.read("selective_release_preview.json"))
        readiness = json.loads(z.read("release_readiness_preview.json"))
    require(preview["selection_sha256"] == selection, "validation selection")
    require(summary["source_sha256"] == config["source_archive"] == source_digest(), "source")
    for name in ("config_sha256", "split_sha256", "data_fingerprint"):
        require(summary[name] == config[name], name)
    require(summary["revision"] == preview["source_code"] == config["reviewed_module_commit"], "revision")
    require(preview["deployed_runtime"]["runtime_sha256"] == config["unified_runtime_sha256"], "runtime")
    require(preview["qa_passed"] == readiness["canonical_data_qa_pass"], "QA")
    counts = check_plan(summary, preview, readiness)
    # These describe observed evidence only. They never create an approval.
    return dict(run_id=uid, status=summary["activation_status"], **counts,
                qa=preview["qa_passed"], runtime_verified=preview["deployed_runtime"]["verified"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), sort_keys=True))
