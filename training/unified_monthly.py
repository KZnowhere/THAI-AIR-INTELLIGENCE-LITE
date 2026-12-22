"""Monthly training. The scheduler can preview only. Reviewed releases opt in."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from training.train_pooled_models import _is_storage_not_found, get_client
from training.unified_pipeline import UnifiedPipeline


def read_approval(run, mode, timeout):
    """A reviewer writes a small receipt to a restricted, operator-only path.
    The runner never creates or infers an approval from its own training output.
    """
    key = f"approvals/{run.FRESH_RF_RUN_ID}/{mode.lower()}.json"
    deadline = time.monotonic() + timeout
    print("Waiting for", key, "plan_sha256", run._u_plan_digest, flush=True)
    while True:
        try:
            raw = run.sb.storage.from_("model-artifacts").download(key)
        except Exception as exc:
            if not _is_storage_not_found(exc):
                raise
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(20, max(0, deadline - time.monotonic())))
            continue
        if len(raw) > 8192:
            raise ValueError("Invalid release receipt size")
        receipt = json.loads(raw)
        if (
            not isinstance(receipt, dict)
            or receipt.get("mode") != mode
            or receipt.get("approval") != "APPROVED"
            or receipt.get("run_id") != run.FRESH_RF_RUN_ID
            or receipt.get("plan_sha256") != run._u_plan_digest
            or not isinstance(receipt.get("reviewer"), str)
            or not receipt["reviewer"].strip()
        ):
            raise PermissionError(
                "Receipt does not authorize the reviewed run and plan"
            )
        if mode == "ACTIVATE":
            for item in ("runtime_e2e", "staging_rollback"):
                check = receipt.get(item)
                if (
                    not isinstance(check, dict)
                    or check.get("status") != "VERIFIED"
                    or not isinstance(check.get("evidence"), str)
                    or not check["evidence"].strip()
                ):
                    raise PermissionError(f"Missing operator evidence for {item}")
        return receipt


def publish_summary(run, destination, status, *, dry_run):
    previous = sorted({str(row["run_id"]) for row in run._sa_active})
    verified = (
        status == "ACTIVATED_AND_VERIFIED"
        and not dry_run
        and getattr(run, "receipt", {}).get("status") == status
        and run.receipt.get("run_id") == run.FRESH_RF_RUN_ID
        and bool(run.receipt.get("activation_id"))
    )
    result = {
        "run_id": run.FRESH_RF_RUN_ID,
        "dry_run": dry_run,
        "activation_status": status,
        "promoted": verified,
        "champion_run_ids": previous,
        "champion_run_id": previous[0] if len(previous) == 1 else None,
        "source_sha256": run._REVIEWED_SOURCE_ARCHIVE_SHA256,
        "revision": run.APPROVED_CODE_SHA,
        "config_sha256": run.U_CONFIG_SHA,
        "split_sha256": run.training_split_fingerprint,
        "data_fingerprint": run.U_SPEC["data_fingerprint"],
        "plan_sha256": run._u_plan_digest,
        "report_sha256": run._U_SESSION["zip_sha"],
        "selected": run._sa_n_activate,
        "plan": run._sa_activities,
        "comparisons": run.comparisons,
        "activation_id": run.receipt.get("activation_id") if verified else None,
    }
    run._u_write(destination / "monthly_promotion.json", result)
    print(
        "Monthly decision", status, run.FRESH_RF_RUN_ID, run._u_plan_digest, flush=True
    )
    return result


def monthly(run, destination, *, settings=None, wait_seconds=0):
    destination = Path(destination)
    destination.mkdir(exist_ok=True, parents=True)
    if any(destination.iterdir()):
        raise FileExistsError("Use an empty evidence directory")
    run.run(settings)
    # Only the two verified evidence archives and a redacted decision leave the runner.
    for path in (run.U_ZIP, run.U_PLAN_ZIP):
        shutil.copyfile(path, destination / path.name)
    dry = not wait_seconds

    def summary(status):
        return publish_summary(run, destination, status, dry_run=dry)

    result = summary("PREVIEW_ONLY" if run._sa_n_activate else "HOLD")
    if dry or not run._sa_n_activate or run.U_CUSTOM:
        return result
    if not run.U_DEPLOYED.get("verified"):
        return summary("HOLD_RUNTIME_UNVERIFIED")
    print("Review the plan before approving", run._u_json(result), flush=True)
    for mode in ("REGISTER", "ACTIVATE"):
        receipt = read_approval(run, mode, wait_seconds)
        if not receipt:
            return summary(
                "REVIEW_EXPIRED" if mode == "REGISTER" else "REGISTERED_INACTIVE"
            )
        run.controls(
            mode,
            receipt["run_id"],
            receipt["approval"],
            receipt.get("runtime_e2e", {}).get("status", "PENDING"),
            receipt.get("staging_rollback", {}).get("status", "PENDING"),
        )
        run.release()
        if mode == "REGISTER":
            summary("REGISTERED_INACTIVE")
    result = summary(run.receipt["status"])
    if not result["promoted"]:
        raise RuntimeError("Missing activation readback")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=Path("training/artifacts"))
    parser.add_argument("--settings", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    mode.add_argument(
        "--await-approval",
        action="store_true",
        help="Manual workflow only. Await two reviewed receipts.",
    )
    args = parser.parse_args(argv)
    if args.await_approval and (
        os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.getenv("GITHUB_REF") != "refs/heads/main"
        or os.getenv("PM25_REVIEW_ENABLED") != "true"
    ):
        parser.error("Only an explicitly enabled manual main run can await review")
    settings = (
        json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    )
    if not isinstance(settings, dict):
        parser.error("Settings must be a JSON object")
    run = UnifiedPipeline(
        get_client(), args.artifact_dir / "private", revision=os.getenv("GITHUB_SHA")
    )
    monthly(
        run,
        args.artifact_dir / "evidence",
        settings=settings,
        wait_seconds=1800 if args.await_approval else 0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
