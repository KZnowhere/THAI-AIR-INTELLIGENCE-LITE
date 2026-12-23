"""Verify the report, key coverage, and per-file digests before release."""

import hashlib
import json
import uuid
import zipfile
from pathlib import Path


def verify_unified_zip(folder, run_id):
    uid = str(uuid.UUID(str(run_id)))
    f = Path(folder) / uid / ("Esanairligence_Unified_" + uid + ".zip")
    with zipfile.ZipFile(f) as z:
        meta = json.loads(z.read("manifest.json"))
        expected = meta["sha256"]
        if meta.get("schema") in (
            "unified-evaluation-v2",
            "unified-evaluation-v3",
        ) and not {
            "SUMMARY_TH.html",
            "evidence/decision_trace.csv",
            "evidence/production_review.json",
            "evidence/equal_horizon_summary.csv",
            "evidence/runtime_parity.csv",
            "evidence/confusion_counts.csv",
            "evidence/seasonal_cv.csv",
            "evidence/per_class.csv",
        }.issubset(expected):
            raise RuntimeError("Missing core evaluation evidence")
        if meta.get("schema") == "unified-evaluation-v3":
            import csv
            import io

            if not {
                "evidence/classification_gates.csv",
                "evidence/classification_equal_horizon.csv",
                "evidence/classification_walk_forward.csv",
                "evidence/classification_support.csv",
                "evidence/pooled_classification.csv",
            }.issubset(expected):
                raise RuntimeError("Incomplete evidence for D+1–7")

            def read_csv(name):
                return list(
                    csv.DictReader(
                        io.StringIO(
                            z.read("evidence/" + name + ".csv").decode("utf-8-sig")
                        )
                    )
                )

            horizons = list(range(1, 8))
            gates = read_csv("classification_gates")
            scores = read_csv("pooled_classification")
            models = {a["model"] for a in gates}
            if (
                json.loads(z.read("configuration.json")).get("classification_horizons")
                != horizons
                or len(models) != 2
                or len(gates) != 14
                or len(scores) != 56
                or {(r["model"], int(r["horizon"])) for r in gates}
                != {(m, h) for m in models for h in horizons}
                or {(r["partition"], r["model"], int(r["horizon"])) for r in scores}
                != {
                    (p, m, h)
                    for p in ("validation", "historical_test")
                    for m in models | {"Persistence", "Regression threshold"}
                    for h in horizons
                }
            ):
                raise RuntimeError("Missing or duplicated D+1–7 evidence")
        if (
            meta["run_id"] != uid
            or z.testzip()
            or len(z.namelist()) != len(expected) + 1
            or set(z.namelist()) != set(expected) | {"manifest.json"}
            or json.loads(z.read("selection_manifest.json"))["run_id"] != uid
            or json.loads(z.read("configuration.json"))["run_id"] != uid
            or sum(n.endswith(".png") for n in expected) != meta["charts"]
            or any(
                hashlib.sha256(z.read(n)).hexdigest() != v for n, v in expected.items()
            )
        ):
            raise RuntimeError("ZIP verification or Run ID mismatch")
    return f
