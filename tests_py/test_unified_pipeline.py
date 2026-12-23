"""Offline regression tests for the shared stages and release boundary."""

import base64
import json
from io import BytesIO
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from training.build_unified_notebook import build, source_bundle
from training.dual_model_config import POOLED_PROVINCE_IDS
from training.unified_config import DEFAULT_SETTINGS
from training.unified_monthly import main, monthly, read_approval
from training.unified_pipeline import UnifiedPipeline
from training.unified_promotion import (
    Comparison,
    H,
    compare_scores,
    fit_end,
    paired_origins,
)
from training.unified_source import FILES, ROOT, source_digest


def observed_fixture(run):
    ids = POOLED_PROVINCE_IDS
    meta = pd.DataFrame(
        dict(
            province_id=ids,
            lat=np.arange(20) * 0.25 + 14,
            lon=np.arange(20) * 0.18 + 100,
        )
    )
    dates = pd.date_range("2022-08-01", "2025-08-30")
    rows = pd.MultiIndex.from_product(
        [dates, ids], names=["date", "province_id"]
    ).to_frame(index=False)
    rows["trusted_sources"] = [["open-meteo"]] * len(rows)
    rows = rows.assign(
        trusted_hours=24,
        lineage_version="test",
        air_request_id="fixture",
        weather_request_id="fixture",
        fetched_at="2025-08-31",
        pm25_mean=np.arange(len(rows)) % 87 + 1.0,
        temp_mean=26.0,
        humidity_mean=86.0,
        wind_speed_mean=4.0,
        precip_total=1.0,
        data_origin=np.where(
            rows.date > "2025-07-18",
            "supabase-trusted-hourly-v2",
            "supabase-open-meteo-cams-historical-weather-archive",
        ),
    )
    daily = rows.loc[
        rows.date > "2025-07-18", ["date", "province_id", "pm25_mean"]
    ].assign(hours_available=24, updated_at="2025-08-31")
    hourly = daily.loc[daily.index.repeat(24)].reset_index(drop=True)
    hourly["observed_at"] = hourly.date.dt.tz_localize(
        "Asia/Bangkok"
    ) + pd.to_timedelta(hourly.index % 24, unit="h")
    hourly = hourly.assign(
        source="open-meteo", pm25=hourly.pm25_mean, created_at=hourly.observed_at
    )
    with (
        patch("training.unified_data.fetch_province_metadata", return_value=meta),
        patch.object(run, "_fetch_observed_rows_bounded", return_value=rows),
        patch.object(run, "_cr_read_hourly", return_value=hourly),
        patch.object(run, "_cr_read_daily_summary", return_value=daily),
    ):
        run.load_data()
    run.prepare_split()


def test_canonical_verified_daily_and_purged_split(tmp_path):
    run = UnifiedPipeline(None, tmp_path, as_of="2025-09-01")
    observed_fixture(run)
    assert run.OBSERVED_VIEW == "training_daily_summary_v3"
    assert run.v592_qa["passed"] and run.v592_qa["province_days"] == 80
    assert run.observed.date.max() == pd.Timestamp("2025-08-30")
    assert len(run.split.dropped_embargo_dates) == 14
    assert run.split.train.target_date.max() < run.split.validation.date.min()
    assert run.split.validation.target_date.max() < run.split.test.date.min()
    assert run.split.validation.date.nunique() == run.split.test.date.nunique() == 365
    run.configure()
    assert run.U_CONFIG["rf"] == dict(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=5,
        min_samples_split=5,
        max_features="sqrt",
    )
    assert run.U_HORIZONS == tuple(range(1, 8))
    assert set(run.FROZEN_REGRESSION_CHAMPIONS) == {"TH-32", "TH-41"}
    assert tuple(run.TARGETED_REGRESSION_PROVINCES) == ("TH-34",)
    run.split.test.iloc[0, run.split.test.columns.get_loc("temp_mean")] += 1
    with pytest.raises(RuntimeError, match="split changed"):
        run.configure()


def test_colab_bundle_reproduces_runner(tmp_path):
    book = build()
    assert len(book["cells"]) == 24
    code = lambda i: "".join(book["cells"][i - 1]["source"])
    env = {"pipeline": Mock(), "display": lambda x: None}
    for i in (3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 23):
        exec(code(i), env)
    env["pipeline"].WORKFLOW_MODE = "PREVIEW"
    exec(code(24), env)
    assert env["_training_options"] == DEFAULT_SETTINGS
    assert env["_SOURCE_SHA"] == source_digest()
    assert base64.b64decode(env["_BUNDLE"]) == source_bundle()
    with ZipFile(BytesIO(source_bundle())) as bundle:
        assert not bundle.testzip()
        assert all(bundle.read(name) == (ROOT / name).read_bytes() for name in FILES)
        assert not any(
            f.endswith((".joblib", ".env", ".pkl")) for f in bundle.namelist()
        )
    runner = Mock()
    with patch("training.unified_pipeline.verify_unified_zip") as verify:
        UnifiedPipeline.run(runner, DEFAULT_SETTINGS)
    verify.assert_called_once()
    steps = lambda p: [
        m[0] for m in p.method_calls if m[0] not in ("controls", "historical_charts")
    ]
    assert steps(env["pipeline"]) == steps(runner)
    assert (
        runner.release.called
        and runner.select.called
        and runner.fit_classification.called
    )


def test_independent_sessions_and_config_bounds(tmp_path):
    a, b = [UnifiedPipeline(None, tmp_path) for _ in range(2)]
    a.RF_B_FROZEN_GRID_PARAMS["n_estimators"] = 1
    assert b.RF_B_FROZEN_GRID_PARAMS["n_estimators"] == 160
    with pytest.raises(ValueError):
        a.configure({"unknown": True})
    with pytest.raises(ValueError):
        a.configure({"UNIFIED_MAKE_GRAPHS": "false"})
    with pytest.raises(ValueError):
        a.controls("REGISTER", "not-a-uuid")
    with pytest.raises(ValueError):
        a.controls("PREVIEW", "", "APPROVED")
    with pytest.raises(RuntimeError):
        b.release()


def test_selection_uses_seven_validation_scores_only(tmp_path):
    run = UnifiedPipeline(None, tmp_path)
    run.U_PROVINCES = ("TH-30", "TH-31")
    run.U_LGB, run.U_XGB, run.U_BASE = "L", "X", "P"
    run.U_RF, run.U_LR = "R", "LR"
    run.U_REG = ("L", "X", "P")
    run.U_CLS = ("R", "LR", "P")
    run.U_NAMES = {k: k for k in run.U_REG + run.U_CLS}
    run.U_HORIZONS = tuple(range(1, 8))
    run.U_DEPLOYED = {"verified": True}
    run.U_CUSTOM = False
    records = []
    for part in ("validation", "historical_test"):
        for h in run.U_HORIZONS:
            for p in run.U_PROVINCES:
                for m in run.U_REG:
                    score = 1 if m != "X" or p == "TH-31" else (2 if h == 1 else 0.5)
                    records.append(
                        dict(
                            task="regression",
                            partition=part,
                            model=m,
                            horizon=h,
                            province_id=p,
                            mae=score if part == "validation" else 99 - score,
                        )
                    )
            for m in run.U_CLS:
                score = 0.5 if m != "LR" else (0 if h == 1 else 0.7)
                records.append(
                    dict(
                        task="classification",
                        partition=part,
                        model=m,
                        horizon=h,
                        province_id="ALL",
                        macro_f1=score if part == "validation" else 1 - score,
                    )
                )
    table = pd.DataFrame(records)
    assert [x["winner"] for x in run._u_select(table)] == ["X", "L", "LR"]
    for bad in [
        table.iloc[1:],
        pd.concat([table, table.iloc[:1]]),
        pd.concat([table, table.iloc[[6]]]),
    ]:
        with pytest.raises(ValueError):
            run._u_select(bad)


def test_paired_guard_uses_target_cutoffs_and_complete_origins():
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-01", periods=38), ["TH-30", "TH-31"], range(1, 8)],
        names=["date", "province_id", H],
    )
    f = idx.to_frame(index=False)
    f["target_date"] = f.date + pd.to_timedelta(f[H], unit="D")
    cutoff = fit_end(
        dict(
            train_end="2024-01-01",
            validation_end="2025-01-03",
            model_params={"fit_through": "2025-01-07"},
        )
    )
    assert cutoff == pd.Timestamp("2025-01-07")
    paired = paired_origins(f.iloc[:-1], ["TH-30", "TH-31"], cutoff)
    assert len(paired) == 30 * 14 and paired.date.min() > cutoff
    with pytest.raises(ValueError):
        paired_origins(f.iloc[:-15], ["TH-30", "TH-31"], cutoff)
    with pytest.raises(ValueError):
        paired_origins(pd.concat([f, f.tail(1)]), ["TH-30", "TH-31"], cutoff)
    with pytest.raises(ValueError):
        fit_end({"train_end": "2025-01-12"})
    for task in ("regression", "classification"):
        scores = compare_scores(paired.assign(candidate=1, truth=1, incumbent=2), task)
        assert scores["passed"] and len(scores["by_horizon"]) == 7
        assert not compare_scores(
            paired.assign(candidate=1, truth=1, incumbent=1), task
        )["passed"]
    unresolved = Comparison(
        NS(_sa_active_map={("TH-30", "regression"): {}}, split=NS(validation=f))
    )
    assert not unresolved.guarded("TH-30")["passed"]


def test_scheduler_cannot_write(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("PM25_REVIEW_ENABLED", "true")
    with pytest.raises(SystemExit):
        main(["--await-approval"])
    run = Mock(_sa_n_activate=40)
    run.U_ZIP = tmp_path / "report.zip"
    run.U_PLAN_ZIP = tmp_path / "preview.zip"
    for file in (run.U_ZIP, run.U_PLAN_ZIP):
        file.write_bytes(b"preview")
    with patch("training.unified_monthly.publish_summary") as summary:
        monthly(run, tmp_path / "evidence")
    summary.assert_called_once_with(
        run, tmp_path / "evidence", "PREVIEW_ONLY", dry_run=True
    )
    run.release.assert_not_called()
    run.controls.assert_not_called()
    assert not run.sb.mock_calls


def test_activation_receipt_bound_to_exact_plan():
    run = Mock(FRESH_RF_RUN_ID="run", _u_plan_digest="digest")
    download = run.sb.storage.from_.return_value.download
    receipt = dict(
        run_id="run",
        reviewer="reviewer",
        mode="ACTIVATE",
        approval="APPROVED",
        plan_sha256="digest",
    )
    for field in ("runtime_e2e", "staging_rollback"):
        download.return_value = json.dumps(receipt).encode()
        with pytest.raises(PermissionError):
            read_approval(run, "ACTIVATE", 1)
        receipt[field] = dict(status="VERIFIED", evidence="staging/receipt")
    download.return_value = json.dumps(receipt).encode()
    assert read_approval(run, "ACTIVATE", 1) == receipt
    for key in ("run_id", "plan_sha256", "mode", "approval", "reviewer"):
        download.return_value = json.dumps({**receipt, key: ""}).encode()
        with pytest.raises(PermissionError):
            read_approval(run, "ACTIVATE", 1)


def test_workflow_never_promotes_on_schedule_and_excludes_models():
    workflow = (ROOT / ".github/workflows/pm25-monthly-auto-retrain.yml").read_text()
    assert 'cron: "30 20 1 * *"' in workflow
    assert (
        "github.event_name == 'workflow_dispatch' && inputs.dry_run == false"
        in workflow
    )
    assert "mode=--dry-run" in workflow
    assert 'python -u -m training.unified_monthly "$mode"' in workflow
    assert "train_models_pm25_v6" not in workflow
    assert "outputs.activation_status == 'ACTIVATED_AND_VERIFIED'" in workflow
    paths = [
        line.strip()
        for line in workflow.splitlines()
        if line.strip().startswith("training/artifacts/")
    ]
    assert paths == [
        "training/artifacts/evidence/Esanairligence_Unified_*.zip",
        "training/artifacts/evidence/Esanairligence_Preview_*.zip",
        "training/artifacts/evidence/monthly_promotion.json",
    ]


def test_legacy_d1_classifier_uses_active_regression_threshold_for_future_days():
    pid = "TH-30"
    data = pd.MultiIndex.from_product(
        [pd.date_range("2025-02-01", periods=30), [pid], range(1, 8)],
        names=["date", "province_id", H],
    ).to_frame(index=False)
    data["target_date"] = data.date + pd.to_timedelta(data[H], unit="D")
    data["target_air_quality_class"] = 1
    registry = dict(
        train_end="2024-01-01", validation_end="2025-01-01", model_params={}
    )
    run = NS(
        _sa_active_map={(pid, t): registry for t in ("regression", "classification")},
        split=NS(
            validation=pd.DataFrame({"target_date": [pd.Timestamp("2025-01-12")]})
        ),
        U_PROVINCES=[pid],
        _rfsg_parts={"historical_test": data},
        _u_winner=lambda *args: "RF",
        U_CLS_PRED={"historical_test": {"RF": np.ones(len(data))}},
        _u_X=lambda df: np.zeros((len(df), 1)),
    )
    comparator = Comparison(run)
    comparator.artifact = Mock(return_value={})
    comparator.regression = Mock(side_effect=lambda p, part: np.full(len(part), 50))
    with patch(
        "training.unified_promotion.evaluate_random_forest_classifier",
        return_value={str(i): float(i == 1) for i in range(1, 6)},
    ) as rf:
        result = comparator.compare()
    assert result["passed"] and rf.call_count == 30
    assert set(comparator.regression.call_args.args[1][H]) == set(range(2, 8))
    assert (
        result["by_horizon"][0]["incumbent"] == 0.2
        and result["by_horizon"][-1]["incumbent"] == 0
    )
    registry["validation_end"] = "2025-02-12"
    assert not comparator.guarded()["passed"]


def test_negligible_roundoff_cannot_displace_same_regressor():
    frame = pd.DataFrame(
        {
            H: list(range(1, 8)),
            "date": pd.Timestamp("2026-01-01"),
            "target_date": pd.date_range("2026-01-02", periods=7),
            "province_id": "TH-30",
            "candidate": 1.0,
            "truth": 0.0,
            "incumbent": 1.00000001,
        }
    )
    assert not compare_scores(frame, "regression")["passed"]
