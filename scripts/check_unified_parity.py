"""Offline, opt-in parity check. Run from the repository root with
python -m scripts.check_unified_parity. Only generated notebook cells are run.
The two workers use identical synthetic partitions, real estimators with a
small tree budget, and a read-only empty registry. No cloud account is used.
"""

import sys, json, os, tempfile, subprocess
from pathlib import Path

if len(sys.argv) == 1:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as output:
        folder = Path(output)
        env = {
            **os.environ,
            "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        workers = [
            subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).resolve()), worker],
                cwd=folder,
                env=env,
            )
            for worker in ("cli", "colab")
        ]
        statuses = [worker.wait() for worker in workers]
        if any(statuses):
            raise RuntimeError("Parity worker failed")
        if (folder / "cli.json").read_bytes() != (folder / "colab.json").read_bytes():
            raise RuntimeError(
                "Different source, split, configuration, predictions, metrics, winners or release actions"
            )
    print("PASS: Colab and monthly results agree")
    raise SystemExit(0)
if len(sys.argv) != 2 or sys.argv[1] not in ("cli", "colab"):
    raise SystemExit("Run this check without arguments")
if sys.argv[1] == "colab":
    # Build from the checked-out template, in a separate interpreter to avoid
    # preloading training modules in the notebook process.
    book = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; from training.build_unified_notebook import build; print(json.dumps(build()))",
            ],
            cwd=Path(__file__).resolve().parents[1],
        )
    )

    def cell(n):
        exec(
            compile("".join(book["cells"][n - 1]["source"]), f"cell{n}", "exec"),
            globals(),
        )

    for i in [3, 4, 5, 6]:
        cell(i)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.unified_pipeline import UnifiedPipeline
from training.unified_source import source_digest
import lightgbm as lgb, numpy as np, pandas as pd
from types import SimpleNamespace as NS
from training.pm25_classes import classes_for_pm25
from training.dual_model_config import POOLED_FEATURE_COLUMNS, POOLED_PROVINCE_IDS
from unittest.mock import patch

rng = np.random.default_rng(8)
selected_provinces = tuple(POOLED_PROVINCE_IDS)


def dataset(start, days):
    dates = pd.date_range(start, periods=days)
    f = pd.MultiIndex.from_product(
        [dates, selected_provinces, range(1, 8)],
        names=["date", "province_id", "forecast_horizon_days"],
    ).to_frame(index=False)
    f["target_date"] = f.date + pd.to_timedelta(f.forecast_horizon_days, unit="D")
    for col in POOLED_FEATURE_COLUMNS:
        if col not in f:
            f[col] = (
                rng.normal(size=len(f))
                if not col.startswith("province_TH")
                else (
                    f.province_id == col.removeprefix("province_").replace("_", "-")
                ).astype(float)
            )
    f.pm25_mean = rng.uniform(6, 70, len(f))
    a = (
        f[
            [
                "temp_mean",
                "humidity_mean",
                "regional_pm25_avg",
                "pm25_lag_1d",
                "precip_total",
            ]
        ]
        .to_numpy()
        .argmax(axis=1)
    )
    f["target_pm25"] = np.array([9.0, 19.0, 32.0, 51.0, 95.0])[a]
    f["target_air_quality_class"] = classes_for_pm25(f.target_pm25)
    return f


split = NS(
    train=dataset("2021-01-01", 740),
    validation=dataset("2023-03-01", 365),
    test=dataset("2024-04-01", 365),
)


class Registry:
    def table(self, name):
        if name != "model_registry":
            raise AssertionError(name)
        return self

    def select(self, cols):
        return self

    def eq(self, k, v):
        return NS(execute=lambda: NS(data=[]))


sb = Registry()
# Speed limits apply only to this offline test; use real model objects.
original = lgb.LGBMRegressor.fit


def capped_fit(self, *a, **k):
    self.n_estimators = min(self.n_estimators, 6)
    return original(self, *a, **k)


lgb.LGBMRegressor.fit = capped_fit
split.dropped_embargo_dates = []
u = UnifiedPipeline(sb, tempfile.mkdtemp(dir=Path.cwd()))
u.v592_qa = {"passed": True, "production_source_parity_verified": True}
u.canonical_reconciliation_summary = dict(
    training_ready=True, semantic_dataset_fingerprint="fake"
)
u.split = split
u.training_split_fingerprint = u._split_fingerprint(split)
u.RF_B_FROZEN_GRID_PARAMS["n_estimators"] = 6
u._u_runtime_status = lambda: dict(
    verified=True, build="a" * 40, runtime_sha256=u._U_RUNTIME_SHA
)
settings = dict(
    UNIFIED_N_JOBS=1,
    CLASSIFICATION_RF_SEARCH="PROFILE_ONLY",
    LOGREG_TUNING="FIXED",
    XGB_TUNING="FIXED",
    UNIFIED_MAKE_GRAPHS=False,
    UNIFIED_PROVINCIAL_HEATMAPS=False,
    UNIFIED_AUTO_DOWNLOAD=False,
    XGB_REG_TREES=50,
)
if sys.argv[1] == "colab":
    pipeline = u
    import ast

    script = "".join(book["cells"][11]["source"])
    e = ast.parse(script)
    for i in e.body:
        if isinstance(i, ast.Assign) and i.targets[0].id in settings:
            i.value = ast.Constant(settings[i.targets[0].id])
    exec(compile(ast.fix_missing_locations(e), "form", "exec"), globals())
    for i in (13, 14, 15, 16, 17, 19, 20, 21, 23, 24):
        print("Cell", i)
        display = lambda x: None
        cell(i)
    from training.unified_verify import verify_unified_zip

    verify_unified_zip(u.root, u.FRESH_RF_RUN_ID)
else:
    from training.unified_monthly import monthly

    with patch.object(u, "load_data"), patch.object(u, "prepare_split"):
        out = monthly(u, Path(u.root) / "evidence", settings=settings)
    from scripts.verify_monthly_preview import verify

    verify(Path(u.root) / "evidence")
    assert out["activation_status"] in ("PREVIEW_ONLY", "HOLD") and not out["promoted"]
if (
    len(u.U_METRICS),
    len(u.U_INVENTORY),
    len(u.U_SELECTION["decisions"]),
    len(u._sa_activities),
) != (1764, 42, 21, 40):
    raise RuntimeError("Incomplete evaluation")

import hashlib


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


test = dict(
    predictions=[
        digest(f[p][k])
        for f in (u.U_CLS_PROB, u.U_CLS_PRED, u.U_REG_PRED)
        for p in sorted(f)
        for k in sorted(f[p])
    ],
    metrics=u._u_sha(u.U_METRICS.drop(columns=["run_id"]).to_csv(index=False).encode()),
    decisions=u.U_SELECTION["decisions"],
    plan=u._sa_activities,
    split=u.training_split_fingerprint,
    config=u.U_CONFIG_SHA,
    source=source_digest(),
)
with Path(sys.argv[1] + ".json").open("x", encoding="utf-8") as f:
    f.write(u._u_json(test))
print(
    "PARITY",
    len(u.U_METRICS),
    len(u.U_INVENTORY),
    len(u.U_SELECTION["decisions"]),
    len(u._sa_activities),
)
