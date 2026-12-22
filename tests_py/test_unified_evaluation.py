import gzip
import io
import json
import pandas as pd
import pytest

from training.unified_evaluation import build_evidence


def fixture():
    provinces = [f"TH-{i}" for i in range(30,50)]
    rows, choices = [], []
    for pid in provinces:
        choices.append(dict(task="regression",province_id=pid,original="LightGBM",original_score=0.,
                            challenger="XGBoost",challenger_score=0.,winner="LightGBM",persistence=5.,
                            beats_persistence=True,runtime_supported=True))
        for h in range(1,8):
            rows.append(dict(province_id=pid,date="2025-01-01",target_date=f"2025-01-0{h+1}",
                             forecast_horizon_days=h,target_pm25=40.,LightGBM=40.,XGBoost=40.,Persistence=35.))
    choices.append(dict(task="classification",province_id="ALL",original="RF-B",original_score=.2,
                        challenger="Logistic Regression",challenger_score=0.,winner="RF-B",persistence=0.,
                        beats_persistence=True,runtime_supported=True))
    config = dict(run_id="test",split_sha256="same")
    files = {"configuration.json":json.dumps(config).encode(), "selection_manifest.json":json.dumps(
        dict(**config,partition="validation",test_used_to_rank=False,decisions=choices)).encode()}
    for part in ("validation","historical_test"):
        r = pd.DataFrame(rows)
        c = r.loc[r.forecast_horizon_days==1,["province_id","date","target_date","forecast_horizon_days"]].copy()
        c["target_air_quality_class"], c["RF-B"], c["Logistic Regression"], c["Persistence"] = 4,4,5,3
        if part == "historical_test":
            r["LightGBM"] = 42.
            c["RF-B"], c["Logistic Regression"] = 5,4
            for f in (r,c):
                for col in ("date","target_date"):
                    f[col] = f[col].str.replace("2025","2026")
        for task,f in [("regression",r),("classification",c)]:
            files[f"{part}_{task}_pairs.csv.gz"] = gzip.compress(f.to_csv(index=False).encode())
    return files


def test_fixed_selection_despite_historical_rank_reversal():
    out = build_evidence(fixture(),graphs=False)
    def csv(key):
        return pd.read_csv(io.BytesIO(out[f"evidence/{key}.csv"]))
    assert csv("decision_trace").tied.sum() == 20
    scores = csv("equal_horizon_summary")
    assert scores[scores.model=="Validation selection"].mean_mae.tolist() == [0.,2.]
    cls = csv("pooled_classification")
    assert cls[cls.selected].macro_f1.tolist() == [.2,0.]
    assert csv("confusion_counts").predicted_4.sum() == 40
    assert "SUMMARY_TH.html" in out
    assert not any(n.endswith(".png") for n in out)


def test_rejects_tampered_selection():
    files=fixture()
    name="selection_manifest.json"
    doc=json.loads(files[name])
    doc["decisions"][0]["winner"]="XGBoost"
    files[name]=json.dumps(doc).encode()
    with pytest.raises(ValueError,match="Decision"):
        build_evidence(files,graphs=False)


def seven_day_fixture():
    files = fixture()
    config = json.loads(files["configuration.json"])
    config["classification_horizons"] = list(range(1,8))
    files["configuration.json"] = json.dumps(config).encode()
    for part in ("validation","historical_test"):
        r = pd.read_csv(io.BytesIO(gzip.decompress(files[f"{part}_regression_pairs.csv.gz"])))
        c = r[["province_id","date","target_date","forecast_horizon_days"]].copy()
        c["target_air_quality_class"], c["Persistence"] = 4,3
        good = c.forecast_horizon_days.gt(1) == (part == "validation")
        c["RF-B"], c["Logistic Regression"] = 5-good.astype(int),4+good.astype(int)
        files[f"{part}_classification_pairs.csv.gz"] = gzip.compress(c.to_csv(index=False).encode())
    meta = json.loads(files["selection_manifest.json"])
    meta["decisions"][-1].update(original_score=1.2/7,challenger_score=.2/7)
    files["selection_manifest.json"] = json.dumps(meta).encode()
    return files


def test_replays_all_horizons_when_d1_and_test_favor_challenger():
    out = build_evidence(seven_day_fixture(),graphs=False)
    scores = pd.read_csv(io.BytesIO(out["evidence/pooled_classification.csv"]))
    assert len(scores) == 2*7*4
    assert set(scores[scores.selected].model) == {"RF-B"}
    assert set(scores.horizon) == set(range(1,8))
    assert scores[scores.model=="Regression threshold"].accuracy.eq(1).all()
    assert len(pd.read_csv(io.BytesIO(out["evidence/confusion_counts.csv"]))) == 2*7*4*5


@pytest.mark.parametrize("bad",["horizon","label","duplicate"])
def test_rejects_broken_classification_evidence(bad):
    files = seven_day_fixture()
    key = "historical_test_classification_pairs.csv.gz"
    c = pd.read_csv(io.BytesIO(gzip.decompress(files[key])))
    if bad=="horizon":
        c = c[c.forecast_horizon_days!=7]
    elif bad=="label":
        c.loc[0,"target_air_quality_class"] = 1
    else:
        c = pd.concat([c,c.iloc[[0]]])
    files[key] = gzip.compress(c.to_csv(index=False).encode())
    with pytest.raises(ValueError):
        build_evidence(files,graphs=False)
