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
