"""Report-only tests: no fitted model, no database, no runtime or release calls."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import tempfile
import unittest

from training.academic_report_v4 import (
    MODELS, PROVINCES, PARTS, H, TARGET, ReportOptions, build_report, class_stats,
    digest, prepare, read_archive, regression_stats, verify_report,
)


def source(tmp_path):
    import gzip
    uid="00000000-0000-4000-8000-000000000001"
    files={}
    decisions=[]
    all_metrics=[]
    for part in PARTS:
        start="2023-01-01" if part=="validation" else "2024-01-01"
        dates=pd.date_range(start,periods=3)
        metric_rows=[]
        for task,models in MODELS.items():
            rows=[]
            for pid in PROVINCES:
                for date in dates:
                    for h in range(1,8):
                        y=[12.,26.,60.][date.day-1]
                        raw=dict(province_id=pid,date=date.date().isoformat(),
                                 target_date=(date+pd.Timedelta(days=h)).date().isoformat(),**{H:h})
                        if task=="regression":
                            raw.update(target_pm25=y,LightGBM=y+1,XGBoost=y+2,Persistence=y+3)
                        else:
                            label=int(1+np.searchsorted([15.,25.,37.5,75.],y,side="left"))
                            raw.update(target_air_quality_class=label,**{"RF-B":label,"Logistic Regression":2,"Persistence":label})
                        rows.append(raw)
            f=pd.DataFrame(rows)
            files[f"{part}_{task}_pairs.csv.gz"]=gzip.compress(f.to_csv(index=False).encode(),mtime=0)
            for h,b in f.groupby(H):
                for pid,g in [("ALL",b),*b.groupby("province_id")]:
                    y=g[TARGET[task]].to_numpy()
                    for m in models:
                        p=g[m].to_numpy()
                        rec=dict(partition=part,task=task,province_id=pid,horizon=h,model=m,rows=len(g))
                        if task=="regression":
                            rec.update(regression_stats(y,p))
                        else:
                            cm,s,pr,rc,f1=class_stats(y,p)
                            rec.update(accuracy=np.mean(y==p),macro_precision=pr.mean(),macro_recall=rc.mean(),
                                       macro_f1=f1.mean(),balanced_accuracy=rc.mean(),weighted_f1=np.average(f1,weights=s))
                        metric_rows.append(rec)
        df=pd.DataFrame(metric_rows)
        files[part+"_metrics.csv"]=df.to_csv(index=False).encode()
        all_metrics.append(df)
    v=all_metrics[0]
    for task,pids in (("regression",PROVINCES),("classification",["ALL"])):
        for pid in pids:
            metric="mae" if task=="regression" else "macro_f1"
            s=v[(v.task==task)&(v.province_id==pid)].groupby("model")[metric].mean()
            a,b,base=MODELS[task]
            decisions.append(dict(task=task,province_id=pid,original=a,challenger=b,winner=a,
                                  original_score=s[a],challenger_score=s[b],persistence=s[base]))
    cfg=dict(run_id=uid,split_sha256="split",config_sha256="config",data_fingerprint="data",
             pipeline_version="fixture",classification_horizons=list(range(1,8)),
             regression_horizons=list(range(1,8)),source_reference="Synthetic test fixture")
    selection=dict(run_id=uid,partition="validation",test_used_to_rank=False,split_sha256="split",
                   config_sha256="config",decisions=decisions)
    files.update({"configuration.json":json.dumps(cfg).encode(),
                  "selection_manifest.json":json.dumps(selection).encode(),
                  "evidence/classification_gates.csv":b"model,horizon,passed\nRF-B,1,False\n"})
    path=tmp_path/"source.zip"
    with ZipFile(path,"w") as z:
        for n,b in files.items():z.writestr(n,b)
        z.writestr("manifest.json",json.dumps(dict(schema="unified-evaluation-v3",run_id=uid,
                                                  sha256={n:digest(b) for n,b in files.items()})))
    return path


class AcademicReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.tmp_path=Path(cls.temp.name)
        cls.source=source(cls.tmp_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fixed_five_and_negative_r2(self):
        m,s,pr,rc,f1=class_stats(np.array([1,1,2]),np.array([1,1,2]))
        assert s.tolist()==[2,1,0,0,0]
        assert f1.mean()==0.4
        assert regression_stats(np.array([1.,2.]),np.array([4.,4.]))["r2"]<0
        assert np.isnan(regression_stats(np.array([2.,2.]),np.array([1.,1.]))["r2"])


    def test_invalid_scope(self):
        with self.assertRaises(ValueError):ReportOptions(dpi=150).validate()
        with self.assertRaises(ValueError):ReportOptions(provinces=("TH-1",)).validate()
        with self.assertRaises(ValueError):ReportOptions(horizons=(1,1)).validate()
        with self.assertRaises(ValueError):ReportOptions(start="2025-03-01",end="2025-01-01").validate()


    def test_source_integrity_rejects_tampering(self):
        tmp_path=self.tmp_path
        source=self.source
        bad=tmp_path/"bad.zip"
        with ZipFile(source) as z, ZipFile(bad,"w") as out:
            for n in z.namelist():out.writestr(n,z.read(n)+ (b"x" if n=="validation_metrics.csv" else b""))
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            read_archive(bad)


    def test_source_metrics_and_custom_report(self):
        tmp_path=self.tmp_path
        source=self.source
        files,old,cfg,selection=read_archive(source)
        metrics,pairs,tables,checked=prepare(files,cfg,selection)
        assert len(metrics)==1764 and checked>0
        assert tables["probability"].empty
        assert tables["confusion"].shape[0]==2*7*21*3*25
        options=ReportOptions(profile="CUSTOM",provinces=("TH-40",),horizons=(1,),partitions=("validation",),
                              include=("provincial","html","confusion"),workers=1)
        dest=tmp_path/"v4.zip"
        source_before=source.read_bytes()
        result=build_report(source,dest,options)
        assert source_before==source.read_bytes()
        assert result["provincial_regression_charts"]==3
        assert result["provincial_classification_charts"]==4
        assert result["chart_count"]==8
        assert verify_report(dest)["run_id"]==cfg["run_id"]
        assert len(result["missing_or_skipped_outputs"])==3
        with ZipFile(dest) as z:
            assert z.read("05_Prediction_Data/regression/validation_regression_pairs.csv.gz")==files["validation_regression_pairs.csv.gz"]
            assert z.read("06_Training_Evidence/model_selection/selection_manifest.json")==files["selection_manifest.json"]
            assert "01_Summary/SUMMARY_TH.html" in z.namelist()
        with self.assertRaises(FileExistsError):build_report(source,dest,options)
