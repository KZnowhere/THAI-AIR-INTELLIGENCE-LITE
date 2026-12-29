"""Read-only academic presentation of a verified Unified Evaluation V3 archive.

No training, model imports, network, database access, or release decisions.
Usage: python -m training.academic_report_v4 SOURCE_V3.zip DESTINATION_V4.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from datetime import datetime, date
from html import escape
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

VERSION = "academic-report-v4.0.0"
SCHEMA = "unified-academic-evaluation-v4"
PROVINCES = {f"TH-{i}": n for i, n in enumerate((
    "Nakhon Ratchasima", "Buri Ram", "Surin", "Si Sa Ket", "Ubon Ratchathani",
    "Yasothon", "Chaiyaphum", "Amnat Charoen", "Bueng Kan", "Nong Bua Lam Phu",
    "Khon Kaen", "Udon Thani", "Loei", "Nong Khai", "Maha Sarakham",
    "Roi Et", "Kalasin", "Sakon Nakhon", "Nakhon Phanom", "Mukdahan"), 30)}
PARTS = ("validation", "historical_test")
H = "forecast_horizon_days"
KEY = ["province_id", "date", "target_date", H]
MODELS = {"regression": ("LightGBM", "XGBoost", "Persistence"),
          "classification": ("RF-B", "Logistic Regression", "Persistence")}
TARGET = {"regression": "target_pm25", "classification": "target_air_quality_class"}
METRICS = {"regression": ("mae", "rmse", "r2"),
           "classification": ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
LABEL = {"mae": "MAE (µg/m³)", "rmse": "RMSE (µg/m³)", "r2": "R²",
         "accuracy": "Accuracy", "macro_precision": "Macro precision",
         "macro_recall": "Macro recall", "macro_f1": "Macro F1"}
COLORS = {"LightGBM": "#0072B2", "RF-B": "#0072B2", "XGBoost": "#D55E00",
          "Logistic Regression": "#D55E00", "Persistence": "#666666", "Reference": "#009E73"}
REG = "02_Regional_Evaluation"
PROV = "03_Provincial_Evaluation"
DIAG = "04_Diagnostic_Analysis"
PRED = "05_Prediction_Data"
TRAIN = "06_Training_Evidence"
PROD = "07_Production_Evidence"
SUMMARY = "01_Summary"
FLAGS = ("regional", "provincial", "time_series", "confusion", "residual",
         "seasonal", "baseline", "excel", "html", "technical", "probability")
PROFILES = {
    "BASIC": ("regional", "html", "technical"),
    "PROVINCIAL": ("regional", "provincial", "html", "technical"),
    "ACADEMIC_FULL": FLAGS,
}


@dataclass(frozen=True)
class ReportOptions:
    profile: str = "ACADEMIC_FULL"
    dpi: int = 300
    formats: tuple = ("png",)
    provinces: tuple = tuple(PROVINCES)
    horizons: tuple = tuple(range(1, 8))
    partitions: tuple = PARTS
    include: tuple = ()
    start: str | None = None
    end: str | None = None
    timezone: str = "Asia/Bangkok"
    workers: int = 2

    @property
    def flags(self):
        return self.include if self.profile == "CUSTOM" else PROFILES[self.profile]

    def validate(self):
        if self.profile not in (*PROFILES, "CUSTOM") or not 300 <= self.dpi <= 600:
            raise ValueError("Unknown report profile or DPI outside 300–600")
        if not 1 <= self.workers <= 8:
            raise ValueError("workers must be 1–8")
        for values, allowed in ((self.formats, ("png", "svg")), (self.provinces, PROVINCES),
                                (self.horizons, range(1, 8)), (self.partitions, PARTS)):
            if not values or len(values) != len(set(values)) or set(values) - set(allowed):
                raise ValueError("Invalid report scope")
        if set(self.flags) - set(FLAGS):
            raise ValueError("Unknown include option")
        if self.profile != "CUSTOM" and self.include:
            raise ValueError("include is supported only in CUSTOM")
        for value in (self.start, self.end):
            if value and date.fromisoformat(value).isoformat() != value:
                raise ValueError("Use ISO target date YYYY-MM-DD")
        if self.start and self.end and pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("start must not be after end")
        ZoneInfo(self.timezone)
        return self


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode()


def read_archive(source):
    """Accept only complete, hash-verified V3 sources; never extract ZIP paths."""
    with zipfile.ZipFile(source) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or any(
            PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names
        ):
            raise ValueError("Unsafe or duplicated archive paths")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("schema") != "unified-evaluation-v3":
            raise ValueError("A verified Unified V3 archive is required")
        expected = manifest["sha256"]
        if set(names) != set(expected) | {"manifest.json"} or z.testzip():
            raise ValueError("Incomplete source archive")
        files = {n: z.read(n) for n in expected}
        if any(digest(v) != expected[n] for n, v in files.items()):
            raise ValueError("Source SHA-256 mismatch")
    cfg = json.loads(files["configuration.json"])
    selection = json.loads(files["selection_manifest.json"])
    if (cfg["run_id"] != manifest["run_id"] or selection["run_id"] != manifest["run_id"]
            or selection["partition"] != "validation" or selection["test_used_to_rank"] is not False
            or selection["split_sha256"] != cfg["split_sha256"]
            or selection["config_sha256"] != cfg["config_sha256"]):
        raise ValueError("Inconsistent experiment or selection metadata")
    if cfg["classification_horizons"] != list(range(1, 8)) or cfg["regression_horizons"] != list(range(1, 8)):
        raise ValueError("V4 requires actual D+1–7 predictions; never fill missing horizons")
    if len(selection["decisions"]) != 21 or {
        (r["task"], r["province_id"]) for r in selection["decisions"]
    } != {("classification", "ALL")} | {("regression", p) for p in PROVINCES}:
        raise ValueError("Selection scope differs from the recorded contract")
    return files, manifest, cfg, selection


def csv_read(files, name):
    return pd.read_csv(io.BytesIO(files[name]), compression="gzip" if name.endswith(".gz") else None)


def class_stats(y, pred):
    m = np.bincount((y.astype(int)-1)*5 + pred.astype(int)-1, minlength=25).reshape(5, 5)
    support, predicted, tp = m.sum(1), m.sum(0), m.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(5), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(5), where=support != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(5), where=precision+recall != 0)
    return m, support, precision, recall, f1


def regression_stats(y, p):
    e = p-y
    high = y > 37.5
    return dict(mae=np.abs(e).mean(), rmse=np.sqrt(np.mean(e**2)),
                r2=1-np.sum(e**2)/np.sum((y-y.mean())**2) if len(y)>1 and np.ptp(y) else np.nan,
                bias=e.mean(), high_count=int(high.sum()),
                high_mae=np.abs(e[high]).mean() if high.any() else np.nan,
                high_bias=e[high].mean() if high.any() else np.nan)


def prepare(files, cfg, selection):
    """Verify all recorded metrics against pairs. Extra diagnostics never rank models."""
    metrics = pd.concat([csv_read(files, p+"_metrics.csv") for p in PARTS], ignore_index=True)
    key = ["partition", "task", "province_id", "horizon", "model"]
    expected = {(p,t,pid,h,m) for p in PARTS for t in MODELS for pid in ("ALL",*PROVINCES)
                for h in range(1,8) for m in MODELS[t]}
    if metrics.duplicated(key).any() or set(map(tuple, metrics[key].to_numpy())) != expected:
        raise ValueError("Invalid metric key coverage")
    mi = metrics.set_index(key)
    pairs, coverage, classes, matrices, events, residuals, baseline, probability, season = {}, [], [], [], [], [], [], [], []
    compared = 0
    for part in PARTS:
        for task, models in MODELS.items():
            f = csv_read(files, f"{part}_{task}_pairs.csv.gz")
            if (f.duplicated(KEY).any() or f.isna().any().any()
                    or set(f.province_id) != set(PROVINCES) or set(f[H]) != set(range(1,8))
                    or not (pd.to_datetime(f.target_date)-pd.to_datetime(f.date)).dt.days.eq(f[H]).all()):
                raise ValueError(f"Invalid origin/target keys: {part}/{task}")
            values = f[[TARGET[task], *models]].to_numpy()
            if not np.isfinite(values).all() or (task == "classification" and not np.isin(values, range(1,6)).all()):
                raise ValueError("Invalid prediction/target values")
            f = f.sort_values(KEY).reset_index(drop=True)
            pairs[part,task] = f
            for h, block in f.groupby(H):
                if len(block) != len(PROVINCES)*block.date.nunique():
                    raise ValueError("Incomplete province/date coverage")
                for pid, g in [("ALL",block),*block.groupby("province_id")]:
                    y = g[TARGET[task]].to_numpy()
                    info = dict(partition=part,task=task,province_id=pid,horizon=int(h),rows=len(g))
                    coverage.append(dict(**info,first_origin=g.date.min(),last_origin=g.date.max(),
                                         first_target=g.target_date.min(),last_target=g.target_date.max()))
                    scores = {}
                    for m in models:
                        p = g[m].to_numpy()
                        rec = dict(**info,model=m)
                        if task == "regression":
                            stats = regression_stats(y,p)
                            residuals.append(dict(**rec,**stats))
                        else:
                            cm, support, pr, rc, f1 = class_stats(y,p)
                            stats = dict(accuracy=np.mean(y==p),macro_precision=pr.mean(),macro_recall=rc.mean(),
                                         macro_f1=f1.mean(),balanced_accuracy=rc.mean(),weighted_f1=np.average(f1,weights=support))
                            for j in range(5):
                                k = j+1
                                stats.update({f"support_{k}":support[j],f"recall_{k}":rc[j],
                                              f"precision_{k}":pr[j],f"f1_{k}":f1[j]})
                                classes.append(dict(**rec,class_id=k,support=int(support[j]),precision=pr[j],recall=rc[j],f1=f1[j],
                                                    tp=int(cm[j,j]),fp=int(cm[:,j].sum()-cm[j,j]),fn=int(support[j]-cm[j,j])))
                                for a in range(5):
                                    matrices.append(dict(**rec,reference=k,predicted=a+1,count=int(cm[j,a]),
                                                         row_percent=100*cm[j,a]/support[j] if support[j] else np.nan,
                                                         support=int(support[j])))
                            for k in (4,5):
                                for definition in ("exact_class","at_least_class"):
                                    yy,pp = (y==k,p==k) if definition=="exact_class" else (y>=k,p>=k)
                                    tp,fp,fn = int((yy&pp).sum()),int((~yy&pp).sum()),int((yy&~pp).sum())
                                    events.append(dict(**rec,class_id=k,definition=definition,tp=tp,fp=fp,fn=fn,
                                                       support=tp+fn,precision=tp/(tp+fp) if tp+fp else np.nan,
                                                       recall=tp/(tp+fn) if tp+fn else np.nan))
                        saved = mi.loc[part,task,pid,h,m]
                        if int(saved.rows) != len(g):
                            raise ValueError("Sample count mismatch")
                        for k,v in stats.items():
                            if k in saved and k not in ("bias","high_bias") and not np.isclose(v,saved[k],rtol=1e-9,atol=1e-10,equal_nan=True):
                                raise ValueError(f"Recorded metric mismatch: {part}/{task}/{pid}/{h}/{m}/{k}")
                            compared += int(k in saved)
                        scores[m] = stats
                    base = scores["Persistence"]
                    for m in models[:-1]:
                        s = scores[m]
                        if task == "regression":
                            delta = {k+"_reduction_percent":100*(base[k]-s[k])/base[k] if base[k] else np.nan for k in ("mae","rmse")}
                            delta["r2_difference"] = s["r2"]-base["r2"]
                        else:
                            delta = {k+"_difference_pp":100*(s[k]-base[k]) for k in METRICS[task]}
                        baseline.append(dict(**info,model=m,**delta))
            # Origin month grouping matches _rfsg_season's Jan–Apr / May–Oct / Nov–Dec definition.
            month = pd.to_datetime(f.date).dt.month
            names = np.select([month.isin([1,2,3,4]), month.isin([5,6,7,8,9,10])],
                              ["jan_apr_haze","may_oct_wet"], default="nov_dec_cool")
            fseason = f.assign(season=names)
            for (h,n), block in fseason.groupby([H,"season"]):
                for pid,g in [("ALL",block),*block.groupby("province_id")]:
                    y=g[TARGET[task]].to_numpy()
                    for m in models:
                        p=g[m].to_numpy()
                        if task=="regression":
                            stats=regression_stats(y,p)
                        else:
                            _,support,pr,rc,f1=class_stats(y,p)
                            stats=dict(accuracy=np.mean(y==p),macro_f1=f1.mean(),macro_precision=pr.mean(),macro_recall=rc.mean(),
                                       **{f"support_{k+1}":int(v) for k,v in enumerate(support)})
                        season.append(dict(partition=part,task=task,province_id=pid,horizon=h,season=n,model=m,rows=len(g),**stats))
        r,c = pairs[part,"regression"],pairs[part,"classification"]
        if not r[KEY].equals(c[KEY]):
            raise ValueError("Regression/classification keys differ")
        for model in ("target_pm25","Persistence"):
            expected_class = 1+np.searchsorted([15.,25.,37.5,75.],r[model],side="left")
            if not np.array_equal(expected_class,c["target_air_quality_class" if model=="target_pm25" else model]):
                raise ValueError("Class labels or persistence differ from reference")
        probname=f"evidence/{part}_probabilities.csv.gz"
        if probname in files:
            probabilities=csv_read(files,probname).sort_values(KEY).reset_index(drop=True)
            if not c[KEY+[TARGET["classification"]]].equals(probabilities[KEY+[TARGET["classification"]]]):
                raise ValueError("Probability keys or labels disagree")
            for m in MODELS["classification"][:-1]:
                v=probabilities[[f"{m}_prob_{j}" for j in range(1,6)]].to_numpy()
                if not np.isfinite(v).all() or (v<0).any() or (v>1+1e-9).any() or not np.allclose(v.sum(1),1,atol=1e-6):
                    raise ValueError("Invalid recorded probabilities")
                # Report confidence reliability of argmax, not a recalibrated model.
                if not np.array_equal(v.argmax(1)+1,c[m]):
                    raise ValueError("Recorded probability/label mismatch")
                d=c[KEY].assign(confidence=v.max(1),correct=c[m].eq(c[TARGET["classification"]]),
                                bin=np.minimum((v.max(1)*10).astype(int),9))
                for (h,b),g in d.groupby([H,"bin"]):
                    probability.append(dict(partition=part,horizon=h,model=m,confidence_bin=int(b),rows=len(g),
                                            mean_confidence=g.confidence.mean(),empirical_accuracy=g.correct.mean()))
    decisions=pd.DataFrame(selection["decisions"])
    for d in decisions.itertuples():
        s=metrics[(metrics.partition=="validation")&(metrics.task==d.task)&(metrics.province_id==d.province_id)]
        score=s.groupby("model")["mae" if d.task=="regression" else "macro_f1"].mean()
        for m,v in ((d.original,d.original_score),(d.challenger,d.challenger_score),("Persistence",d.persistence)):
            if not np.isclose(score[m],v,rtol=0,atol=1e-10):
                raise ValueError("Recorded validation decision scores changed")
        winner=d.original if (score[d.original]<=score[d.challenger] if d.task=="regression" else score[d.original]>=score[d.challenger]) else d.challenger
        if winner!=d.winner:
            raise ValueError("Recorded validation winner differs")
    return metrics,pairs,{k:pd.DataFrame(v) for k,v in dict(
        coverage=coverage,per_class=classes,confusion=matrices,critical_class=events,
        residuals=residuals,baseline=baseline,probability=probability,season=season).items()},compared


def plot_setup():
    import matplotlib
    matplotlib.use("Agg",force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,
                         "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white",
                         "svg.fonttype":"path"})
    return plt


def province_name(pid):
    return "Northeast Thailand (ALL)" if pid=="ALL" else PROVINCES[pid]+" ("+pid+")"


def part_label(part):
    return "Validation" if part=="validation" else "Historical retrospective test"


def chart_save(fig, root, name, opts, meta, scope, title, note=""):
    plt=plot_setup()
    origin=scope.get("origin","N/A"); target=scope.get("target","N/A")
    fig.suptitle(title,weight="bold",fontsize=13,y=.97)
    foot=(f"{scope['province']} | {scope['partition']} | {scope['horizon']} | Origin: {origin} | Target: {target}\n"
          f"Run {meta['run_id']} | Pipeline {meta['pipeline_version']}\n"
          f"Training: {meta['training_timestamp']} | Evaluation: {meta['evaluation_timestamp']} | Report: {meta['generated_at']}")
    if note:
        foot += "\n"+note
    fig.text(.025,.018,foot,va="bottom",fontsize=7.2,color="#374151")
    # Physical footer clearance prevents the x-axis of short confusion panels crossing metadata.
    bottom=max(.09,1.0/fig.get_figheight())
    fig.tight_layout(rect=(0,bottom,1,.91),pad=1.3)
    dest=Path(root)/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    for fmt in opts.formats:
        fig.savefig(dest.with_suffix("."+fmt),dpi=opts.dpi,format=fmt,facecolor="white")
    plt.close(fig)


def scope_for(f,pid,part,horizon):
    return dict(province=province_name(pid),partition=part_label(part),horizon=horizon,
                origin=f.date.min()+" – "+f.date.max(),target=f.target_date.min()+" – "+f.target_date.max())


def plot_line(ax,x,y,m,**kw):
    ax.plot(x,y,color=COLORS[m],label=m,ls="--" if m=="Persistence" else "-",lw=1.5,**kw)


def metric_charts(root,opts,meta,pid,part,task,metric_frame,dates,limits):
    plt=plot_setup()
    models=MODELS[task]
    f=metric_frame
    hz="D1-D7" if set(opts.horizons)==set(range(1,8)) else "D"+"-".join(map(str,opts.horizons))
    for k in METRICS[task]:
        fig,ax=plt.subplots(figsize=(9,4.7))
        for m,marker in zip(models,("o","s","^")):
            g=f[f.model==m].sort_values("horizon")
            plot_line(ax,g.horizon,g[k],m,marker=marker)
        ax.set(xlabel="Forecast horizon",ylabel=LABEL[k],xticks=opts.horizons,
               xticklabels=[f"D+{h}" for h in opts.horizons],ylim=limits[k])
        ax.legend(loc="best",frameon=False,ncol=3,fontsize=9)
        if f[k].isna().any():
            ax.text(.01,.02,"N/A: unavailable metric",transform=ax.transAxes,fontsize=8)
        folder=f"{REG}/{task}/{part}" if pid=="ALL" else f"{PROV}/{pid}_{PROVINCES[pid].replace(' ','_')}/{task}/{part}"
        chart_save(fig,root,f"{folder}/{pid}_{part}_{task}_{k}_{hz}",opts,meta,scope_for(dates,pid,part,hz),
                   f"{province_name(pid)} · {task.title()} · {LABEL[k]}")


def timeseries(root,opts,meta,pid,part,task,f):
    plt=plot_setup()
    import matplotlib.dates as md
    hz=sorted(opts.horizons)
    full=f
    if opts.start:
        f=f[f.target_date>=opts.start]
    if opts.end:
        f=f[f.target_date<=opts.end]
    fig,axs=plt.subplots(4,2,figsize=(12.5,11.2),squeeze=False)
    for ax,h in zip(axs.flat,hz):
        g=f[f[H]==h].sort_values("target_date")
        x=pd.to_datetime(g.target_date)
        for m in ("Reference",*MODELS[task]):
            y=g[TARGET[task] if m=="Reference" else m]
            if task=="classification":
                ax.step(x,y,where="post",label=m,color=COLORS[m],lw=.9,alpha=.84)
                ax.set(yticks=range(1,6),ylim=(.8,5.2),ylabel="Air quality class")
            else:
                plot_line(ax,x,y,m)
                ax.set(ylabel="PM2.5 (µg/m³)")
        ax.set_title(f"D+{h} · n={len(g)}",loc="left",fontsize=10)
        ax.xaxis.set_major_locator(md.AutoDateLocator(minticks=3,maxticks=5))
        ax.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
        ax.tick_params(axis="x",labelrotation=18,labelsize=8)
        if g.empty:
            ax.text(.5,.5,"No rows in selected target dates",transform=ax.transAxes,ha="center")
    for ax in list(axs.flat)[len(hz):]:
        ax.axis("off")
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.925),ncol=4,frameon=False)
    scope=scope_for(f if len(f) else full,pid,part," / ".join(f"D+{h}" for h in hz))
    if f.empty:
        scope.update(origin="N/A (no selected rows)",target="N/A (no selected rows)")
    chart_save(fig,root,f"{DIAG}/actual_vs_predicted/{pid}/{part}/{pid}_{part}_{task}_D"+("-".join(map(str,hz))),
               opts,meta,scope,f"{province_name(pid)} · {task.title()} · Reference vs predicted",
               "Target-date x-axis. Each panel is a separate direct horizon. Full source pairs retained.")


def confusion_chart(root,opts,meta,pid,part,g,h):
    plt=plot_setup()
    fig,axs=plt.subplots(1,3,figsize=(12,5.6))
    y=g[TARGET["classification"]].to_numpy()
    for ax,model in zip(axs,MODELS["classification"]):
        m,s,_,_,_=class_stats(y,g[model].to_numpy())
        frac=np.divide(m,s[:,None],out=np.zeros((5,5)),where=s[:,None]!=0)
        ax.imshow(frac,cmap="Blues",vmin=0,vmax=1)
        ax.grid(False)
        ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),
               yticklabels=[f"{i+1} (n={s[i]})" for i in range(5)],xlabel="Predicted class",title=model)
        for (i,j),a in np.ndenumerate(m):
            ax.text(j,i,f"{a}\n{frac[i,j]:.0%}" if s[i] else "0\nN/A",
                    ha="center",va="center",fontsize=8,color="white" if frac[i,j]>.52 else "#10243a")
    axs[0].set_ylabel("Reference class (support)")
    chart_save(fig,root,f"{DIAG}/confusion_matrix/{pid}/{part}/{pid}_{part}_classification_confusion_D{h}",
               opts,meta,scope_for(g,pid,part,f"D+{h}"),f"{province_name(pid)} · Classification confusion matrix",
               "Cell: raw count and row-normalized percentage. No support = N/A.")


def residual_chart(root,opts,meta,pid,part,g):
    plt=plot_setup()
    fig,axs=plt.subplots(2,2,figsize=(11,8.5))
    y=g.target_pm25.to_numpy()
    for m in MODELS["regression"]:
        p=g[m].to_numpy(); e=p-y
        axs[0,0].hist(e,bins=45,histtype="step",lw=1.3,label=m,color=COLORS[m])
        axs[0,1].scatter(p,e,s=4,alpha=.15,color=COLORS[m],label=m,rasterized=True)
        axs[1,0].scatter(y,p,s=4,alpha=.15,color=COLORS[m],label=m,rasterized=True)
    for ax in axs[0]:
        ax.axhline(0,color="#999999",lw=.7) if ax is axs[0,1] else ax.axvline(0,color="#999999",lw=.7)
    mx=max(float(g[["target_pm25",*MODELS["regression"]]].max().max()),1)
    axs[1,0].plot([0,mx],[0,mx],color="#333333",ls="--",lw=.8)
    axs[0,0].set(title="Residual distribution",xlabel="Prediction − reference (µg/m³)",ylabel="Count")
    axs[0,1].set(title="Residual vs predicted",xlabel="Predicted PM2.5 (µg/m³)",ylabel="Residual (µg/m³)")
    axs[1,0].set(title="Reference vs predicted",xlabel="Reference PM2.5 (µg/m³)",ylabel="Predicted PM2.5 (µg/m³)")
    axs[1,1].boxplot([g[m]-g.target_pm25 for m in MODELS["regression"]],tick_labels=MODELS["regression"],showfliers=True)
    axs[1,1].set(title="Residual box plot",ylabel="Residual (µg/m³)")
    axs[0,0].legend(fontsize=8,frameon=False)
    chart_save(fig,root,f"{DIAG}/residual_analysis/{pid}/{part}/{pid}_{part}_regression_residuals",
               opts,meta,scope_for(g,pid,part,"Selected horizons"),f"{province_name(pid)} · Regression diagnostics",
               "Residual = prediction minus reference; all selected horizons pooled. Bias/high-PM2.5 tables are horizon-specific.")


def regional_diagnostics(root,opts,meta,part,r,c,metrics):
    """Four useful regional panels per partition, replacing eight legacy figures."""
    plt=plot_setup()
    hz=sorted(opts.horizons)
    suffix="D1-D7" if hz==list(range(1,8)) else "D"+"-".join(map(str,hz))
    # Regional confusion: one panel per horizon and candidate; counts in the CSV.
    fig,axs=plt.subplots(len(hz),3,figsize=(11,max(4.8,2.6*len(hz)+1)),squeeze=False)
    for i,h in enumerate(hz):
        g=c[c[H]==h]
        for j,m in enumerate(MODELS["classification"]):
            ax=axs[i,j]; cm,s,_,_,_=class_stats(g.target_air_quality_class.to_numpy(),g[m].to_numpy())
            f=np.divide(cm,s[:,None],out=np.zeros((5,5)),where=s[:,None]!=0)
            ax.imshow(f,cmap="Blues",vmin=0,vmax=1);ax.grid(False)
            ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),
                   title=f"D+{h} · {m}",xlabel="Predicted",ylabel="Reference")
            for (a,b),n in np.ndenumerate(cm):
                ax.text(b,a,str(n),ha="center",va="center",fontsize=6,color="white" if f[a,b]>.52 else "#10243a")
    chart_save(fig,root,f"{REG}/classification/{part}/ALL_{part}_classification_confusion_{suffix}",opts,meta,
               scope_for(c,"ALL",part,"Selected horizons"),"Regional confusion matrices","Counts; color = row fraction; class support and normalized results in CSV.")
    fig,axs=plt.subplots(1,3,figsize=(12,4.8))
    for ax,m in zip(axs,MODELS["classification"]):
        data=[]
        for h in hz:
            g=c[c[H]==h]
            _,_,_,_,f1=class_stats(g.target_air_quality_class.to_numpy(),g[m].to_numpy())
            data.append(f1)
        for i in range(5):
            ax.plot(hz,np.array(data)[:,i],marker="o",label=f"Class {i+1}",lw=1.1)
        ax.set(title=m,xticks=hz,ylim=(0,1),xlabel="Days ahead",ylabel="Exact-class F1")
    axs[-1].legend(fontsize=7,frameon=False)
    chart_save(fig,root,f"{REG}/classification/{part}/ALL_{part}_classification_class_scores_{suffix}",opts,meta,
               scope_for(c,"ALL",part,"Selected horizons"),"Regional exact-class F1 by horizon")
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    sub=metrics[(metrics.task=="regression")&(metrics.partition==part)&(metrics.province_id=="ALL")&metrics.horizon.isin(hz)]
    for ax,k,label in zip(axs,("mae","high_mae"),("All reference rows","Reference PM2.5 > 37.5")):
        for m in MODELS["regression"]:
            g=sub[sub.model==m].sort_values("horizon");plot_line(ax,g.horizon,g[k],m,marker="o")
        ax.set(title=label,xticks=hz,xlabel="Days ahead",ylabel="MAE (µg/m³)")
    axs[0].legend(fontsize=8,frameon=False)
    chart_save(fig,root,f"{REG}/regression/{part}/ALL_{part}_regression_baseline_{suffix}",opts,meta,
               scope_for(r,"ALL",part,"Selected horizons"),"Regional baseline and high-PM2.5 errors")
    res=r.copy()
    # Regional reference/each candidate mean over provinces; no new model or selection.
    fig,axs=plt.subplots(2,2,figsize=(12,7.5))
    for i,h in enumerate((hz[0],hz[-1])):
        g=res[res[H]==h]; agg=g.groupby("target_date")[["target_pm25",*MODELS["regression"]]].mean()
        for m in ("Reference",*MODELS["regression"]):
            plot_line(axs[i,0],pd.to_datetime(agg.index),agg["target_pm25" if m=="Reference" else m],m)
        for m in MODELS["regression"]:
            axs[i,1].hist(g[m]-g.target_pm25,bins=50,histtype="step",color=COLORS[m],label=m)
        axs[i,0].set(title=f"D+{h} regional arithmetic means",ylabel="PM2.5 (µg/m³)")
        axs[i,0].tick_params(axis="x",rotation=20,labelsize=8)
        axs[i,1].set(title=f"D+{h} residual distribution",xlabel="Prediction − reference (µg/m³)",ylabel="Rows")
    axs[0,0].legend(fontsize=7,ncol=2,frameon=False)
    chart_save(fig,root,f"{REG}/regression/{part}/ALL_{part}_regression_predictions_residuals",opts,meta,
               scope_for(r,"ALL",part,"Selected first/last horizon"),"Regional daily means and residuals")



def probability_chart(root,opts,meta,part,table,c):
    """Recorded top-class confidence bins: count and observed correctness (not recalibrated)."""
    plt=plot_setup()
    g=table[(table.partition==part)&table.horizon.isin(opts.horizons)]
    if g.empty:
        return
    fig,axs=plt.subplots(1,2,figsize=(11,5.6))
    for model in MODELS["classification"][:-1]:
        sub=g[g.model==model].copy()
        sub["sum_confidence"]=sub.mean_confidence*sub.rows
        sub["sum_correct"]=sub.empirical_accuracy*sub.rows
        bins=sub.groupby("confidence_bin")[["rows","sum_confidence","sum_correct"]].sum()
        if bins.empty:continue
        x=bins.sum_confidence/bins.rows
        y=bins.sum_correct/bins.rows
        axs[0].plot((bins.index+.5)/10,bins.rows,marker="o",label=model,color=COLORS[model])
        axs[1].plot(x,y,marker="o",label=model,color=COLORS[model])
    axs[0].set(title="Top-class confidence distribution",xlabel="Confidence bin midpoint",ylabel="Recorded rows",xlim=(0,1))
    axs[1].plot([0,1],[0,1],ls="--",color="#777777",label="Perfect agreement")
    axs[1].set(title="Reliability by confidence bin",xlabel="Mean recorded confidence",ylabel="Observed accuracy",xlim=(0,1),ylim=(0,1))
    for ax in axs:ax.legend(fontsize=8,frameon=False)
    chart_save(fig,root,f"{DIAG}/per_class/ALL_{part}_classification_probability",opts,meta,
               scope_for(c,"ALL",part,"Selected horizons"),"Recorded classifier confidence and reliability",
               "Pooled rows, 10 bins; weighted by row count. Descriptive only; no recalibration.")

def plot_job(args):
    root,opts,meta,pid,part,metrics,r,c,limits=args
    for task,f in (("regression",r),("classification",c)):
        local=metrics[(metrics.partition==part)&(metrics.task==task)&(metrics.province_id==pid)&metrics.horizon.isin(opts.horizons)]
        if ("regional" if pid=="ALL" else "provincial") in opts.flags:
            metric_charts(root,opts,meta,pid,part,task,local,f,limits)
        if pid!="ALL" and "time_series" in opts.flags:
            timeseries(root,opts,meta,pid,part,task,f)
    if pid=="ALL" and "regional" in opts.flags:
        regional_diagnostics(root,opts,meta,part,r,c,metrics)
    if pid!="ALL" and "confusion" in opts.flags:
        for h,g in c.groupby(H):
            confusion_chart(root,opts,meta,pid,part,g,int(h))
    if pid!="ALL" and "residual" in opts.flags:
        residual_chart(root,opts,meta,pid,part,r)
    return f"{pid} {part}"


def write_csv(root,path,df):
    dst=root/path;dst.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dst,index=False,encoding="utf-8-sig",na_rep="")


def put(root,path,blob):
    dest=root/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(blob)


def source_path(name):
    """The V3 source archive remains unchanged; mapping is part of the V4 manifest."""
    if name=="configuration.json": return f"{TRAIN}/configuration/{name}"
    if "parameters.json" in name: return f"{TRAIN}/parameters/{name}"
    if name=="tuning.csv": return f"{TRAIN}/tuning/{name}"
    if name.startswith("selection"): return f"{TRAIN}/model_selection/{name}"
    if name.endswith("_metrics.csv"): return f"{TRAIN}/{name.removesuffix('_metrics.csv')}/{name}"
    if "_pairs.csv.gz" in name and not name.startswith("evidence/"):
        return f"{PRED}/{'classification' if 'classification' in name else 'regression'}/{name}"
    if name.startswith("evidence/"):
        n=name.split("/",1)[1]
        if "probabilities" in n:return f"{PRED}/probabilities/{n}"
        if "runtime_parity" in n:return f"{PROD}/runtime_parity/{n}"
        if "gates" in n:return f"{PROD}/quality_gates/{n}"
        if "production_review" in n:return f"{PROD}/production_review/{n}"
        if "walk_forward" in n or n=="classification_support.csv":return f"{TRAIN}/walk_forward/{n}"
        if "seasonal" in n:return f"{DIAG}/seasonal_analysis/{n}"
        if n in ("decision_trace.csv","fixed_selection_replay.csv","selection_method.txt"):return f"{TRAIN}/model_selection/{n}"
        if n in ("rebuild.py",):return f"{TRAIN}/legacy/{n}"
        if n in ("per_class.csv","confusion_counts.csv","threshold_detection.csv"):
            return f"{DIAG}/per_class/legacy_regional/{n}"
        return f"{REG}/legacy_tables/{n}"
    return f"{TRAIN}/legacy/{name}"


def workbook(root,frames,meta):
    """Portable Python runtime export; no formulas overwrite recorded metrics."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.utils import get_column_letter
    w=openpyxl.Workbook();w.remove(w.active)
    for title,f in frames.items():
        sh=w.create_sheet(title)
        sh.append(["",title]);sh.append(["","Source: verified V3 archive | Run "+meta["run_id"]])
        sh.append([str(c) for c in f.columns])
        for row in f.itertuples(index=False,name=None):
            vals=[]
            for x in row:
                if pd.isna(x): vals.append("N/A")
                elif isinstance(x,np.generic): vals.append(x.item())
                else: vals.append(x)
            sh.append(vals)
        sh.freeze_panes="A4"
        sh.auto_filter.ref=f"A3:{get_column_letter(sh.max_column)}{sh.max_row}"
        sh["B1"].font=Font(name="Calibri",size=14,bold=True,color="173548")
        sh["B2"].font=Font(name="Calibri",size=10,color="526476")
        for cell in sh[3]:
            cell.fill=PatternFill("solid",fgColor="173548");cell.font=Font(name="Calibri",color="FFFFFF",bold=True,size=10)
            cell.alignment=Alignment(wrap_text=True,vertical="center")
        sh.row_dimensions[3].height=30
        for j,col in enumerate(f.columns,1):
            cells=sh[get_column_letter(j)]
            width=max(len(str(col))+2,min(52,max((len(str(x)) for x in f[col].head(200).dropna()),default=8)+2))
            sh.column_dimensions[get_column_letter(j)].width=max(12,min(52,width))
            for cell in cells[3:]:
                cell.font=Font(name="Calibri",size=10)
                if isinstance(cell.value,float):cell.number_format="0.0000"
            if col in ("mae","rmse","r2","macro_f1","accuracy") and len(f):
                sh.conditional_formatting.add(f"{get_column_letter(j)}4:{get_column_letter(j)}{sh.max_row}",
                    ColorScaleRule(start_type="min",start_color="F6D9C9" if col not in ("mae","rmse") else "D8EDE5",
                                   end_type="max",end_color="D8EDE5" if col not in ("mae","rmse") else "F6D9C9"))
        sh.sheet_view.showGridLines=False
    dest=root/SUMMARY/"Evaluation_Report.xlsx";dest.parent.mkdir(parents=True,exist_ok=True)
    w.save(dest)
    check=openpyxl.load_workbook(dest,read_only=True,data_only=True)
    if check.sheetnames!=list(frames):raise ValueError("Workbook sheet inventory mismatch")
    for title,f in frames.items():
        sh=check[title]
        if sh.max_row!=len(f)+3:raise ValueError("Workbook row count mismatch")
    check.close()


def html_report(root,frames,meta,opts):
    def table(f):
        return f.to_html(index=False,na_rep="N/A",float_format=lambda v:f"{v:.4f}",border=0,escape=True)
    def link(p):
        return "../"+p.relative_to(root).as_posix()
    figs=sorted(p for p in root.rglob("*") if p.suffix in (".png",".svg"))
    fgroups={}
    for p in figs:
        # Group by physical directory; file name provides task/partition/horizon.
        fgroups.setdefault(p.parent.relative_to(root).as_posix(),[]).append(p)
    nav="".join(f'<li><a href="#s{i}">{escape(name)}</a></li>' for i,name in enumerate(frames))
    body="".join(f'<section id="s{i}"><h2>{escape(name)}</h2>{table(f if len(f)<=100 else f.head(100))}'
                 + (f'<p>Showing 100 of {len(f)} rows. See Excel/CSV for the full table.</p>' if len(f)>100 else "")+"</section>"
                 for i,(name,f) in enumerate(frames.items()))
    gallery="".join(f'<details><summary>{escape(k)} ({len(v)} files)</summary><ul>'
                    +"".join(f'<li><a href="{escape(link(p))}">{escape(p.name)}</a></li>' for p in v)+"</ul></details>" for k,v in fgroups.items())
    excel='<p><a href="Evaluation_Report.xlsx">Evaluation workbook</a></p>' if "excel" in opts.flags else ""
    html=f"""<!doctype html><html lang="th"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Esanairligence — Academic Evaluation V4</title><style>
    body{{font:16px/1.65 system-ui,sans-serif;max-width:1240px;margin:2rem auto;padding:1.2rem;color:#173548}}
    h1,h2{{color:#006862}}nav ul{{display:flex;gap:1rem;flex-wrap:wrap;list-style:none;padding:0}}
    a{{color:#075985}}section{{overflow:auto;margin:2rem 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}
    th,td{{padding:6px 10px;border-bottom:1px solid #d6e1e6;text-align:right}}th{{background:#173548;color:white}}
    tr:nth-child(even){{background:#f1f5f6}}details{{margin:.55rem 0}}summary{{cursor:pointer}}code{{overflow-wrap:anywhere}}
    </style><h1>Esanairligence — Academic Evaluation V4</h1><p>Run ID: <code>{escape(meta['run_id'])}</code> | {escape(meta['generated_at'])}</p>
    <p>ผลการประเมินจาก Prediction Pairs เดิม ไม่มีการฝึกใหม่ ไม่เปลี่ยนผลคัดเลือก และไม่อนุมัติ Production.
    Classification เป็น Pooled Model; รายจังหวัดเป็น Diagnostic เท่านั้น.</p>
    <p>Historical test เป็นการประเมินย้อนหลัง ไม่ใช่การทดสอบ prospective อิสระ.
    แหล่งอ้างอิง: {escape(meta['source_reference'])}. Fixed-five macro metrics: คลาสไม่มีตัวอย่างคิดตามสัญญาเดิม (zero_division=0).
    Residual = prediction − reference. High PM2.5 หมายถึง reference &gt; 37.5 µg/m³. Baseline error reduction ใช้ %, ผลต่าง classification ใช้ percentage points.</p>
    <p>Registry/active status: Not verified by this report. Training timestamp: {escape(meta['training_timestamp'])}; evaluation timestamp: {escape(meta['evaluation_timestamp'])}.</p>
    {excel}<p><a href="../manifest.json">Manifest & SHA-256</a> | <a href="../README.txt">Readme</a></p>
    <nav><ul>{nav}<li><a href="#charts">Provincial / regional charts</a></li></ul></nav>{body}
    <section id="charts"><h2>Charts — select province, task, partition</h2>{gallery}</section>
    <p>ไฟล์หลักและ CSV อยู่ในโฟลเดอร์ภายใน ZIP; extract ZIP ก่อนเปิดเพื่อให้ Relative Links ทำงาน. ไม่มี CDN.</p></html>"""
    put(root,f"{SUMMARY}/SUMMARY_TH.html",html.encode())


def build_report(source,destination,options=None):
    opts=(options or ReportOptions()).validate()
    source=Path(source);destination=Path(destination)
    if destination.exists() or destination.resolve()==source.resolve():
        raise FileExistsError("Use a new destination; never overwrite the release evidence")
    destination.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(destination.parent).free < 512*1024**2:
        raise OSError("Insufficient report workspace (need at least 512 MiB free)")
    began=time.monotonic()
    files,old,cfg,selection=read_archive(source)
    metrics,pairs,tables,compared=prepare(files,cfg,selection)
    meta=dict(run_id=cfg["run_id"],pipeline_version=cfg["pipeline_version"],
              training_timestamp=cfg.get("training_timestamp") or "Not recorded",
              evaluation_timestamp=cfg.get("evaluation_timestamp") or "Not recorded",
              generated_at=datetime.now(ZoneInfo(opts.timezone)).isoformat(timespec="seconds"),
              source_reference=cfg.get("source_reference","Not recorded"))
    missing=[]
    if meta["training_timestamp"]=="Not recorded":missing.append("Training timestamp not recorded in source")
    if meta["evaluation_timestamp"]=="Not recorded":missing.append("Evaluation timestamp not recorded in source")
    if tables["probability"].empty:missing.append("Probability scores not recorded; probability diagnostics skipped")
    mapping=[]
    with tempfile.TemporaryDirectory(prefix="academic-v4-",dir=destination.parent) as tmp:
        root=Path(tmp)
        # All unique original numerical evidence stays byte-identical. Presentation-only duplicates
        # can be reconstructed from the preserved source and selection manifest.
        for name,blob in files.items():
            if name in ("SUMMARY_TH.html","README.txt"):
                mapping.append(dict(original=name,new="01_Summary/SUMMARY_TH.html or README.txt",action="superseded presentation; original retained in V3 archive"))
                continue
            if name.startswith("figures/"):
                mapping.append(dict(original=name,new="02_Regional_Evaluation or 03_Provincial_Evaluation",
                                    action="superseded presentation; original retained in V3 archive"))
                continue
            if name.startswith("evidence/") and name.endswith("_selected_pairs.csv.gz"):
                mapping.append(dict(original=name,new=f"{PRED}/regression + {TRAIN}/model_selection/selection_manifest.json",
                                    action="derived duplicate; selected prediction = row[recorded province winner]; error = selected - target"))
                continue
            dest=source_path(name)
            put(root,dest,blob)
            mapping.append(dict(original=name,new=dest,action="byte-identical"))
        with zipfile.ZipFile(source) as z:
            original_manifest= z.read("manifest.json")
        put(root,f"{TRAIN}/source_manifest.json",original_manifest)
        mapping.append(dict(original="manifest.json",new=f"{TRAIN}/source_manifest.json",action="source manifest preserved byte-identical"))
        pd.DataFrame(mapping).to_csv(root/TRAIN/"file_mapping.csv",index=False)
        df=metrics.copy()
        df.insert(5,"province_name",df.province_id.map(PROVINCES).fillna("ALL — pooled/regional"))
        select=pd.DataFrame(selection["decisions"])
        select["margin_vs_runner_up"]=(select.original_score-select.challenger_score).abs()
        select["selection_reason"]=np.where(select.original_score==select.challenger_score,"tie_keep_original",
                                              np.where(select.task=="regression","lower_validation_mean_mae","higher_validation_macro_f1"))
        # Registry model is an intended name, not evidence that anything was registered or activated.
        select["registered_model"]="Not verified"
        select["active_model"]="Not verified"
        select["production_eligibility"]="See recorded quality gates/release preview; not certified here"
        reg_summary=df[(df.task=="regression")&(df.province_id=="ALL")].groupby(["partition","model"],as_index=False)[list(METRICS["regression"])].mean()
        cls_summary=df[(df.task=="classification")&(df.province_id=="ALL")].groupby(["partition","model"],as_index=False)[list(METRICS["classification"])].mean()
        for key,table in tables.items():
            if key=="season" and "seasonal" not in opts.flags:continue
            if key=="baseline" and "baseline" not in opts.flags:continue
            if key=="probability" and "probability" not in opts.flags:continue
            if key in ("per_class","confusion","critical_class") and "confusion" not in opts.flags:continue
            if key=="residuals" and "residual" not in opts.flags:continue
            folders={"coverage":f"{TRAIN}/configuration","per_class":f"{DIAG}/per_class",
                     "confusion":f"{DIAG}/confusion_matrix","critical_class":f"{DIAG}/per_class",
                     "residuals":f"{DIAG}/residual_analysis","baseline":f"{DIAG}/baseline_comparison",
                     "probability":f"{DIAG}/per_class","season":f"{DIAG}/seasonal_analysis"}
            write_csv(root,f"{folders[key]}/{key}.csv",table)
        write_csv(root,f"{REG}/regression/summary.csv",reg_summary)
        write_csv(root,f"{REG}/classification/summary.csv",cls_summary)
        write_csv(root,f"{TRAIN}/model_selection/selection_presentation.csv",select)
        invalid=[]
        for task,keys in METRICS.items():
            for k in keys:
                invalid.append(dict(task=task,metric=k,uncomputable=int(metrics.loc[metrics.task==task,k].isna().sum())))
        write_csv(root,f"{TRAIN}/configuration/uncomputable_metrics.csv",pd.DataFrame(invalid))
        frames={
            "Experiment Info":pd.DataFrame([{**meta,"report_profile":opts.profile,"historical_independent":cfg.get("historical_test_independent",False),
                                             "recorded_metrics_checked":compared}]).T.reset_index().set_axis(["field","value"],axis=1),
            "Configuration":pd.DataFrame([{"field":k,"value":json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v}
                                           for k,v in cfg.items()]),
            "Dataset Summary":tables["coverage"],
            "Regression Summary":reg_summary,
            "Classification Summary":cls_summary,
            "Province Metrics":df[df.province_id!="ALL"],
            "Horizon Metrics":df[df.province_id=="ALL"],
            "Class Metrics":tables["per_class"],
            "Baseline Comparison":tables["baseline"],
            "Seasonal Evaluation":tables["season"],
            "Model Selection":select,
            "Production Readiness":csv_read(files,"evidence/classification_gates.csv").assign(registered_model="Not verified",active_model="Not verified"),
        }
        if "excel" in opts.flags:workbook(root,frames,meta)
        limits={}
        for task,keys in METRICS.items():
            for k in keys:
                vals=metrics.loc[metrics.task==task,k].dropna()
                if task=="classification":limits[k]=(0,1.02)
                elif k=="r2":limits[k]=(min(float(vals.min()),0)-.04,max(1,float(vals.max()))+.04) if len(vals) else (-1,1)
                else:limits[k]=(0,max(float(vals.max())*1.06,1) if len(vals) else 1)
        jobs=[]
        # ALL always means the actual full regional population, not a mean of selected provinces.
        regions=("ALL",) if "regional" in opts.flags else ()
        locals_=opts.provinces if set(opts.flags)&{"provincial","time_series","confusion","residual"} else ()
        for pid in (*regions,*locals_):
            for part in opts.partitions:
                f=[]
                for task in MODELS:
                    g=pairs[part,task]; g=g[g[H].isin(opts.horizons)]
                    f.append(g if pid=="ALL" else g[g.province_id==pid])
                jobs.append((str(root),opts,meta,pid,part,metrics,*f,limits))
        if jobs:
            if opts.workers==1:
                for i,j in enumerate(jobs,1): print(f"Charts {i}/{len(jobs)}: {plot_job(j)}",flush=True)
            else:
                with ProcessPoolExecutor(max_workers=opts.workers) as pool:
                    for i,label in enumerate(pool.map(plot_job,jobs),1):print(f"Charts {i}/{len(jobs)}: {label}",flush=True)
        if "probability" in opts.flags and not tables["probability"].empty:
            for part in opts.partitions:
                c=pairs[part,"classification"]
                probability_chart(root,opts,meta,part,tables["probability"],c[c[H].isin(opts.horizons)])
        if "html" in opts.flags:html_report(root,frames,meta,opts)
        put(root,f"{SUMMARY}/experiment_summary.json",json_bytes(dict(**meta,report_options=asdict(opts),
            config_sha256=cfg["config_sha256"],data_fingerprint=cfg["data_fingerprint"],
            selection_sha256=digest(files["selection_manifest.json"]),source_schema=old["schema"],
            source_commit=cfg.get("reviewed_module_commit"),source_archive_sha256=file_digest(source),
            production_mutated=False,metrics_checked=compared)))
        put(root,"README.txt",("""Academic V4 — independent read-only presentation; NEVER a release authorization.
Extract ZIP before opening 01_Summary/SUMMARY_TH.html. Source V3 stays intact and is required by the release verifier.
Original unique numeric CSV/prediction/probability/selection/gate artifacts are preserved byte-for-byte; see 06_Training_Evidence/file_mapping.csv.
Original selected pairs are derived: selected model = stored province winner; selected value = column of that model; residual = selected - target.
Old charts are superseded; the original V3 source remains the compatibility layer for old paths and evidence/rebuild.py.
All scores are from recorded Validation / Historical Retrospective Test pairs (Open-Meteo/CAMS if recorded); no prospective or independent station claim.
Pooled classifier is evaluated by province only diagnostically. Fixed-five macro uses zero_division=0. Row-normalized confusion percentages with zero support are N/A.
Training/evaluation timestamps are Not recorded if absent. Report date is distinct. No registry or activation claims are inferred.
Time series panels are separated by horizon; selected target-date window affects visualization only. CSVs retain all rows.
Regional ALL means all 20 provinces; report scope affects chart selection, not source metrics or selection.
Technical evidence is mandatory even if the technical profile flag is absent; never remove source hashes or gate evidence.
Graph labels use English province names to avoid unavailable Thai fonts; Thai is supported in the UTF-8 offline HTML.
Season labels use origin month: Jan–Apr haze / May–Oct wet / Nov–Dec cool (existing _rfsg_season definition); recorded seasonal CV remains separate.
Baseline reduction in percent; classification differences in percentage points; residual = prediction − reference.
Verify all SHA-256 entries (manifest excludes its own hash). Rebuild with python -m training.academic_report_v4 SOURCE_V3.zip NEW_V4.zip.
""").encode())
        # Verify original byte identity before packing. A V4 archive is never used as release evidence.
        for rec in mapping:
            if rec["action"]=="byte-identical" and digest((root/rec["new"]).read_bytes())!=old["sha256"][rec["original"]]:
                raise ValueError("Original evidence changed")
        inventory={p.relative_to(root).as_posix():{"sha256":file_digest(p),"bytes":p.stat().st_size}
                   for p in sorted(root.rglob("*")) if p.is_file()}
        chart_names=[n for n in inventory if n.endswith(("."+opts.formats[0],))]
        # Count logical figures, not multiple exports of the same plot.
        provincial_reg=sum(n.startswith(PROV) and "/regression/" in n for n in chart_names)
        provincial_cls=sum(n.startswith(PROV) and "/classification/" in n for n in chart_names)
        if "provincial" in opts.flags:
            if provincial_reg!=len(opts.provinces)*len(opts.partitions)*3 or provincial_cls!=len(opts.provinces)*len(opts.partitions)*4:
                raise ValueError("Missing provincial metric charts")
        regional=sum(n.startswith(REG) for n in chart_names)
        if "regional" in opts.flags and regional!=len(opts.partitions)*11:raise ValueError("Missing regional charts")
        manifest=dict(schema=SCHEMA,report_generator_version=VERSION,report_generator_sha256=file_digest(Path(__file__)),**meta,
                      config_sha256=cfg["config_sha256"],data_fingerprint=cfg["data_fingerprint"],
                      source_commit=cfg.get("reviewed_module_commit"),source_archive_sha256=file_digest(source),
                      source_manifest_sha256=digest(original_manifest),dataset_date_ranges=tables["coverage"].query("province_id=='ALL'").to_dict("records"),
                      timezone=opts.timezone,province_count=len(PROVINCES),forecast_horizons=list(range(1,8)),models=MODELS,
                      report_profile=opts.profile,report_options=asdict(opts),file_count=len(inventory)+1,
                      chart_count=len(chart_names),core_chart_count=provincial_reg+provincial_cls+regional,
                      provincial_regression_charts=provincial_reg,provincial_classification_charts=provincial_cls,
                      regional_charts=regional,missing_or_skipped_outputs=missing,
                      disabled_by_profile=sorted(set(FLAGS)-set(opts.flags)),
                      report_generation_status="COMPLETE_WITH_LIMITATIONS" if missing else "COMPLETE",
                      generation_seconds=round(time.monotonic()-began,2),file_inventory=inventory,
                      sha256={n:v["sha256"] for n,v in inventory.items()})
        put(root,"manifest.json",json_bytes(manifest))
        partial=destination.with_name(destination.name+".partial")
        if partial.exists():raise FileExistsError(partial)
        try:
            with zipfile.ZipFile(partial,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for p in sorted(root.rglob("*")):
                    if p.is_file():z.write(p,p.relative_to(root).as_posix())
            verify_report(partial)
            partial.rename(destination)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Verified V4 {destination} | {manifest['chart_count']} charts | {manifest['file_count']} files",flush=True)
    return manifest


def verify_report(path):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read("manifest.json"))
        if m["schema"]!=SCHEMA or len(z.namelist())!=m["file_count"] or set(z.namelist())!=set(m["sha256"])|{"manifest.json"}:
            raise ValueError("Invalid V4 inventory")
        if z.testzip() or any(digest(z.read(k))!=v for k,v in m["sha256"].items()):
            raise ValueError("V4 file integrity failure")
        if any(z.getinfo(k).file_size!=v["bytes"] for k,v in m["file_inventory"].items()):
            raise ValueError("V4 byte inventory mismatch")
    return m


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("destination",type=Path)
    p.add_argument("--profile",choices=(*PROFILES,"CUSTOM"),default="ACADEMIC_FULL")
    p.add_argument("--dpi",type=int,default=300);p.add_argument("--formats",nargs="+",choices=["png","svg"],default=["png"])
    p.add_argument("--provinces",nargs="+",choices=list(PROVINCES),default=list(PROVINCES))
    p.add_argument("--horizons",nargs="+",type=int,choices=range(1,8),default=list(range(1,8)))
    p.add_argument("--partitions",nargs="+",choices=PARTS,default=list(PARTS))
    p.add_argument("--include",nargs="*",choices=FLAGS,default=[])
    p.add_argument("--start");p.add_argument("--end");p.add_argument("--timezone",default="Asia/Bangkok")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args(argv)
    build_report(a.source,a.destination,ReportOptions(a.profile,a.dpi,tuple(a.formats),tuple(a.provinces),
        tuple(a.horizons),tuple(a.partitions),tuple(a.include),a.start,a.end,a.timezone,a.workers))


if __name__=="__main__":
    main()
