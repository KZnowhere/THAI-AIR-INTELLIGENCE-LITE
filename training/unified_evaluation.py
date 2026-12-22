"""Rebuild thesis evidence from paired files without loading a fitted model."""
import gzip
import io
import json
from html import escape

import numpy as np
import pandas as pd


def build_evidence(files, graphs=True):
    """Return shareable report files. No credentials, machine paths or model weights."""
    if graphs:
        import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, r2_score
    from matplotlib.dates import DateFormatter

    def read(name):
        return pd.read_csv(io.BytesIO(files[name]), compression="gzip" if name.endswith(".gz") else None)

    meta = json.loads(files["selection_manifest.json"])
    config = json.loads(files["configuration.json"])
    uid = config["run_id"]
    choices = pd.DataFrame(meta["decisions"])
    reg = choices[choices.task == "regression"].set_index("province_id")
    cls = choices[choices.task == "classification"].iloc[0]
    provinces = [f"TH-{i}" for i in range(30, 50)]
    if (uid != meta["run_id"] or config["split_sha256"] != meta["split_sha256"]
            or meta["partition"] != "validation" or meta["test_used_to_rank"] is not False
            or sorted(reg.index) != provinces or len(choices) != 21 or cls.province_id != "ALL"):
        raise ValueError("Inconsistent validation decisions")
    ref, selected = "Persistence", "Validation selection"
    hcol, pid = "forecast_horizon_days", "province_id"
    reg_names = [reg.iloc[0].original, reg.iloc[0].challenger, ref]
    cls_names = [cls.original, cls.challenger, ref]
    cls_horizons = config.get("classification_horizons", [1])
    if cls_horizons not in ([1], list(range(1, 8))):
        raise ValueError("Unexpected classification horizons")
    multi = len(cls_horizons) == 7
    scope_label = "D+1 ถึง D+7" if multi else "D+1"
    threshold = "Regression threshold"
    result, rr, cc, pc, cm, events, scope, local = {}, [], [], [], [], [], [], []
    colors = ["#155A76", "#C45C27", "#63758C", "#508659"]

    def csv(name, rows):
        result["evidence/"+name+".csv"] = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")

    def save(fig, part, name):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=165, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        result[f"figures/{part}_{name}.png"] = buf.getvalue()

    def verify_pick(d, scores, higher=False):
        s = [scores[d.original], scores[d.challenger], scores[ref]]
        if (not np.allclose(s, [d.original_score,d.challenger_score,d.persistence], atol=1e-10, rtol=0)
                or d.winner != (d.challenger if (s[1]>s[0] if higher else s[1]<s[0]) else d.original)):
            raise ValueError("Decision does not match validation pairs")

    for part in ("validation", "historical_test"):
        prefix = "Validation" if part == "validation" else "Historical test (descriptive)"
        r = read(part+"_regression_pairs.csv.gz")
        c = read(part+"_classification_pairs.csv.gz")
        for f, task, horizons in [(r,"regression",range(1,8)), (c,"classification",cls_horizons)]:
            target = pd.to_datetime(f.target_date)
            origins = pd.to_datetime(f.date)
            if (f.duplicated([pid,"date",hcol]).any() or f.isna().any().any()
                    or not (target-origins).dt.days.eq(f[hcol]).all()
                    or set(f[hcol]) != set(horizons)):
                raise ValueError("Invalid forecast keys")
            for h, g in f.groupby(hcol):
                if sorted(g[pid].unique()) != provinces or len(g) != 20*g.date.nunique():
                    raise ValueError("Missing province or date")
                scope.append(dict(partition=part,task=task,horizon=h,rows=len(g),
                                  first_origin=g.date.min(),last_origin=g.date.max(),last_target=g.target_date.max()))
        keys = [pid, "date", "target_date", hcol]
        aligned = r.loc[r[hcol].isin(cls_horizons), keys].sort_values(keys).reset_index(drop=True)
        if not aligned.equals(c[keys].sort_values(keys).reset_index(drop=True)):
            raise ValueError("Unmatched regression and classification keys")
        r["selected_model"] = r[pid].map(reg.winner)
        r[selected] = np.where(r.selected_model == reg_names[0], r[reg_names[0]], r[reg_names[1]])
        if multi:
            def class_ids(values):
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite reference")
                return 1 + np.searchsorted([15., 25., 37.5, 75.], values, side="left")
            paired = r[keys].copy()
            paired[threshold] = class_ids(r[selected])
            paired["expected_label"] = class_ids(r.target_pm25)
            paired["expected_baseline"] = class_ids(r[ref])
            c = c.merge(paired, on=keys, validate="one_to_one")
            if not (c.expected_label.eq(c.target_air_quality_class).all()
                    and c.expected_baseline.eq(c[ref]).all()):
                raise ValueError("Mismatched class targets or persistence")
        r["error"] = r[selected] - r.target_pm25
        result[f"evidence/{part}_selected_pairs.csv.gz"] = gzip.compress(r.to_csv(index=False).encode(),mtime=0)
        for province, g in r.groupby(pid):
            scores = {name:(g[name]-g.target_pm25).abs().groupby(g[hcol]).mean().mean()
                      for name in [*reg_names,selected]}
            if part == "validation":
                verify_pick(reg.loc[province], scores)
            local.append(dict(partition=part,province_id=province,validation_choice=reg.loc[province].winner,
                              **scores,mae_reduction=1-scores[selected]/scores[ref] if scores[ref] else None))
        for h, g in r.groupby(hcol):
            y = g.target_pm25.to_numpy()
            high = y > 37.5
            for name in [*reg_names,selected]:
                p = g[name].to_numpy()
                e = p-y
                rr.append(dict(partition=part,model=name,horizon=h,rows=len(g),mae=np.abs(e).mean(),
                               rmse=np.sqrt(np.mean(e**2)),r2=r2_score(y,p) if np.ptp(y) else None,
                               bias=e.mean(),high_count=high.sum(),
                               high_mae=np.abs(e[high]).mean() if high.any() else None,
                               high_bias=e[high].mean() if high.any() else None))
        methods = cls_names + ([threshold] if multi else [])
        nrows = len(cls_horizons)
        if graphs:
            fig, axes = plt.subplots(nrows,len(methods),figsize=(3.8*len(methods),3.5*nrows+.55),
                                     squeeze=False,layout="constrained")
            bars, bx = plt.subplots(nrows,3,figsize=(13,3*nrows+.8),squeeze=False,layout="constrained")
            fig.suptitle(prefix+"  |  Reference rows and predicted columns  ·  "+uid[:8])
        f1s = {name:[] for name in methods}
        for row, (h, block) in enumerate(c.groupby(hcol)):
            truth = block.target_air_quality_class.to_numpy()
            for j,name in enumerate(methods):
                pred = block[name].to_numpy()
                labels = [1,2,3,4,5]
                if not set(truth).union(pred).issubset(labels):
                    raise ValueError("Invalid class")
                matrix = confusion_matrix(truth,pred,labels=labels)
                pr,rc,f1,n = precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
                f1s[name].append(f1.mean())
                cc.append(dict(partition=part,horizon=h,model=name,selected=name==cls.winner,rows=len(block),
                               accuracy=np.mean(pred==truth),macro_precision=pr.mean(),macro_recall=rc.mean(),
                               macro_f1=f1.mean(),weighted_f1=np.average(f1,weights=n)))
                for i,k in enumerate(labels):
                    cm.append(dict(partition=part,horizon=h,model=name,reference=k,
                                   **{f"predicted_{q}":matrix[i,q-1] for q in labels}))
                    pc.append(dict(partition=part,horizon=h,model=name,label=k,support=n[i],tp=matrix[i,i],
                                   fp=matrix[:,i].sum()-matrix[i,i],fn=n[i]-matrix[i,i],
                                   precision=pr[i],recall=rc[i],f1=f1[i]))
                for k in [4,5]:
                    tp = int(((truth>=k)&(pred>=k)).sum())
                    fp = int(((truth<k)&(pred>=k)).sum())
                    fn = int(((truth>=k)&(pred<k)).sum())
                    events.append(dict(partition=part,horizon=h,model=name,at_least=k,tp=tp,fp=fp,fn=fn,
                                       precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None))
                if graphs:
                    ax = axes[row, j]
                    frac = matrix/np.maximum(n[:,None],1)
                    ax.imshow(frac,cmap="GnBu",vmin=0,vmax=1)
                    ax.set(xticks=range(5),yticks=range(5),xticklabels=labels,yticklabels=labels,title=f"D+{h}  ·  {name}")
                    for (a,b),count in np.ndenumerate(matrix):
                        ax.text(b,a,str(count),ha="center",va="center",color="white" if frac[a,b]>.58 else "#102C3A")
                    for i,(metric,values) in enumerate(zip(["Precision","Recall","F1"],[pr,rc,f1])):
                        bx[row,i].bar(np.array(labels)+(j-(len(methods)-1)/2)*.20,values,.19,label=name,color=colors[j])
                        bx[row,i].set(xticks=labels,ylim=(0,1.06),title=f"D+{h}  ·  {metric}",xlabel="Class")
        if part=="validation":
            verify_pick(cls,{m:np.mean(scores) for m,scores in f1s.items()},True)
        if graphs:
            handles, names = bx[0,0].get_legend_handles_labels()
            bars.legend(handles,names,ncol=len(methods),loc="outside upper center",title=prefix+"  ·  "+uid[:8])
            save(fig,part,"confusion")
            save(bars,part,"class_scores")
            sub = pd.DataFrame(rr).query("partition == @part")
            fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
            fig.suptitle(prefix+"  |  MAE by horizon  ·  "+uid[:8])
            for ax,metric,title in zip(axes, ["mae","high_mae"],["All rows","Reference PM2.5 > 37.5 µg/m³"]):
                for name,color in zip([selected,ref],colors):
                    v=sub[sub.model==name]
                    ax.plot(v.horizon,v[metric],"o-",label=name,color=color)
                ax.set(title=title,ylabel="MAE (µg/m³)",xlabel="Days ahead",xticks=range(1,8))
                ax.legend(fontsize=8)
            save(fig,part,"baseline_vs_selection")
            fig, axes = plt.subplots(2,2,figsize=(11,6),layout="constrained")
            fig.suptitle(prefix+"  |  Fixed province choices  ·  "+uid[:8])
            for i,h in enumerate([1,7]):
                g=r[r[hcol]==h]
                avg=g.groupby("target_date")[["target_pm25",selected]].mean()
                for col,color,title in zip(avg,colors,["Reference",selected]):
                    axes[i,0].plot(pd.to_datetime(avg.index),avg[col],lw=1.1,color=color,label=title)
                axes[i,0].set(title=f"D+{h} regional daily means",ylabel="PM2.5 (µg/m³)")
                axes[i,0].xaxis.set_major_formatter(DateFormatter("%b %y"))
                axes[i,0].locator_params(axis="y",nbins=5)
                axes[i,0].tick_params(axis="x",labelsize=8,rotation=30)
                axes[i,0].legend(fontsize=8)
                axes[i,1].hist(g.error,bins=80,color=colors[0])
                axes[i,1].axvline(0,color=colors[1])
                axes[i,1].set(title=f"D+{h} prediction minus reference",ylabel="Rows",xlabel="Error (µg/m³)")
            save(fig,part,"predictions_and_residuals")

    summary = pd.DataFrame(rr).groupby(["partition","model"],as_index=False,sort=False).agg(
        mean_mae=("mae","mean"),mean_high_mae=("high_mae","mean"),high_horizons=("high_mae","count"),
        mean_bias=("bias","mean"),mean_high_bias=("high_bias","mean"))
    for metric in ("mean_mae","mean_high_mae"):
        base=summary[summary.model==ref].set_index("partition")[metric]
        denom=summary.partition.map(base)
        summary[metric+"_reduction"]=1-summary[metric]/denom.where(denom>0)
    choices["margin_vs_runner_up"]=(choices.original_score-choices.challenger_score).abs()
    choices["tied"]=choices.original_score==choices.challenger_score
    choices["reason"]=np.where(choices.tied,"tie_keep_original",np.where(
        choices.task=="regression","lower_validation_mean_mae","higher_validation_macro_f1"))
    for key,rows in [("coverage",scope),("regression_by_horizon",rr),("equal_horizon_summary",summary),
                     ("pooled_classification",cc),("per_class",pc),("confusion_counts",cm),
                     ("threshold_detection",events),("fixed_selection_replay",local),("decision_trace",choices)]:
        csv(key,rows)

    def table(data):
        return pd.DataFrame(data).to_html(index=False,float_format=lambda v:f"{v:.4f}",na_rep="—",border=0)
    def change(value):
        if pd.isna(value):
            return "คำนวณไม่ได้เนื่องจากไม่มีตัวอย่างหรือ MAE ของวิธีอ้างอิงเป็นศูนย์"
        return ("ลดลง" if value>=0 else "เพิ่มขึ้น")+f" {abs(value):.2%}"
    hist=summary[(summary["partition"]=="historical_test") & (summary.model==selected)].iloc[0]
    means = pd.DataFrame(cc).groupby(["partition", "model"],as_index=False).agg(
        macro_f1=("macro_f1","mean"),accuracy=("accuracy","mean"),horizons=("horizon","count"))
    csv("classification_equal_horizon", means)
    hist_cls=means.query("partition == 'historical_test'").sort_values("macro_f1",ascending=False)
    hist_order=" · ".join(f"{escape(r.model)} {r.macro_f1:.4f}" for r in hist_cls.itertuples())
    title=escape(uid)
    report=f"""<!doctype html><html lang="th"><meta charset="utf-8"><title>Esanairligence · {title}</title>
    <style>body{{font:16px/1.65 system-ui,sans-serif;color:#173548;max-width:1180px;margin:3% auto;padding:1rem}}
    h1,h2{{color:#006862}}table{{border-collapse:collapse;font-size:14px;width:100%}}
    td,th{{text-align:right;padding:.35rem}}th{{background:#173548;color:white}}
    tr:nth-child(even){{background:#eaf4f3}}section{{overflow:auto}}tr{{break-inside:avoid}}
    @media print{{@page{{size:A4 landscape}} table{{font-size:10px}} section{{overflow:visible}}}}</style>
    <h1>Esanairligence · ผลประเมินแบบจำลอง PM2.5</h1>Run ID {title}
    <p>คัดเลือก XGBoost {int((reg.winner==reg_names[1]).sum())} จังหวัด และ {escape(reg_names[0])}
    {int((reg.winner==reg_names[0]).sum())} จังหวัด ตัวจำแนก {scope_label} ที่ได้คะแนนสูงสุดระหว่างสองโมเดลคือ {escape(cls.winner)}</p>
    <p>จัดอันดับด้วย Validation เท่านั้น กรณีคะแนนเท่ากันคงโมเดลเดิม ผล Historical Test เคยผ่านการตรวจดูแล้ว
    ใช้บรรยายผลย้อนหลังและตรวจเกณฑ์ที่กำหนดไว้ล่วงหน้า ข้อมูลอ้างอิงจาก Open-Meteo/CAMS
    ยังไม่มีผลตรวจยืนยันอิสระจากสถานีภาคพื้นดิน</p>
    <h2>การพยากรณ์ค่าฝุ่น D+1 ถึง D+7</h2>
    <p><strong>ช่วงย้อนหลัง เมื่อเทียบกับ Persistence ค่า MAE ของโมเดลที่เลือกไว้{change(hist.mean_mae_reduction)}
    เมื่อจำกัดเฉพาะค่าฝุ่นสูง ค่า MAE {change(hist.mean_high_mae_reduction)} จาก {int(hist.high_horizons)} ระยะที่มีตัวอย่าง</strong></p>
    <p>คำนวณ MAE รายระยะแล้วเฉลี่ยโดยให้น้ำหนักเท่ากัน หน่วย µg/m³
    แถว Validation selection ใช้รายชื่อที่เลือกไว้ล่วงหน้าทั้งสองช่วง ทั้งสองโมเดลปรับน้ำหนักส่วนแก้ไขด้วย Validation
    คอลัมน์ reduction แสดงสัดส่วนที่ลดลงจาก Persistence คูณ 100 เพื่อแปลงเป็นร้อยละ
    high หมายถึงค่าอ้างอิงมากกว่า 37.5 µg/m³ ค่า bias ติดลบหมายถึงทำนายต่ำไปโดยเฉลี่ย</p>
    <section>{table(summary)}</section><h2>การจำแนกระดับคุณภาพอากาศ {scope_label}</h2>
    <p><strong>Macro F1 ช่วงย้อนหลังเรียงจากมากไปน้อย · {hist_order}</strong></p>
    <p>เลือกจาก Macro F1 รวมทุกจังหวัดโดยให้น้ำหนักแต่ละระยะเท่ากัน เฉลี่ยครบ 5 ระดับ ให้คะแนนศูนย์เมื่อหารด้วยศูนย์
    ดูจำนวนจริงและจำนวนที่จำแนกผิดใน per_class.csv และ confusion_counts.csv
    ส่วน threshold_detection.csv รวมทุกระดับตั้งแต่เกณฑ์ที่ระบุขึ้นไป</p>
    <section>{table(means)}</section><h3>ผลแยกตามระยะพยากรณ์</h3><section>{table(cc)}</section><h2>ความผิดพลาดในระดับ 4 และ 5</h2>
    <p>นับแยกระดับ TP คือทายถูก FP คือทายเกินเข้ามา และ FN คือพลาดไปเป็นระดับอื่น</p>
    <section>{table([q for q in pc if q['label']>=4])}</section>
    <h2>หลักฐานการตัดสินใจจาก Validation</h2>
    <p>คะแนน Regression ยิ่งต่ำยิ่งดี ส่วน Classification ยิ่งสูงยิ่งดี Persistence เป็นวิธีอ้างอิง
    ผลคัดเลือกยังต้องผ่านการตรวจสิทธิ์ การอนุมัติ และการทดสอบระบบก่อนเปิดใช้จริง</p>
    <section>{table(choices[['province_id','original','original_score','challenger','challenger_score','persistence','winner','margin_vs_runner_up','beats_persistence']])}</section>
    <h2>ความพร้อม ณ เวลาประเมิน</h2>
    <p>runtime_supported อ้างอิงสถานะที่บันทึกในรอบนี้ ค่าจริงหมายถึงระบบรองรับรูปแบบไฟล์
    ต้องตรวจสอบสิทธิ์และใบยืนยันการเปิดใช้แยกต่างหาก</p>
    <section>{table(choices[[x for x in ['task','province_id','winner','registry_model','runtime_supported','release_profile_allowed'] if x in choices]])}</section>
    <h2>ช่วงเวลาและจำนวนตัวอย่าง</h2><section>{table(scope)}</section>
    <h2>ตัวเลขที่ใช้เขียนรายงาน</h2>
    <p>สำหรับ Regression ใช้ equal_horizon_summary.csv และ regression_by_horizon.csv ตรวจสอบรายจังหวัดที่ fixed_selection_replay.csv
    สำหรับ Classification ใช้ pooled_classification.csv และ per_class.csv ดูส่วนต่างคะแนนตอนคัดเลือกที่ decision_trace.csv</p>
    <p>ดูพารามิเตอร์จริงและผลการปรับค่าจากไฟล์ parameters และ tuning.csv ในโฟลเดอร์หลัก
    กราฟที่เปิดสร้างจะอยู่ใน figures แยกช่วงและตัวชี้วัด</p></html>"""
    result["SUMMARY_TH.html"] = report.encode()
    return result


def rebuild_archive(source, destination):
    """Reissue a verified v1 report without inventing v2 deployment evidence."""
    from hashlib import sha256
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED

    def digest(blob):
        return sha256(blob).hexdigest()

    with ZipFile(source) as z:
        manifest = json.loads(z.read("manifest.json"))
        expected = manifest["sha256"]
        if (len(z.namelist()) != len(expected)+1 or z.testzip()
                or set(z.namelist()) != set(expected) | {"manifest.json"}):
            raise ValueError("Incomplete source archive")
        data = {key:z.read(key) for key in expected}
    if not all(digest(data[key]) == value for key,value in expected.items()):
        raise ValueError("Source file integrity failure")
    if (manifest["run_id"] != json.loads(data["configuration.json"])["run_id"]
            or "SUMMARY_TH.html" in data):
        raise ValueError("Expected a matching v1 archive")
    data.update(build_evidence(data))
    data["source_manifest.json"] = json.dumps(manifest,indent=2).encode()
    data["evidence/replay_scope.txt"] = (
        "Recomputed from the v1 paired files. The original runtime_supported flags are historical. "
        "The source lacks model files, runtime parity traces, per-row probabilities and release receipts. "
        "A fresh v2 preview is required for those checks. This archive cannot authorize a release."
    ).encode()
    data["manifest.json"] = json.dumps(dict(
        schema="unified-evaluation-v2-replay",run_id=manifest["run_id"],
        source_sha256=digest(Path(source).read_bytes()),charts=sum(k.endswith(".png") for k in data),
        sha256={k:digest(v) for k,v in data.items()}), indent=2).encode()
    with ZipFile(destination,"x",compression=ZIP_DEFLATED) as out:
        for name,blob in data.items():
            out.writestr(name,blob)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    rebuild_archive(args.source, args.destination)
