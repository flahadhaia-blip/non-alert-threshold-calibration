"""Evaluate binary alert paths on a one-minute grid without reinitializing at midnight."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from policy import replay, IF_START, AE_START, age_summary

GAPS=(0,1,3,5,10,15)


def confusion(alert, target):
    a,y=np.asarray(alert,bool),np.asarray(target,bool)
    if a.shape!=y.shape or a.ndim!=1:
        raise ValueError("Paths must be aligned vectors")
    tp,fp,tn,fn=[int(np.count_nonzero(x)) for x in (a&y,a&~y,~a&~y,~a&y)]
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,alerts=tp+fp,
                fpr=fp/(fp+tn) if fp+tn else None,recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None,
                alert_fraction=(tp+fp)/len(a) if len(a) else None)


def episodes(alert,gap=0):
    """Return inclusive first/last alert indices and flagged minutes per group."""
    if not isinstance(gap,int) or gap<0:
        raise ValueError("Nonnegative integer gap required")
    ix=np.flatnonzero(alert)
    if not ix.size:
        return []
    splits=np.flatnonzero(np.diff(ix)>gap+1)+1
    return [(int(v[0]),int(v[-1]),len(v)) for v in np.split(ix,splits)]


def day_deletion(static,pb,target,day):
    day=np.asarray(day)
    target=np.asarray(target,bool)
    if any(np.shape(v)!=day.shape for v in (static,pb,target)):
        raise ValueError("Day labels must match paths")
    output=[]
    for omit in np.unique(day):
        keep=day!=omit
        a,b=[confusion(np.asarray(v)[keep],target[keep]) for v in (static,pb)]
        active=bool(np.any(target[~keep]))
        row=dict(omit=str(omit),active=active,added_fp=b["fp"]-a["fp"],
                 added_tp=b["tp"]-a["tp"],added_alerts=b["alerts"]-a["alerts"])
        for k in ("fpr","recall"):
            row[k+"_pp"]=None if a[k] is None or (k=="recall" and not active) else 100*(b[k]-a[k])
        output.append(row)
    return output


def evaluate(x,target,days,initial):
    results={}
    paths={}
    for arm in ("static","pb","all","oracle"):
        p=replay(x,initial,policy=arm,negative=~np.asarray(target,bool))
        a=p["alert"]
        paths[arm]=a
        results[arm]=dict(**confusion(a,target),**age_summary(p),
                          grouped_counts={g:len(episodes(a,g)) for g in GAPS})
    results["day_deletion"]=day_deletion(paths["static"],paths["pb"],target,days)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    parser.add_argument("--scorer",choices=["IF","AE"],required=True)
    parser.add_argument("--out",type=Path,default=Path("evaluation.json"))
    args=parser.parse_args()
    with args.csv.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    times=np.asarray([r["timestamp"] for r in rows],dtype="datetime64[s]")
    if not len(rows) or not np.all(np.diff(times)==np.timedelta64(60,"s")):
        parser.error("Require continuous minute timestamps")
    if any(r["target"] not in ("0","1") for r in rows):
        parser.error("Target must be 0 or 1")
    results=evaluate([float(r["score"]) for r in rows],[int(r["target"]) for r in rows],
                     times.astype("datetime64[D]"),IF_START if args.scorer=="IF" else AE_START)
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")

