"""Regenerate stationary Tables S6/S7 from the published start quantiles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np
from policy import replay, age_summary

STARTS = dict(calibrated_2pct=.98, IF_like=.9947185176442818,
              AE_like=.5198571934379795, PCA_historical_reference=.5307152130296235)


def draws(seed, ticks=34560):
    return np.random.Generator(np.random.PCG64(seed)).random(ticks, dtype=np.float64)


def run(seed):
    x = draws(seed)
    digest = hashlib.sha256(x.astype("<f8",copy=False).tobytes()).hexdigest()
    out = []
    for name, q in STARTS.items():
        path = replay(x, q)
        h = path["threshold"]
        step = np.diff(h)
        out.append(dict(condition=name, seed=seed, q0=q, stream_sha256=digest,
                        false_alerts=int(path["alert"].sum()), fpr_pct=100*float(path["alert"].mean()),
                        drops=int((step < 0).sum()), increases=int((step > 0).sum()),
                        last_empirical_quantile=float((x < h[-1]).mean()),
                        admitted_pct=100*float(path["admitted"].mean()),
                        full_pct=100*float(path["full"].mean()), **age_summary(path)))
    return out


def export(root, name, rows):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    (root/(name+".json")).write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n",encoding="utf8")
    with (root/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    s6, s7 = [], []
    for name,q in STARTS.items():
        group = [r for r in rows if r["condition"] == name]
        rates = np.array([r["fpr_pct"] for r in group])
        mean,sd = float(rates.mean()),float(rates.std(ddof=1))
        se = sd / len(group)**.5
        half = NormalDist().inv_cdf(.975)*se
        lo,hi = np.quantile(rates,[.025,.975],method="linear")
        s6.append(dict(condition=name,q0=q,streams=len(group),mean_pct=mean,sd_pp=sd,se_pp=se,
                       mc_low=mean-half,mc_high=mean+half,p025=float(lo),p975=float(hi),
                       minimum=float(rates.min()),maximum=float(rates.max())))
        s7.append(dict(condition=name, **{k:float(np.mean([r[k] for r in group])) for k in
                       ("drops","last_empirical_quantile","admitted_pct","full_pct",
                        "age_mean","age_median","age_max")},
                       total_increases=sum(r["increases"] for r in group)))
    return s6,s7


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--streams",type=int,default=512)
    ap.add_argument("--out",default="results")
    a=ap.parse_args()
    if a.streams < 2:
        ap.error("Use at least two streams")
    with ProcessPoolExecutor(a.workers) as pool:
        results=[r for g in pool.map(run,range(100000,100000+a.streams),chunksize=4) for r in g]
    export(a.out,"stationary",results)
    for name,table in zip(("S6","S7"),summary(results)):
        export(a.out,name,table)
        print(name,table[0])


if __name__=="__main__":
    main()

