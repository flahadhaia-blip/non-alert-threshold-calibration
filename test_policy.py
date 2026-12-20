import math
from pathlib import Path
import numpy as np
import pytest
from policy import replay
from evaluate import confusion, episodes, day_deletion
from simulator import draws,run,summary


def test_atoms():
    x=np.tile([1.]*49+[2.],100)
    p=replay(x,1.5)
    assert (p["threshold"][123:]==math.nextafter(1.,math.inf)).all()
    assert p["alert"].mean()==.02
    assert p["tied_before"]==4900-120


def test_warmup():
    x=[.3]*119+[1.,.4,1.]
    p=replay(x,1.)
    assert (p["threshold"][:121]==1).all()
    assert p["threshold"][121]==math.nextafter(.3,math.inf)
    assert p["occupancy"][119]==119 and p["occupancy"][120]==120
    assert p["terminal"]==p["threshold"][121]


@pytest.mark.parametrize("seed",[0,1,2])
def test_monotone(seed):
    x=np.round(draws(seed,5000),2)
    p=replay(x,.85)
    assert (np.diff(p["threshold"])<=0).all()
    assert p["alert"][x>=.85].all()
    assert not (p["admitted"]&p["alert"]).any()


@pytest.mark.parametrize("mode",["pb","all","oracle","static"])
def test_slow_reference(mode):
    x=np.round(draws(4,300),1)
    mask=np.arange(len(x))%3==0
    p=replay(x,.73,17,.19,4,mode,mask)
    h=.73
    queue=[]
    for i,s in enumerate(x):
        assert p["threshold"][i]==h
        if {"pb":s<h,"oracle":mask[i],"all":True,"static":False}[mode]:
            queue=(queue+[i])[-17:]
            if len(queue)>=4:
                h=math.nextafter(sorted(x[queue],reverse=True)[max(1,int(len(queue)*.19))-1],math.inf)
        assert p["age"][i]==(i-queue[0] if queue else -1)
    assert p["terminal"]==h


def test_inputs():
    with pytest.raises(ValueError):
        replay([1.],.5,policy="oracle")
    with pytest.raises(ValueError):
        replay([np.nan],.5)


def test_groups():
    a=[1,0,0,0,0,0,1,1]
    assert episodes(a,5)==[(0,7,3)]
    assert episodes(a,4)==episodes(a,0)==[(0,0,1),(6,7,2)]
    assert episodes([],5)==[]


def test_deletion():
    assert confusion([1,0],[0,0])["recall"] is None
    result=day_deletion([0,0,1,0],[1,0,1,1],[1,0,0,1],[1,1,2,2])
    assert [r["recall_pp"] for r in result]==[100.,100.]
    assert all(r["fpr_pp"]==0 for r in result)


def test_stationary():
    r=run(100000)
    assert len(r)==4 and len({i["stream_sha256"] for i in r})==1
    assert all(i["increases"]==0 for i in r)
    assert r[2]["false_alerts"]==22466
    assert len(summary(r+run(100001))[0])==4


def test_schema():
    features=Path(__file__).with_name("features_134.txt").read_text().splitlines()
    assert len(features)==len(set(features))==134

