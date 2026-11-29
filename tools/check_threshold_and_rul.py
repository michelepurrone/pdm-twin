# Threshold sensitivity (Section 3.5) and RUL validation (Section 3.6.2) on the detection test run.
# Run from the repository root: python -I tools/check_threshold_and_rul.py
import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from pdmtwin.dataset import INPUTS, build, normal_mask, failure_cycles
from pdmtwin.models import Pipeline, ZScoreDetector
from pdmtwin.evaluate import event_metrics
from pdmtwin.prescriptive import RulModel
train, test = build('data/train'), build('data/test')
normal=train[normal_mask(train)]
tf=failure_cycles(test)
y=(tf.ttf/60<=72).to_numpy()
rows=[]
pipe=Pipeline(ZScoreDetector(), INPUTS, smooth_window=6).fit(normal)
s=pipe.score(tf); s=np.where(np.isnan(s), np.nanmin(s), s)
# validation scores to recompute thresholds
cut=normal.t.quantile(0.75); val=normal[normal.t>cut]; vs=pipe.score(val)
for q in [0.98,0.99,0.995,0.998,0.999,1.0]:
    thr=float(np.nanquantile(vs,q))
    a=s>thr
    m=event_metrics(tf,a,72,168,60,10/60)
    from sklearn.metrics import precision_score,recall_score,f1_score
    m.update(q=q,thr=thr,precision=precision_score(y,a),recall=recall_score(y,a),f1=f1_score(y,a))
    rows.append(m)
r=pd.DataFrame(rows); pd.set_option('display.width',250)
print(r.round(3).to_string())
r.to_csv('/tmp/thr_sens.csv',index=False)
# ---- RUL validation on the independent test run
hist=failure_cycles(train); rul=RulModel().fit(hist, pipe.score(hist))
tf2=tf.assign(s=pipe.score(tf))
tf2=tf2[tf2.s>pipe.threshold]   # windows in alarm: where decisions are taken
out=[]
for _,w in tf2.iterrows():
    ls,ttf=rul.data[w.machine]
    idx=np.argsort(np.abs(ls-np.log(w.s)))[:rul.k]; v=ttf[idx]/60
    out.append((w.machine,w.cycle,w.ttf/60,np.median(v),np.quantile(v,.1),np.quantile(v,.9),np.mean(v<=24),np.mean(v<=48)))
o=pd.DataFrame(out,columns=['m','cycle','true','med','p10','p90','pfail24','pfail48'])
o['err']=o.med-o.true
print('windows',len(o),'MAE h',o.err.abs().mean().round(1),'median abs err',o.err.abs().median().round(1),'bias',o.err.mean().round(1))
print('coverage 10-90',((o.true>=o.p10)&(o.true<=o.p90)).mean().round(3))
o['bin']=pd.cut(o.true,[0,24,72,168,1e9],labels=['<24','24-72','72-168','>168'])
print(o.groupby('bin').agg(n=('err','size'),mae=('err',lambda e:e.abs().mean()),bias=('err','mean'),
   cov=('true',lambda t: ((t>=o.loc[t.index,'p10'])&(t<=o.loc[t.index,'p90'])).mean())).round(2))
# calibration of P(fail within 24h / 48h)
for h,c in [(24,'pfail24'),(48,'pfail48')]:
    o['b']=pd.cut(o[c],[-.01,.1,.3,.5,.7,1.0])
    print(h, o.groupby('b').apply(lambda g: pd.Series({'n':len(g),'pred':g[c].mean(),'obs':(g.true<=h).mean()})).round(2).to_string())
o.to_csv('/tmp/rul_val.csv',index=False)
