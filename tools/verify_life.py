"""Monte Carlo check of the degradation model (Section 3.2.6 of the thesis).

Run from the project folder:  python tools/verify_life.py
Simulates 1,000 units of each machine to failure and prints the configured mean life,
the simulated mean life, the half-width of its 95% confidence interval and the CV.
"""
import sys, numpy as np, yaml
sys.path.insert(0,'src')
from pdmtwin.degradation import GammaDegradation
cfg=yaml.safe_load(open('config/line.yaml'))
rng=np.random.default_rng(123); N=1000
for m in cfg['machines']:
    lives=[]
    for _ in range(N):
        d=GammaDegradation(m['mean_life'],0.35,0.10,rng); t=0.0
        while not d.failed:
            load=rng.uniform(0.8,1.2); rem=max(0.3*m['cycle_time'],rng.normal(m['cycle_time'],0.1*m['cycle_time']))
            while rem>0 and not d.failed:
                s=min(1.0,rem); d.step(s,load); t+=s; rem-=s
        lives.append(t)
    l=np.array(lives); se=l.std(ddof=1)/np.sqrt(N)
    print(m['id'],m['mean_life'],round(l.mean()),round(1.96*se),round(l.std(ddof=1)/l.mean(),3))
