"""Probe of proposed functional dependencies in the hold-out setting: compares
a group-level test and a mode-based row-level test (exploratory; the final
VERDICT test in src/verdict.py uses the first-seen value, see the paper). Writes /tmp/fd_probe2.csv."""
import sys, numpy as np, pandas as pd, warnings
sys.path.insert(0, __import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__file__), '..'))); warnings.filterwarnings('ignore')
from scipy.stats import binom
from experiments.population_holdout_benchmark import load, DATASETS, holdout_valid, HOLDOUT_CAP
from src.profiler import profile_dataframe
from src.rule_generator import generate_rules
rows=[]
for name in DATASETS:
    full=load(name)
    for n in [30,50,75,100,200,500]:
        for seed in range(4):
            rng=np.random.default_rng(10_000*seed+n); idx=rng.permutation(len(full))
            s=full.iloc[idx[:n]].reset_index(drop=True); h=full.iloc[idx[n:n+HOLDOUT_CAP]].reset_index(drop=True)
            for r in generate_rules(s, profile_dataframe(s)):
                if r['rule_type']!='functional_dependency': continue
                a,b=r['columns'][0],r['columns'][1]
                sub=s[[a,b]].dropna()
                g=sub.groupby(a)[b]
                sizes=g.size(); nun=g.nunique(); mode=g.agg(lambda x:x.value_counts().iloc[0])
                ns=sizes>=2
                gn=int(ns.sum()); gk=int(((nun<=1)&ns).sum())
                Nc=int((sizes[ns]-1).sum()); K=int((mode[ns]-1).sum())
                p_group = binom.sf(gk-1, gn, 0.9) if gn>0 else 1.0
                p_row = binom.sf(K-1, Nc, 0.95) if Nc>0 else 1.0
                rows.append(dict(ds=name,n=n,valid=holdout_valid(r,h),p_group=p_group,p_row=p_row,gn=gn,Nc=Nc))
d=pd.DataFrame(rows); d.to_csv('/tmp/fd_probe2.csv',index=False)
for col in ['p_group','p_row']:
    acc=d[col]<0.05
    print(col,'accepted',acc.sum(),'invalid among accepted %.3f'%(1-d[acc].valid.mean()),'valid kept',(acc&d.valid).sum(),'of',d.valid.sum())
print('all candidates invalid share %.3f'%(1-d.valid.mean()), len(d))
acc=d.p_row<0.05; print(d[acc].groupby('n').valid.agg(['mean','size']))
