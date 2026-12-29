# Сверка с HW_3. В отчёт попадают агрегаты, без строк исходного датасета.

import json
import numpy as np
import pandas as pd

from inputs import DAY, ROOT, load, features, rule, predict, decision


def baseline(dataset, out):
    rows, history, trees, cfg, x, versions = dataset
    loss = np.where(x.y, x.amount*.75, x.fp)*100
    a = (x.rule!=x.y)*loss
    b = (x.B!=x.y)*loss
    assert np.isclose((a-b).mean()*85430-55000,2228469.87,atol=.01,rtol=0)
    # Как в HW_3, на каждом повторе обе стратегии получают одни и те же группы.
    groups = (a-b).groupby(x.g).agg(["sum","size"]).to_numpy()
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(20):
        ix = rng.integers(len(groups),size=(250,len(groups)))
        boot.extend(groups[ix,0].sum(axis=1)/groups[ix,1].sum(axis=1))
    low,high = np.quantile(boot,[.025,.975])
    t = pd.read_parquet(ROOT/"data/ieee-46858.parquet",columns=["TransactionDT"]).TransactionDT.astype(int)
    t = t[t.between(153*DAY,183*DAY-1)]
    freq = t.value_counts()
    assert len(t)==85430 and freq.max()==3
    stats = dict(N=len(t),control=len(x),groups=len(groups),positive=int(x.y.sum()),
                 seconds={int(k):int(v) for k,v in freq.value_counts().items()},
                 max_minute=int((t//60).value_counts().max()),busy_10m=int((t//600).value_counts().max()),
                 rule=a.mean(),model=b.mean(),
                 fpr_rule=x.loc[x.y==0,"rule"].mean(),fpr_model=x.loc[x.y==0,"B"].mean(),
                 low=low,high=high,versions=versions)
    (out/"baseline.json").write_text(json.dumps(stats,indent=2))
    print("Контроль",len(x),"средние потери",a.mean(),b.mean(),"интервал",low,high)

    # Старая и новая реализации сравниваются также по всем пороговым решениям.
    p = []
    for idx, s in x.start.items():
        r = rows[idx]
        v = features(r,history[r["g"]%2,r["g"]])
        p.append(predict(v,trees[s],cfg[s]))
    assert np.allclose(p,x.p_B,rtol=0,atol=1e-10)
    assert all(decision(q,rows[i]["amount"],cfg[s]["cut"]["B"])==flag
               and rule(rows[i],cfg[s])==old for q,i,s,flag,old in zip(p,x.index,x.start,x.B,x.rule))
    print("Совпали все решения",len(p))


if __name__=="__main__":
    path = ROOT/"results"
    path.mkdir(exist_ok=True)
    baseline(load(),path)
