# Данные для локального сравнения и независимого учебного запуска.

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
CATS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
FEATURES = CATS + ["log_amount", "n7", "mean7", "age7"]


def digest(b):
    return hashlib.sha256(b).hexdigest()[:12]


def probability(z, cfg):
    a, b = cfg["cal"]["B"]
    return 1 / (1 + math.exp(-max(-30, min(30, a*z+b))))


def decision(p, amount, cut):
    return .75 * amount * p / max(1-p, 1e-12) > cut


def rule(x, cfg):
    p = cfg["rates"].get(x["cats"][0], cfg["prior"])
    return decision(p, x["amount"], cfg["cut"]["rule"])


def features(x, history):
    times, amounts = history
    t = x["t"]
    i, j = times.searchsorted([t - 7*DAY, t])
    mean = float(amounts[i:j].mean()) if i < j else None
    age = (t - int(times[j-1])) / DAY if i < j else None
    return [*x["cats"], math.log1p(x["amount"]), int(j-i), mean, age]


def predict(row, tree, cfg):
    values = [np.nan if v is None else v for v in row]
    raw = tree.predict(values, prediction_type="RawFormulaVal", thread_count=1)
    return probability(float(raw), cfg)


def demo():
    # Только для проверки протокола и воспроизведения сбоев
    r = np.random.default_rng(42)
    n = 6000
    df = pd.DataFrame({c:r.choice(["a","b","c"], n) for c in CATS})
    df["t"] = np.arange(n)*60
    df["g"] = r.integers(0, 300, n)
    df["amount"] = r.lognormal(4, 1, n)
    df["y"] = (r.random(n) < .02 + .3*(df.amount>180) + .08*(df.ProductCD=="a")).astype(int)
    return df


def load(demo_mode=False):
    if demo_mode:
        df = demo()
        ref = df.loc[3000:,["t","g","amount","y"]].copy()
        ref["start"] = 153
        ref["fp"] = 6.
    else:
        path = ROOT / "data/ieee-46858.parquet"
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == "c313ad335223589693e26d5808267ed6ff03d871be5d9bb63deb3b847fa4b891"
        df = pd.read_parquet(path, columns=["TransactionDT","TransactionAmt","card1","addr1",*CATS])
        df["t"] = df.TransactionDT.astype(int)
        df["amount"] = df.TransactionAmt
        df["g"] = df.groupby(["card1","addr1"], sort=True, dropna=False).ngroup()
        for c in CATS:
            df[c] = df[c].astype("string").fillna("нет данных").astype(str)
        ref = pd.read_parquet(ROOT/"results/local.parquet").query("part=='control'").copy()
        assert len(ref)==17051 and df.loc[ref.index,"g"].eq(ref.g).all()

    # Клиенты учебного стенда получают непересекающиеся группы.
    history = {}
    part = df[df.g.isin(ref.g.unique())].sort_values("t")
    for g, block in part.groupby("g"):
        history[int(g)%2, int(g)] = (block.t.to_numpy(),block.amount.to_numpy())
    rows = {}
    for idx, values in zip(ref.index, df.loc[ref.index,["t","g","amount",*CATS]].itertuples(index=False,name=None)):
        t,g,a,*cats = values
        rows[int(idx)] = dict(t=int(t),g=int(g),amount=float(a),cats=cats)

    trees, cfg, versions = {}, {}, {}
    for start in sorted(map(int, ref.start.unique())):
        if demo_mode:
            tr = df.iloc[:3000].copy()
            tr["log_amount"] = np.log1p(tr.amount)
            tr["n7"] = tr.groupby("g").cumcount()
            tr["mean7"] = tr.groupby("g").amount.transform(lambda v:v.expanding().mean().shift())
            tr["age7"] = tr.groupby("g").t.diff()/DAY
            model = CatBoostClassifier(iterations=40,depth=4,cat_features=CATS,thread_count=1,
                                       random_seed=42,verbose=False,allow_writing_files=False)
            trees[start] = model.fit(tr[FEATURES],tr.y)
            cfg[start] = dict(prior=tr.y.mean(), rates=tr.groupby("ProductCD").y.mean().to_dict(),
                              cal={"B":[1.,0.]},cut={"B":15., "rule":17.})
            weight = "demo-42"
        else:
            folder = ROOT/"models"
            path = folder/f"B{start}.cbm"
            trees[start] = CatBoostClassifier().load_model(str(path))
            weight = digest(path.read_bytes())
            saved = json.loads((folder/f"A{start}.json").read_text(encoding="utf-8"))
            cfg[start] = {k:saved[k] for k in ["rates","prior","cal","cut"]}
        versions[start] = dict(weights=weight, config=digest(json.dumps(cfg[start]).encode()),
                               thresholds=cfg[start]["cut"], features="history-7d-v1", request="score-v1")
    return rows, history, trees, cfg, ref, versions
