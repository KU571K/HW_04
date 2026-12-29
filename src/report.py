# Расчёт показателей по журналу отдельных попыток.

import numpy as np
import pandas as pd


def read_log(root):
    parts = [pd.read_csv(root/(name+".csv.gz")) for name in ("load","neighbor","fault")]
    df = pd.concat(parts,ignore_index=True)
    assert not df.duplicated(["run","tenant","task","attempt"]).any()
    assert df.code.nunique()==1
    df["ms"] = df.end-df.sent
    df["lag"] = df.sent-df.plan
    df["wait"] = df.start-df.received
    assert (df.wait>=0).all() and (df.ms>=0).all()
    # Все ответы дочитываются. Для SLO учитывается состояние на момент закрытия окна.
    df["ok"] = df.status.eq(200) & df.end.le(df.stop)
    df["in_time"] = df.ok & df.ms.le(10)
    df["model"] = df.in_time & df.path.eq("model")
    df["backup"] = df.in_time & df.path.eq("rule")
    df["late"] = df.ok & ~df.in_time
    df["absent"] = ~df.ok
    assert df[["model","backup","late","absent"]].sum(axis=1).eq(1).all()
    return df


def summary(block):
    # В нагрузочной части повторы запрещены. Тест потери подтверждения хранится отдельно.
    n = block.task.nunique()
    expected = int(block.planned.iloc[0])
    seconds = float(block.seconds.iloc[0])
    assert n==expected==len(block)
    main,backup,late,none = block[["model","backup","late","absent"]].sum()
    assert main+backup+late+none==n
    q = block.loc[block.ok,"ms"].quantile([.50,.95,.99])
    return dict(seconds=seconds,planned=expected,n=n,attempts=len(block),rps=n/seconds,
                end_send=block.sent.max()/1000,lag95=block.lag.quantile(.95),lag_max=block.lag.max(),
                primary=main,backup=backup,late=late,none=none,errors=(block.status!=200).sum(),
                remain=(block.start>block.stop).sum(),unfinished=(block.done>block.stop).sum(),
                completed=n-none,p50=q[.50],p95=q[.95],p99=q[.99],absent_pct=100*none/n,
                timely=100*(main+backup)/n,main_pct=100*main/n,main_rps=main/seconds,
                good_rps=(main+backup)/seconds,wrong=block.error.sum(),loss=block.harm.sum(),
                calls=block.calls.sum(),reads=block.reads.sum())


def waiting(block):
    # Очередь состоит из принятых задач, к которым обработчик ещё не приступил.
    events = pd.concat([pd.Series(1,index=block.received),pd.Series(-1,index=block.start)])
    return events.groupby(level=0).sum().cumsum()


def per_run(events):
    return pd.DataFrame({name:summary(x) for name,x in events.groupby("run",sort=False)}).T
