import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from client import serve, connect, send, ledger, book, now, post
from inputs import ROOT, DAY, load, features, predict, decision, rule


def check(dataset, folder, out, demo):
    rows,h,models,cfg,ref,_ = dataset
    idx = list(rows)
    versions = ref.start.to_dict()
    def owner(i):
        return rows[i]["g"]%2
    i = next(k for k in idx if owner(k)==0)
    j = next(k for k in idx if owner(k)==1 and (demo or ref.loc[k,"B"]!=ref.loc[i,"B"]))
    assert rows[i]["amount"]!=rows[j]["amount"]
    s = versions[i]
    trace = []
    def task(label,t,key,x=None,v=s,mode="/score"):
        if label.startswith("copy"):
            with closing(connect(ep)) as conn:
                post(conn,ep,t,{},"/ping")
                barrier.wait(timeout=10)
                reply = send(conn,ep,t,key,v,x,mode)
        else:
            reply = send(main,ep,t,key,v,x,mode)
        trace.append(dict(step=label,client=t,key=key,version=v,status=reply["status"],
                          source=reply.get("source","-"),reason=reply["reason"],calls=reply.get("calls",0),
                          decline=reply.get("decline"),ms=reply["end"]-reply["sent"],
                          receive=reply["received"]-reply["sent"],start=reply["start"]-reply["sent"],
                          done=reply["done"]-reply["sent"],attempt_rub=0))
        return reply

    from contextlib import closing
    with serve(folder,demo) as (ep,started):
        main = connect(ep)
        first = task("cold",0,"cold",rows[i])
        cold = dict(startup_ms=first["sent"]-started,first_ms=first["end"]-first["sent"],
                    total_ms=first["end"]-started)
        for k in range(5):
            task("warm",0,f"w{k}",rows[i])

        if not demo:
            x = ref
            margin = abs(.75*x.amount*x.p_B/(1-x.p_B) - x.start.map({k:v["cut"]["B"] for k,v in cfg.items()}))
            frozen = pd.read_parquet(ROOT/"results/http.parquet").query("trees==200").set_index("id")
            checks = []
            for name,k in [("border",margin.idxmin()),("accept",x[~x.B].index[0]),("decline",x[x.B].index[0])]:
                raw = rows[k]
                t = raw["t"]
                times, amounts = h[owner(k),raw["g"]]
                mask = (times>=t-7*DAY)&(times<t)
                n = int(mask.sum())
                previous = [*raw["cats"],np.log1p(raw["amount"]),n,
                            amounts[mask].mean() if n else None,(t-times[mask].max())/DAY if n else None]
                res = task(name,owner(k),name,raw,versions[k],"/compare")
                actual = res["fields"]
                assert actual is not None, trace[-1]
                assert actual[:5]==previous[:5] and np.allclose(np.array(actual[5:],float),np.array(previous[5:],float),equal_nan=True)
                old = frozen.loc[k]
                assert abs(old.p-res["p"])<1e-10 and old.decision==res["decline"]
                checks.append(dict(case=name,version=versions[k],fields_equal=True,p_old=old.p,p_new=res["p"],
                                   old=int(old.decision),new=int(res["decline"]),margin=float(margin[k])))
            pd.DataFrame(checks).to_csv(out/"comparison.csv",index=False)

        a = task("first",0,"17",rows[i])
        assert task("other_before",1,"17")["status"]==404
        b = task("other",1,"17",rows[j],versions[j])
        for k,r in [(i,a),(j,b)]:
            v = versions[k]
            p = predict(features(rows[k],h[owner(k),rows[k]["g"]]),models[v],cfg[v])
            assert r["decline"]==decision(p,rows[k]["amount"],cfg[v]["cut"]["B"])
        other = task("other_after",1,"17",v=versions[j])
        assert other["decline"]==b["decline"] and other["source"]=="cache"
        if not demo:
            assert a["decline"]!=b["decline"]
        assert task("repeat",0,"17",rows[i])["decline"]==a["decline"]
        assert task("conflict",0,"17",dict(rows[i],amount=1+rows[i]["amount"]))["status"]==409
        assert task("missing",0,"abs",dict(rows[i],g=-1))["reason"]=="missing"
        assert task("isolate_history",1,"isol",rows[i])["reason"]=="missing"
        assert task("stale",0,"lag",dict(rows[i],lag=61))["reason"]=="stale"

        # Получатель записал действие и завершился до отправки подтверждения.
        lost = task("before_crash",0,"lost",rows[i])
        child = subprocess.run([sys.executable,"-B",__file__,"crash",str(folder),str(int(lost["decline"]))])
        assert child.returncode==23
        db = ledger(folder)
        count = lambda:db.execute("SELECT count(*) FROM actions WHERE tenant=0 AND task='lost'").fetchone()[0]
        before = count()
        assert before==1
        main.close()
    # Новый процесс сервиса открывает тот же файл, кэш пуст.
    with serve(folder,demo) as (ep,restarted):
        main = connect(ep)
        assert task("other_disk",1,"lost")["status"]==404
        again = task("after_crash",0,"lost",rows[i])
        assert again["source"]=="sqlite" and again["decline"]==lost["decline"]
        assert book(db,0,"lost",again["decline"])==0 and count()==1
        assert lost["calls"]==1 and again["calls"]==0
        if not demo:
            v = sorted(models)[1]
            new = task("new_version",0,"lost",rows[i],v)
            old = task("rollback",0,"lost",rows[i],s)
            assert new["calls"]==1 and old["calls"]==0 and old["decline"]==lost["decline"]
            assert book(db,0,"lost",new["decline"])==0
            back = task("rollback_fresh",0,"rollback",rows[i],s)
            assert back["calls"]==1 and back["decline"]==lost["decline"]
        def copy(num):
            import sqlite3
            con = sqlite3.connect(folder/"bank.db",isolation_level=None)
            r = task("copy"+str(num),0,"pair",rows[i])
            wrote = book(con,0,"pair",r["decline"])
            con.close()
            return r["calls"],wrote
        from threading import Barrier
        barrier = Barrier(2)
        with ThreadPoolExecutor(2) as pool:
            pairs = list(pool.map(copy,[1,2]))
        assert np.array(pairs).sum(axis=0).tolist()==[1,1],(pairs,trace[-2:])
        assert count()==1
        result = dict(cold=cold,before=before,after=count(),attempts=2,calls=lost["calls"]+again["calls"],
                      copies=pairs,restart_ms=again["end"]-restarted)
        db.close()
        main.close()
    pd.DataFrame(trace).to_csv(out/"checks.csv",index=False)
    (out/"checks.json").write_text(json.dumps(result,indent=2))
    print("Проверки пройдены",result)


if __name__=="__main__":
    if "crash" in sys.argv:
        bank = ledger(Path(sys.argv[2]))
        assert book(bank,0,"lost",int(sys.argv[3]))==1
        os._exit(23)
    demo = "--demo" in sys.argv
    out = ROOT/(".local/demo" if demo else "results")
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        check(load(demo),Path(tmp),out,demo)
