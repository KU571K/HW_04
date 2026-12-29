# Открытый поток. Одна отправка на задачу, без ожидания предыдущего ответа.

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import platform
import sys
import tempfile
import threading
import time

import catboost
import numpy as np
import pandas as pd
import psutil

from client import serve, connect, send, post, ledger, book, now, DEADLINE
from inputs import ROOT, load, rule, digest


def run(dataset, folder, out, demo, mode):
    rows,_,_,cfg,ref,_ = dataset
    db = ledger(folder)
    rng = np.random.default_rng(42)
    ids = rng.permutation(list(rows)).tolist()
    by_client = [[i for i in ids if rows[i]["g"]%2==c] for c in (0,1)]
    version = ref.start.to_dict()
    price = (ref.amount*.75).where(ref.y==1,ref.fp).mul(100).to_dict()
    truth = ref.y.to_dict()
    slots = 48
    local = threading.local()
    barrier = threading.Barrier(slots)
    all_rows = []
    def warm(i):
        local.conn = connect(ep)
        post(local.conn,ep,0,{},"/ping")
        barrier.wait(timeout=30)
        idx = ids[i]
        send(local.conn,ep,rows[idx]["g"]%2,"warm"+str(i),version[idx],rows[idx])

    def request(name,k,idx,plan,zero):
        x = rows[idx]
        task = f"{name}-{k}"
        tenant = x["g"]%2
        v = version[idx]
        backup = rule(x,cfg[v])
        r = send(local.conn,ep,tenant,task,v,x)
        ok = r["status"]==200
        ms = r["end"]-r["sent"]
        ontime = ok and ms<=DEADLINE
        flag = r["decline"] if ontime else backup
        # Воспроизводим выбор клиента по фактическому времени получения ответа.
        return dict(run=name,task=k,tenant=tenant,attempt=1,version=v,
                    plan=plan,sent=r["sent"]-zero,received=r["received"]-zero,
                    start=r["start"]-zero,done=r["done"]-zero,end=r["end"]-zero,
                    status=r["status"],path=r.get("path","error"),reason=r["reason"],
                    calls=r.get("calls",0),reads=r.get("reads",0),read_ms=r.get("read_ms",0),
                    model_ms=r.get("model_ms",0),left_ms=r.get("left_ms",0),
                    service=r.get("decline"),action=flag,bank_rule=not ontime,
                    error=int(flag!=truth[idx]),harm=price[idx] if flag!=truth[idx] else 0.,
                    attempt_rub=0.)

    def trial(name, plan, cases, seconds, fair=False, fault=False):
        assert len(plan)==len(cases)
        zero = now()+100
        opts = dict(fair=fair,down=[zero+2000,zero+5000] if fault else [0,0])
        assert post(admin,ep,"admin",opts)[0]==200
        futures = []
        for k,(at,idx) in enumerate(zip(plan,cases)):
            delay = zero+at-now()
            if delay>0:
                time.sleep(delay/1000)
            futures.append(pool.submit(request,name,k,idx,float(at),zero))
        events = pd.DataFrame([f.result() for f in futures])
        # По закрытии окна не теряем поздние ответы. Последней отправке даём все 10 мс.
        stop = max(seconds*1000,events.sent.max()+DEADLINE)
        events["stop"] = stop
        events["seconds"] = seconds
        events["planned"] = len(plan)
        events["code"] = code
        assert events.task.nunique()==len(plan)
        # Тестовый журнал получателя пишется после замера получения ответа.
        for e in events.itertuples():
            assert book(db,e.tenant,f"{name}-{e.task}",e.action)==1
        all_rows.append(events)
        ms = events.end-events.sent
        print(name,len(events),"p95",round(ms.quantile(.95),3),"успели",round((ms<=10).mean(),4),
              "основных",round(((ms<=10)&(events.path=="model")).mean(),4),
              "сдвиг p95",round((events.sent-events.plan).quantile(.95),2),flush=True)

    def even(name,n,sec):
        trial(name,np.arange(n)*1000*sec/n,(ids*(n//len(ids)+1))[:n],sec)

    code = digest(b"".join((ROOT/"src"/f).read_bytes() for f in ["loadtest.py","client.py","inputs.py","server.py"]))
    meta = dict(code=code,python=platform.python_version(),catboost=catboost.__version__,
                cpu=platform.processor(),cores=psutil.cpu_count(logical=False),logical=psutil.cpu_count(),
                ram_GiB=round(psutil.virtual_memory().total/2**30,1),os=platform.platform(),
                threads=slots,model_threads=1,batch=1,workers=1,demo=demo)
    if sys.platform=="win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            meta["cpu"]=winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    with serve(folder,demo) as (ep,_), closing(connect(ep)) as admin, ThreadPoolExecutor(slots) as pool:
        list(pool.map(warm,range(slots)))
        if mode in ["all","load"]:
            if not demo:
                even("average",3,3*30*86400/85430)
            else:
                even("demo",10,2)
            # Повторяем одно секундное окно, в каждом три или шесть одновременных запросов.
            for name,m in [("peak",3),("peak2",3),("double",6)]:
                n = 5 if demo else 20
                trial(name,np.repeat(np.arange(n)*1000,m),ids[:n*m],n)
            for rate in [50,150,300,500,700,900,1200]:
                even(f"r{rate}",rate*3,3)
        if mode in ["all","neighbor"]:
            # У второго клиента ровный поток. Пять раз добавляем по 32 запроса первого.
            seq = [(i*10.,by_client[1][i]) for i in range(600)]
            for j in range(5):
                seq.extend((1000.*(j+1)-2,i) for i in by_client[0][j*32:j*32+32])
            times,items = zip(*sorted(seq))
            trial("fifo",times,items,6)
            trial("round",times,items,6,fair=True)
        if mode in ["all","fault"]:
            # Обогащаем один диагностический пример расхождением, без подбора по метке.
            sample = ids[:24]
            if not demo:
                k = next(i for i in ids[24:] if ref.loc[i,"B"]!=ref.loc[i,"rule"])
                sample[9] = k
            for name in ["normal","outage"]:
                trial(name,np.arange(24)*1000/3,sample,8,fault=name=="outage")
    data = pd.concat(all_rows,ignore_index=True)
    assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]==len(data)
    db.close()
    (out/"stand.json").write_text(json.dumps(meta,indent=2))
    for group,names in {"load":["average","demo","peak","peak2","double"]+[f"r{i}" for i in (50,150,300,500,700,900,1200)],
                        "neighbor":["fifo","round"],"fault":["normal","outage"]}.items():
        block = data[data.run.isin(names)]
        if len(block):
            block.to_csv(out/(group+".csv.gz"),index=False,float_format="%.8f")


if __name__=="__main__":
    demo = "--demo" in sys.argv
    out = ROOT/(".local/demo" if demo else "results")
    out.mkdir(exist_ok=True,parents=True)
    mode = next((t for t in sys.argv if t in ("load","neighbor","fault")),"all")
    with tempfile.TemporaryDirectory() as tmp:
        run(load(demo),Path(tmp),out,demo,mode)
