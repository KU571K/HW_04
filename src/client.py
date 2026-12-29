# Клиент, тестовый журнал банка и запуск отдельного процесса HTTP-сервиса.

import json
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from inputs import rule

DEADLINE = 10
HERE = Path(__file__).parent


def now():
    return time.perf_counter_ns()/1e6


@contextmanager
def serve(folder, demo):
    keys = {k:secrets.token_hex(16) for k in [0,1,"admin"]}
    args = [sys.executable,"-B",str(HERE/"server.py"),str(folder/"scores.db")]
    if demo:
        args.append("--demo")
    start = now()
    proc = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        proc.stdin.write(json.dumps({v:k for k,v in keys.items()})+"\n")
        proc.stdin.close()
        port = int(proc.stdout.readline())
        yield (port,keys),start
    finally:
        proc.terminate()
        proc.wait()


def connect(endpoint):
    return HTTPConnection("127.0.0.1",endpoint[0],timeout=10)


def post(conn, endpoint, tenant, data, path="/score"):
    conn.request("POST",path,body=json.dumps(data).encode(),headers={"Authorization":endpoint[1][tenant]})
    res = conn.getresponse()
    return res.status,json.loads(res.read())


def send(conn, endpoint, tenant, task, version, x=None, path="/score"):
    request = dict(task=task,version=int(version))
    if x is not None:
        request["x"] = x
    sent = now()
    request["deadline"] = sent+DEADLINE
    status,reply = post(conn,endpoint,tenant,request,path)
    return dict(reply,status=status,sent=sent,end=now())


def ledger(folder):
    db = sqlite3.connect(folder/"bank.db",isolation_level=None)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS actions(
          tenant INT, task TEXT, decline INT, PRIMARY KEY(tenant,task));
    """)
    return db


def book(db, tenant, task, decline):
    cur = db.execute("INSERT OR IGNORE INTO actions VALUES(?,?,?)",(tenant,task,int(decline)))
    return cur.rowcount


def price(ref, idx, decline):
    row = ref.loc[idx]
    if decline==row.y:
        return 0.
    return float((row.amount*.75 if row.y else row.fp)*100)
