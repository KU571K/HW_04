# Локальный HTTP-стенд. Очередь общая, обработчик и загруженный CatBoost.

import json
import queue
import sqlite3
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inputs import load, digest, features, predict, decision, rule


def now():
    return time.perf_counter_ns()/1e6


class Service:
    def __init__(self, path, data):
        _, self.history, self.trees, self.cfg, _, self.versions = data
        self.db = sqlite3.connect(path,check_same_thread=False,isolation_level=None)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS scores(
              tenant INT, task TEXT, version INT, payload TEXT, result TEXT,
              PRIMARY KEY(tenant,task,version));
        """)
        self.cache = {}
        self.pending = deque()
        self.cv = threading.Condition()
        self.last = None
        self.configure({})
        threading.Thread(target=self.worker,daemon=True).start()

    def configure(self, opts):
        self.fair = opts.get("fair",False)
        self.down = opts.get("down",[0,0])
        self.errors = 0
        self.until = 0

    def worker(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending)
                item = self.pending[0]
                if self.fair:
                    item = next((p for p in self.pending if p[0]!=self.last),item)
                self.pending.remove(item)
            tenant,request,reply = item
            self.last = tenant
            start = now()
            try:
                status, result = self.compute(tenant,request)
            except Exception as exc:
                status,result = 500,dict(reason=type(exc).__name__)
            reply.put((status,dict(result,start=start,done=now())))

    def call(self, tenant, request):
        reply = queue.SimpleQueue()
        with self.cv:
            self.pending.append((tenant,request,reply))
            self.cv.notify()
        return reply.get()

    def compute(self, tenant, r):
        if tenant=="admin":
            self.configure(r)
            return 200,{}
        version = r["version"]
        key = (tenant,r["task"],version)
        read = "input" not in r
        hit = self.cache.get(key)
        source = "cache"
        if hit is None:
            hit = self.db.execute("SELECT payload,result FROM scores WHERE tenant=? AND task=? AND version=?",key).fetchone()
            source = "sqlite"
        if hit:
            if not read and hit[0]!=r["input"]:
                return 409,dict(reason="conflict")
            self.cache[key] = hit
            return 200,dict(json.loads(hit[1]),source=source,calls=0,reads=0)
        if read:
            return 404,dict(reason="not_found")
        x = json.loads(r["input"])
        cfg = self.cfg[version]
        # Оставляем время на правило, запись и передачу ответа.
        before = now()
        left = r["deadline"]-before
        why,reads = "ok",0
        if left < 4:
            why = "budget"
        elif before < self.until:
            why = "open"
        else:
            reads = 1
            if self.down[0]<=before<self.down[1]:
                time.sleep(.002)    # искусственный тайм-аут вместо ответа хранилища
                why = "timeout"
                self.errors += 1
                if self.errors>=2:
                    self.until = now()+500
            else:
                history = self.history.get((tenant,x["g"]))
                if history is None:
                    why = "missing"
                elif x.get("lag",0)>60:
                    why = "stale"
                else:
                    row = features(x,history)
                    if self.errors:
                        why = "probe"
                    self.errors = 0
        ready = now()
        primary = why in ("ok","probe")
        if primary and r["deadline"]-ready < 2:
            primary,why = False,"budget"
        if primary:
            p = predict(row,self.trees[version],cfg)
            flag = decision(p,x["amount"],cfg["cut"]["B"])
        else:
            p,row = None,None
            flag = rule(x,cfg)
        scored = now()
        result = dict(path="model" if primary else "rule",reason=why,decline=flag,
                      calls=int(primary),reads=reads,read_ms=ready-before,model_ms=scored-ready,
                      left_ms=left,p=p,fields=row,version=version)
        # В SQLite храним снимок входа и решения. Для учебного запуска база временная.
        saved = json.dumps(result)
        self.db.execute("INSERT INTO scores VALUES(?,?,?,?,?)",(*key,r["input"],saved))
        self.cache[key] = (r["input"],saved)
        return 200,dict(result,source="new")


class HTTP(ThreadingHTTPServer):
    request_queue_size = 100


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self,*args):
        pass

    def do_POST(self):
        received = now()
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        tenant = self.server.tokens.get(self.headers.get("Authorization"))
        if tenant is None:
            status,out = 403,{}
        elif self.path=="/ping":
            status,out = 200,{}
        else:
            request = json.loads(raw)
            if "x" in request:
                request["input"] = json.dumps(request.pop("x"),sort_keys=True)
            status,out = self.server.service.call(tenant,request)
        # Диагностика фичей доступна только в локальном режиме сверки.
        if self.path!="/compare":
            out.pop("fields",None)
            out.pop("p",None)
        body = json.dumps(dict(out,received=received)).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__=="__main__":
    data = load("--demo" in sys.argv)
    server = HTTP(("127.0.0.1",0),Handler)
    server.tokens = json.loads(sys.stdin.readline())
    server.service = Service(sys.argv[1],data)
    print(server.server_port,flush=True)
    server.serve_forever()
