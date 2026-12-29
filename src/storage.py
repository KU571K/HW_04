# Отдельный замер общей операции записи.

from pathlib import Path
import tempfile
import time

import pandas as pd

from client import book, ledger
from inputs import ROOT

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        db = ledger(Path(folder))
        report = []
        for j in range(4):
            start = time.perf_counter()
            for i in range(5000):
                assert book(db,i%2,str(i+j*5000),i%3==0)
            seconds = time.perf_counter()-start
            report.append(dict(repeat=j,n=5000,seconds=seconds,rps=5000/seconds))
        assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]==20000
        db.close()
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(report).to_csv(out/"storage.csv",index=False)
    print(report)
