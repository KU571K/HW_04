# Независимый повтор с теми же входами и расписанием, без перезаписи первого опыта.

import tempfile
from pathlib import Path
from inputs import ROOT, load
from loadtest import run

if __name__=="__main__":
    out = ROOT/"results"/"repeat"
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        run(load(),Path(tmp),out,False,"all")
