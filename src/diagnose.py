# Контрольный замер. Отключаем циклическую сборку мусора только у генератора.

import gc
import tempfile
from pathlib import Path
from inputs import ROOT, load
from loadtest import run

if __name__=="__main__":
    data = load()
    out = ROOT/"results"/"diagnostic"
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        gc.collect()
        gc.disable()
        try:
            run(data,Path(tmp),out,False,"load")
        finally:
            gc.enable()
