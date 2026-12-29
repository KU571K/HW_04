from pathlib import Path
from tempfile import TemporaryDirectory

from checks import check
from inputs import ROOT, load
from loadtest import run
from reference import baseline


if __name__ == "__main__":
    out = ROOT / ".local" / "ieee-cis"
    out.mkdir(parents=True, exist_ok=True)
    dataset = load()
    baseline(dataset, out)
    with TemporaryDirectory() as folder:
        check(dataset, Path(folder), out, demo=False)
    with TemporaryDirectory() as folder:
        run(dataset, Path(folder), out, demo=False, mode="all")
    print("Результаты сохранены в", out)
