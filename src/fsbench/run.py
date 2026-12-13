import pickle
import sys
from pathlib import Path

from .data import REAL, SETTINGS, SYNTHETIC, load
from .evaluate import KS, evaluate
from .feature_selection import SELECTORS
from .metrics import coverage, redundancy

RESULTS = Path(__file__).parents[2] / "results"
SEEDS = range(5)


def run(dataset, selector, seed=0):
    "Rows of evaluate with subset metrics, cached in results/<dataset>/<selector>/<seed>.pkl"
    path = RESULTS / dataset / selector / f"{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())

    X, y = load(dataset, seed)
    rows = evaluate(X, y, SELECTORS[selector], ks=None if selector == "all_features" else KS)

    for row in rows:
        S = row["ranking"][: row["k"]]
        row["erank"], row["corr"] = redundancy(X, S)
        if dataset in SETTINGS:
            row["coverage"] = coverage(X, S)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rows))
    tmp.replace(path)

    return rows


def main(selectors=SELECTORS):
    "All datasets for the given selectors: python -m fsbench.run [selector ...]"
    for dataset in SYNTHETIC + REAL:
        for seed in SEEDS if dataset in SETTINGS else [0]:
            for selector in selectors:
                print(dataset, seed, selector, flush=True)
                run(dataset, selector, seed)


if __name__ == "__main__":
    main(sys.argv[1:] or SELECTORS)
