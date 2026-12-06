"""Write the datasets for the software timeline benchmark, see README.md.

Run in the repo environment: `uv run python poster/timeline/gen_data.py`.
"""

import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import numpy as np
from jax import random

from bart_gpu_article.datasim import make_data


def main() -> None:
    """Generate one dataset directory per requested `n`."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-n", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("-p", type=int, default=100)
    parser.add_argument("--ntest", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026_12_03)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()

    for n in args.n:
        # the parameters of the data generating process depend on the seed and
        # p only, so all sizes are draws from the same regression function
        data = make_data(random.key(args.seed), n + args.ntest, args.p, False)
        X = np.asarray(data.raw_X, dtype="<f8")  # (p, n + ntest)
        y = np.asarray(data.y, dtype="<f8")

        directory = args.out / f"n{n}_p{args.p}"
        directory.mkdir(parents=True, exist_ok=True)
        # a (p, n) array written in C order is an (n, p) one in column-major
        X[:, :n].tofile(directory / "X.f64")
        X[:, n:].tofile(directory / "Xtest.f64")
        y[:n].tofile(directory / "y.f64")
        y[n:].tofile(directory / "ytest.f64")

        meta = {
            "n": n,
            "p": args.p,
            "ntest": args.ntest,
            "seed": args.seed,
            "noise_sd": float(data.eps_var) ** 0.5,
            "y_sd": float(y[:n].std()),
            "layout": "raw little-endian float64, column-major (n, p)",
        }
        (directory / "dims.txt").write_text(f"{n} {args.p} {args.ntest}\n")
        (directory / "meta.json").write_text(json.dumps(meta, indent=4) + "\n")
        print(f"wrote {directory}: {meta}")


if __name__ == "__main__":
    main()
