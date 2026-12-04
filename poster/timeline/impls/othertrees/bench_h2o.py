"""H2O-3 GBM driver, see ../../README.md.

Config: `hist` (H2O's only algorithm for GBM: per-node adaptive histograms).

Starts a fresh local H2O JVM with `-nthreads T` (never attaches to a running
one), moves the data into it through a Parquet file, and times only
`model.train()`. JVM start-up and data import are fixed costs, reported as
extra fields.
"""

from __future__ import print_function

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)

import h2o  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from h2o.backend import H2OLocalServer  # noqa: E402
from h2o.estimators import H2OGradientBoostingEstimator  # noqa: E402

features = ["x%d" % j for j in range(X.shape[1])]
tmp = tempfile.mkdtemp(prefix="tl-h2o-")


def to_h2o(X, y, name):
    """Import arrays into the H2O cluster through a Parquet file."""
    cols = {f: X[:, j] for j, f in enumerate(features)}
    if y is not None:
        cols["y"] = y
    path = os.path.join(tmp, name + ".parquet")
    pq.write_table(pa.table(cols), path)
    return h2o.import_file(path, destination_frame=name)


server = None
try:
    t0 = tl.clock()
    mem = int(float(os.environ.get("TL_H2O_MEM_GB", "16")) * (1 << 30))
    server = H2OLocalServer.start(
        nthreads=args.threads,
        max_mem_size=mem,
        port="54321+",  # first free port from there
        ice_root=tmp,
        log_dir=tmp,
        verbose=False,
    )
    h2o.connect(server=server, verbose=False)
    h2o.no_progress()
    version = h2o.cluster().version
    t1 = tl.clock()
    train = to_h2o(X, y, "train")
    test = to_h2o(Xtest, None, "test")
    t2 = tl.clock()

    model = H2OGradientBoostingEstimator(
        distribution="gaussian",
        ntrees=args.work,
        max_depth=6,  # H2O counts levels of splits: max_depth=1 are stumps
        learn_rate=0.1,
        sample_rate=1.0,
        col_sample_rate=1.0,
        col_sample_rate_per_tree=1.0,
        nbins=255,
        nbins_top_level=255,
        stopping_rounds=0,
        score_each_iteration=False,
        score_tree_interval=args.work,  # score once, at the end
        seed=0,
    )
    start = tl.clock()
    model.train(x=features, y="y", training_frame=train)
    fit_s = tl.clock() - start

    summary = model._model_json["output"]["model_summary"]
    stats = dict(zip(summary.col_header, summary.cell_values[0]))
    print("model summary: %s" % stats, file=sys.stderr)
    assert int(stats["number_of_trees"]) == args.work, stats

    pred = model.predict(test).as_data_frame(use_pandas=False, header=False)
    pred = [float(row[0]) for row in pred]
finally:
    if server is not None:
        try:
            h2o.cluster().shutdown()
        except Exception as exc:  # noqa: BLE001
            print("shutdown failed: %r" % exc, file=sys.stderr)
        server.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)

tl.report(
    fit_s,
    args.work,
    version,
    pred,
    ytest,
    jvm_start_s=t1 - t0,
    import_s=t2 - t1,
    max_depth=stats.get("max_depth"),
    max_leaves=stats.get("max_leaves"),
)
