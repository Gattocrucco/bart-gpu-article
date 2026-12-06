"""H2O GBM driver for the old releases, through the REST API, see ../../README.md.

For H2O-2 (2.x) and the first H2O-3 releases, whose Python clients need
Python 2 (and the current client does not talk to such old servers). The
environment of a release (setup-mac.sh) holds a JDK 8, a Python with numpy
and the release's `h2o.jar`. Config: `hist`, H2O's only GBM algorithm
(histograms rebuilt at every node).

The driver starts a fresh single-node H2O on a free local port with `-nthreads
T`, and also `-XX:ActiveProcessorCount=T`, because H2O sizes its fork/join
pools from the number of processors the JVM reports (H2O-2's `-nthreads` caps
only the pool size). The data go in through CSV files written at full
precision (untimed), and `fit_s` is the wall-clock time from the request that
starts the GBM to the end of its job, polled every 10 ms. JVM start-up and the
import are fixed costs, reported as extra fields, as is H2O's own run time of
the job (`job_ms`).

Settings as for the current release (bench_h2o.py): ntrees=W, max_depth=6
(H2O counts levels of splits; the depth and leaves of the trees are checked in
the model), learn_rate=0.1, min_rows=10, nbins=255, Gaussian loss, and
whatever else the release has at its default. These releases have no row or
column sampling and no early stopping besides H2O-3's r2_stopping (at its
default 0.999999, never reached here), and they score the training set during
training without a way to turn it off: H2O-2 after every tree, H2O-3 on a
timer (at most every few seconds and 10% of the time).
"""

from __future__ import print_function

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

try:
    from urllib.parse import urlencode
    from urllib.request import urlopen
except ImportError:  # Python 2
    from urllib import urlencode
    from urllib2 import urlopen

sys.path.insert(0, os.environ["TL_COMMON"])

import numpy as np  # noqa: E402
import tl  # noqa: E402

args = tl.parse_args()
assert args.config == "hist", "H2O's GBM has only its histogram algorithm"
env = os.environ["TL_ENV"]
h2o2 = args.version.startswith("2.")
X, y, Xtest, ytest, meta = tl.load(args.data)
p = X.shape[1]
names = ["x%d" % j for j in range(p)]

tmp = tempfile.mkdtemp(prefix="tl-h2o-")
train_csv = os.path.join(tmp, "train.csv")
test_csv = os.path.join(tmp, "test.csv")
np.savetxt(train_csv, np.column_stack([X, y]), fmt="%.17g", delimiter=",",
           header=",".join(names + ["y"]), comments="")  # fmt: skip
np.savetxt(test_csv, Xtest, fmt="%.17g", delimiter=",", header=",".join(names),
           comments="")  # fmt: skip
del X

base = None


def call(endpoint, method="GET", **params):
    """Send a request to the H2O node and return the decoded JSON reply."""
    query = urlencode(sorted(params.items()))
    url = base + endpoint
    if method == "GET":
        reply = urlopen(url + ("?" + query if query else ""), timeout=3600)
    else:
        reply = urlopen(url, data=query.encode(), timeout=3600)
    return json.loads(reply.read().decode())


def free_port():
    """An even port with the next one free too (H2O also listens on port + 1)."""
    for port in range(54400, 55400, 2):
        try:
            for q in (port, port + 1):
                s = socket.socket()
                s.bind(("127.0.0.1", q))
                s.close()
            return port
        except socket.error:
            continue
    raise RuntimeError("no free port")


def wait_job_v2(key):
    """Wait for an H2O-2 job (listed by /Jobs.json) to end."""
    while True:
        jobs = {job["key"]: job for job in call("/Jobs.json")["jobs"]}
        job = jobs[key]
        if job["end_time"]:
            assert not job["cancelled"], job
            return job
        time.sleep(0.01)


def wait_job_v3(key):
    """Wait for an H2O-3 job to end."""
    while True:
        job = call("/3/Jobs/" + key)["jobs"][0]
        if job["status"] not in ("CREATED", "RUNNING"):
            assert job["status"] == "DONE", job
            return job
        time.sleep(0.01)


def read_frame_csv(text):
    """The first column of a CSV with a header, as floats."""
    lines = [line for line in text.splitlines()[1:] if line.strip()]
    return [float(line.split(",")[0]) for line in lines]


jvm = None
try:
    t0 = tl.clock()
    mem = int(float(os.environ.get("TL_H2O_MEM_GB", "10")))
    port = free_port()
    base = "http://127.0.0.1:%d" % port
    cmd = [
        os.path.join(env, "bin", "java"),
        "-Xmx%dg" % mem,
        "-XX:ActiveProcessorCount=%d" % args.threads,
        "-jar", os.path.join(env, "h2o.jar"),
        "-name", "tl-%d" % os.getpid(),
        "-ip", "127.0.0.1",
        "-port", str(port),
        "-ice_root", tmp,
        "-nthreads", str(args.threads),
    ]  # fmt: skip
    jvm = subprocess.Popen(cmd, stdout=sys.stderr, stderr=sys.stderr)
    for _ in range(600):
        try:
            cloud = call("/Cloud.json" if h2o2 else "/3/Cloud")
            if cloud["cloud_size"] == 1 and cloud["consensus"]:
                break
        except (IOError, ValueError):
            pass
        assert jvm.poll() is None, "the JVM exited"
        time.sleep(0.1)
    else:
        raise RuntimeError("H2O did not start")
    version = cloud["version"]
    t1 = tl.clock()

    gbm = dict(ntrees=args.work, max_depth=6, min_rows=10, nbins=255, learn_rate=0.1)
    if h2o2:
        for name, path in (("train.hex", train_csv), ("test.hex", test_csv)):
            key = call("/2/ImportFiles2.json", path=path)["keys"][0]
            reply = call("/2/Parse2.json", source_key=key, destination_key=name)
            wait_job_v2(reply["job_key"])
        t2 = tl.clock()

        gbm.update(source="train.hex", response="y", classification=0)
        gbm.update(destination_key="model")
        start = tl.clock()
        reply = call("/2/GBM.json", **gbm)
        job = wait_job_v2(reply["job_key"])
        fit_s = tl.clock() - start
        job_ms = None

        model = call("/2/GBMModelView.json", _modelKey="model")["gbm_model"]
        assert model["N"] == args.work, model["N"]
        stats = model.get("treeStats") or {}
        call("/2/Predict.json", model="model", data="test.hex", prediction="pred.hex")
        text = urlopen(base + "/2/DownloadDataset?src_key=pred.hex").read().decode()
    else:
        for name, path in (("train.hex", train_csv), ("test.hex", test_csv)):
            src = call("/3/ImportFiles", path=path)["destination_frames"]
            setup = call("/3/ParseSetup", "POST", source_frames=json.dumps(src))
            reply = call(
                "/3/Parse",
                "POST",
                destination_frame=name,
                source_frames=json.dumps(src),
                parse_type=setup["parse_type"],
                separator=setup["separator"],
                number_columns=setup["number_columns"],
                single_quotes="false",
                column_names=json.dumps(setup["column_names"]),
                column_types=json.dumps(setup["column_types"]),
                check_header=setup["check_header"],
                delete_on_done="true",
                chunk_size=setup["chunk_size"],
            )
            wait_job_v3(reply["job"]["key"]["name"])
        t2 = tl.clock()

        known = call("/3/ModelBuilders/gbm")["model_builders"]["gbm"]["parameters"]
        known = {param["name"] for param in known}
        gbm.update(training_frame="train.hex", response_column="y", model_id="model")
        gbm.update(distribution="gaussian", seed=0, score_each_iteration="false")
        # the parameters of later releases, where this one has them
        later = dict(
            nbins_top_level=255,
            sample_rate=1.0,
            col_sample_rate=1.0,
            col_sample_rate_per_tree=1.0,
            stopping_rounds=0,
            score_tree_interval=args.work,
        )
        gbm.update((name, value) for name, value in later.items() if name in known)
        missing = sorted(set(gbm) - known)
        assert not missing, "unknown parameters %s" % missing
        print("GBM parameters: %s" % gbm, file=sys.stderr)
        start = tl.clock()
        reply = call("/3/ModelBuilders/gbm", "POST", **gbm)
        job = wait_job_v3(reply["job"]["key"]["name"])
        fit_s = tl.clock() - start
        job_ms = job.get("msec")

        output = call("/3/Models/model")["models"][0]["output"]
        summary = output["model_summary"]
        columns = [column["name"] for column in summary["columns"]]
        data = summary["data"]
        if data and isinstance(data[0], list) and len(data) == len(columns):
            values = [column[0] for column in data]  # column-major
        else:
            values = data[0]
        stats = dict(zip(columns, values))
        assert int(stats["number_of_trees"]) == args.work, stats
        call("/3/Predictions/models/model/frames/test.hex", "POST",
             predictions_frame="pred.hex")  # fmt: skip
        text = urlopen(base + "/3/DownloadDataset?frame_id=pred.hex").read().decode()
    print("tree stats: %s" % stats, file=sys.stderr)
    pred = read_frame_csv(text)
    assert len(pred) == len(ytest), (len(pred), len(ytest))
finally:
    if jvm is not None:
        try:
            if h2o2:
                call("/Shutdown.json")
            else:
                call("/3/Shutdown", "POST")
            jvm.wait(timeout=30)
        except Exception as exc:  # noqa: BLE001
            print("shutdown failed: %r" % exc, file=sys.stderr)
            jvm.kill()
            jvm.wait()
    shutil.rmtree(tmp, ignore_errors=True)

tl.report(
    fit_s,
    args.work,
    version,
    pred,
    ytest,
    jvm_start_s=t1 - t0,
    import_s=t2 - t1,
    job_ms=job_ms,
    max_depth=stats.get("max_depth", stats.get("maxDepth")),
    max_leaves=stats.get("max_leaves", stats.get("maxLeaves")),
)
