"""OpenCV ml driver for the latest release (cv::ml::RTrees), see ../../README.md.

The old releases are timed with bench.cpp, compiled against each of them; the
latest one runs from the cv2 module of a PyPI wheel. Since OpenCV 5 the ml
module is in opencv_contrib, so the wheel is opencv-contrib-python-headless.

Settings as in bench.cpp: regression (every variable and the response
ordered), W trees, 33 variables tried per split, minimum sample count 5, the
largest depth the release allows (setMaxDepth caps it at 25), no surrogates,
no variable importance, and a stopping rule on the number of trees only, so
that the out-of-bag error is not computed (RTreesImpl::train computes it only
with an accuracy criterion or variable importance).
"""

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import cv2
import numpy as np
import tl

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)
n, p = X.shape
cv2.setNumThreads(args.threads)

start = tl.clock()
samples = np.ascontiguousarray(X, dtype=np.float32)
del X
responses = y.astype(np.float32)
var_type = np.full(p + 1, cv2.ml.VAR_ORDERED, dtype=np.uint8)
data = cv2.ml.TrainData_create(samples, cv2.ml.ROW_SAMPLE, responses, varType=var_type)
model = cv2.ml.RTrees_create()
model.setMaxDepth(2**31 - 1)
model.setMinSampleCount(5)
model.setRegressionAccuracy(0)
model.setUseSurrogates(False)
model.setCalculateVarImportance(False)
model.setActiveVarCount(33)
model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, args.work, 0))
ok = model.train(data)
fit_s = tl.clock() - start
assert ok, "train returned false"

pred = model.predict(np.ascontiguousarray(Xtest, dtype=np.float32))[1].ravel()
tl.report(
    fit_s,
    args.work,
    cv2.__version__,
    pred,
    ytest,
    max_depth=model.getMaxDepth(),
    threads=cv2.getNumThreads(),
    parallel_framework=next(
        line.split(":", 1)[1].strip()
        for line in cv2.getBuildInformation().splitlines()
        if "Parallel framework" in line
    ),
)
