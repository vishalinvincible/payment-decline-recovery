"""Gradient-boosted tree scorer that needs only the exported JSON (no scikit-learn at serve time).

In a larger system the same idea is an ONNX file or a model-registry artifact. What matters is
that the serving artifact is versioned, immutable, and checked against the training library.
"""
import hashlib
import json
import math


class TreeModel:
    def __init__(self, path):
        with open(path, "rb") as fh:
            raw = fh.read()
        self.version = "gbm-" + hashlib.sha256(raw).hexdigest()[:12]
        m = json.loads(raw)
        self.baseline, self.feature_names, self.trees = m["baseline"], m["features"], m["trees"]

    def predict_proba(self, x):
        s = self.baseline
        for t in self.trees:
            i = 0
            while not t["leaf"][i]:
                i = t["l"][i] if x[t["f"][i]] <= t["t"][i] else t["r"][i]
            s += t["v"][i]
        return 1.0 / (1.0 + math.exp(-s))
