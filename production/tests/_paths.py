import os, sys
HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(ROOT, "production", "serving"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
MODEL_PATH = os.path.join(ROOT, "docs", "model.json")
