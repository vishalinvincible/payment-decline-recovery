"""The serving path must reproduce the training path exactly: features AND predictions."""
import json, os, unittest
import _paths
import pandas as pd
from features import build_features
from scorer import TreeModel
import common, simulator as sim


class Parity(unittest.TestCase):
    def test_features_match_training_design(self):
        model = TreeModel(_paths.MODEL_PATH)
        df = pd.read_csv(os.path.join(_paths.ROOT, "data", "sample_declines.csv"), parse_dates=["decline_ts"]).head(300)
        for delay in (1, 24, 168, 336):
            d = df.copy(); d["delay_hours"] = delay; d = sim.add_time_features(d)
            expected = common.design(d)[model.feature_names].values
            for i, (_, row) in enumerate(df.iterrows()):
                got = build_features(row.to_dict(), delay, model.feature_names)
                self.assertEqual(list(expected[i]), got, f"row {i} delay {delay}")

    def test_scorer_matches_sklearn_reference(self):
        model = TreeModel(_paths.MODEL_PATH)
        ref = json.load(open(os.path.join(_paths.ROOT, "reports", "reference.json")))
        worst = max(abs(model.predict_proba(x) - p) for x, p in zip(ref["X"], ref["p"]))
        self.assertLess(worst, 1e-9)


if __name__ == "__main__":
    unittest.main()
