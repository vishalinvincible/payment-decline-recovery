"""Post-launch monitoring: input drift (PSI), calibration, recovery by decline code, no-retry share.

Inputs are the scored-and-resolved retries from the decision log joined to outcomes (see RUNBOOK.md).
Required columns: decline_code, merchant_category, card_type, is_recurring, amount, customer_tenure_months,
prior_retries, delay_hours, retry_is_payday, predicted_probability (for the delay that was actually sent),
retry_success.

Thresholds are conventional starting points (PSI 0.10 = watch, 0.25 = act; calibration error 0.02 / 0.04).
Tune them against your own week-to-week noise before paging anyone.

  python production/monitoring/monitor.py --demo
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REF_PATH = os.path.join(HERE, "reference_stats.json")

NUMERIC = ["amount", "customer_tenure_months", "delay_hours"]
CATEGORICAL = ["decline_code", "merchant_category", "card_type", "is_recurring", "prior_retries", "retry_is_payday"]
PSI_WATCH, PSI_ACT = 0.10, 0.25
ECE_WATCH, ECE_ACT = 0.02, 0.04


def psi(expected, actual, eps=1e-4):
    """Population Stability Index between two aligned share vectors."""
    e, a = np.clip(np.asarray(expected, float), eps, None), np.clip(np.asarray(actual, float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def reference_from(df):
    ref = {"numeric": {}, "categorical": {}, "code_recovery": {}, "rows": int(len(df))}
    for c in NUMERIC:
        edges = np.unique(np.quantile(df[c], np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        share = np.histogram(df[c], bins=edges)[0] / len(df)
        ref["numeric"][c] = {"edges": [None if np.isinf(x) else float(x) for x in edges], "share": share.tolist()}
    for c in CATEGORICAL:
        ref["categorical"][c] = {str(k): float(v) for k, v in df[c].value_counts(normalize=True).items()}
    ref["code_recovery"] = {k: float(v) for k, v in df.groupby("decline_code").retry_success.mean().items()}
    return ref


def feature_psi(df, ref):
    out = {}
    for c, r in ref["numeric"].items():
        edges = np.array([-np.inf if x is None and i == 0 else (np.inf if x is None else x) for i, x in enumerate(r["edges"])])
        out[c] = psi(r["share"], np.histogram(df[c], bins=edges)[0] / len(df))
    for c, r in ref["categorical"].items():
        levels = sorted(set(r) | set(df[c].astype(str).unique()))
        cur = df[c].astype(str).value_counts(normalize=True)
        out[c] = psi([r.get(l, 0.0) for l in levels], [float(cur.get(l, 0.0)) for l in levels])
    return out


def calibration(df, bins=10):
    q = pd.qcut(df.predicted_probability, bins, duplicates="drop")
    g = df.groupby(q, observed=True).agg(predicted=("predicted_probability", "mean"), actual=("retry_success", "mean"), n=("retry_success", "size"))
    ece = float((g.n / g.n.sum() * (g.predicted - g.actual).abs()).sum())
    return ece, g


def report(df, ref, label="window"):
    fp = feature_psi(df, ref)
    ece, cal = calibration(df)
    by_code = df.groupby("decline_code").agg(n=("retry_success", "size"), observed=("retry_success", "mean"),
                                             predicted=("predicted_probability", "mean"))
    by_code["reference_rate"] = by_code.index.map(ref["code_recovery"])
    by_code["gap_vs_prediction"] = by_code.observed - by_code.predicted
    alerts = []
    for c, v in fp.items():
        if v >= PSI_ACT: alerts.append(f"ACT  input drift: {c} PSI={v:.2f}")
        elif v >= PSI_WATCH: alerts.append(f"WATCH input drift: {c} PSI={v:.2f}")
    if ece >= ECE_ACT: alerts.append(f"ACT  calibration error {ece:.3f} (predicted probabilities no longer match outcomes)")
    elif ece >= ECE_WATCH: alerts.append(f"WATCH calibration error {ece:.3f}")
    for code, r in by_code.iterrows():
        if r.n >= 100 and abs(r.gap_vs_prediction) >= 0.05:
            alerts.append(f"ACT  {code}: observed {r.observed:.1%} vs predicted {r.predicted:.1%} (n={int(r.n)})")
    return {"label": label, "rows": int(len(df)), "overall_observed": float(df.retry_success.mean()),
            "overall_predicted": float(df.predicted_probability.mean()), "calibration_error": ece,
            "feature_psi": {k: round(v, 4) for k, v in fp.items()},
            "by_code": {k: {a: float(b) for a, b in v.items()} for k, v in by_code.round(4).to_dict("index").items()},
            "alerts": alerts, "status": "ACT" if any(a.startswith("ACT") for a in alerts) else ("WATCH" if alerts else "OK")}


def print_report(r):
    print(f"\n=== {r['label']}  |  rows {r['rows']:,}  |  status: {r['status']} ===")
    print(f"observed {r['overall_observed']:.1%}  predicted {r['overall_predicted']:.1%}  calibration error {r['calibration_error']:.3f}")
    top = sorted(r["feature_psi"].items(), key=lambda kv: -kv[1])[:4]
    print("largest feature PSI:", ", ".join(f"{k} {v:.2f}" for k, v in top))
    for a in r["alerts"] or ["no alerts"]:
        print("  ", a)


def demo():
    sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "production", "serving"))
    import common, simulator as sim
    from features import build_features
    from scorer import TreeModel
    model = TreeModel(os.path.join(ROOT, "docs", "model.json"))
    df = common.load(); train, _, test = common.split(df)
    ref = reference_from(train.assign(prior_retries=train.prior_retries))
    json.dump(ref, open(REF_PATH, "w"), indent=1)

    def score(frame):
        p = [model.predict_proba(build_features(r, r["delay_hours"], model.feature_names)) for r in frame.to_dict("records")]
        return frame.assign(predicted_probability=p)

    healthy = score(test.sample(8000, random_state=1))
    # Drift scenario: debit-card insufficient-funds retries start failing more (issuer behaviour change) and the
    # customer mix shifts toward debit + insufficient funds. The model has not been retrained.
    rng = np.random.default_rng(5)
    pool, _ = sim.generate(n=60000, seed=999)
    w = 1 + 1.5 * ((pool.card_type == "debit") & (pool.decline_code == "insufficient_funds"))
    drift = pool.sample(8000, weights=w, random_state=2).copy()
    z = sim.true_logit(drift) - 0.9 * ((drift.card_type == "debit") & (drift.decline_code == "insufficient_funds"))
    drift["retry_success"] = (rng.random(len(drift)) < 1 / (1 + np.exp(-z))).astype(int)
    drift = score(drift)

    reports = [report(healthy, ref, "healthy week (held-out test period)"), report(drift, ref, "drifted week (issuer change + mix shift)")]
    for r in reports: print_report(r)
    json.dump(reports, open(os.path.join(HERE, "demo_report.json"), "w"), indent=1)
    return reports


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--input"); ap.add_argument("--reference", default=REF_PATH)
    a = ap.parse_args()
    if a.demo: demo()
    elif a.input:
        print_report(report(pd.read_csv(a.input), json.load(open(a.reference)), "window"))
    else: ap.print_help()
