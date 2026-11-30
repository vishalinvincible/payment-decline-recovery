"""Final fit, one-time test evaluation, retry-policy simulation, and export for the web app.

Refits the chosen configuration (reports/best_params.json) on train + validation,
scores the untouched TEST window once, then writes docs/model.json and docs/results.json.

Run:  python src/train_final.py
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.inspection import permutation_importance

import common
import simulator as sim
from model_selection_utils import with_interactions

HERE = os.path.dirname(__file__)
DOCS = os.path.join(HERE, "..", "docs"); REP = os.path.join(HERE, "..", "reports")
best = json.load(open(os.path.join(REP, "best_params.json")))

df = common.load()
train, val, test = common.split(df)
trval = pd.concat([train, val])
Xa, ya = common.design(trval), trval.retry_success.values
Xte, yte = common.design(test), test.retry_success.values
FEATURES = list(Xa.columns)

gbm = HistGradientBoostingClassifier(random_state=0, early_stopping=True, validation_fraction=0.15,
                                     n_iter_no_change=20, **best).fit(Xa, ya)
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xa, ya)
logit_i = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5)).fit(with_interactions(Xa), ya)
code_rate = trval.groupby("decline_code").retry_success.mean()

P = {"Decline-code average (baseline)": test.decline_code.map(code_rate).values,
     "Logistic regression": logit.predict_proba(Xte)[:, 1],
     "Logistic + hand-built interactions": logit_i.predict_proba(with_interactions(Xte))[:, 1],
     "Gradient boosting (this app)": gbm.predict_proba(Xte)[:, 1],
     "Oracle (true simulator probability)": sim.true_prob(test)}


def metrics(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
                logloss=log_loss(yte, p), brier=brier_score_loss(yte, p))


res = {"models": {k: metrics(v) for k, v in P.items()}}
for k, v in res["models"].items():
    print(f"{k:40s} " + "  ".join(f"{a}={b:.4f}" for a, b in v.items()))
p_gbm = P["Gradient boosting (this app)"]

# calibration
cal = pd.DataFrame({"p": p_gbm, "y": yte, "b": pd.qcut(p_gbm, 10, duplicates="drop")}).groupby("b", observed=True).agg(
    predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
res["calibration"] = [dict(predicted=round(r.predicted, 4), actual=round(r.actual, 4), n=int(r.n)) for r in cal.itertuples()]

# permutation importance
samp = Xte.sample(20000, random_state=1)
pi = permutation_importance(gbm, samp, pd.Series(yte, index=Xte.index).loc[samp.index],
                            scoring="roc_auc", n_repeats=3, random_state=0)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
res["importance"] = [dict(feature=k, auc_drop=round(float(v), 4)) for k, v in imp.head(12).items()]

# retry-policy simulation on test, scored with true probabilities
base = test.drop(columns=["retry_success"]).reset_index(drop=True)
delays = np.array(sim.CANDIDATE_DELAYS)
true_mat = np.zeros((len(base), len(delays))); pred_mat = np.zeros_like(true_mat)
for j, dly in enumerate(delays):
    d = base.copy(); d["delay_hours"] = dly; d = sim.add_time_features(d)
    true_mat[:, j] = sim.true_prob(d); pred_mat[:, j] = gbm.predict_proba(common.design(d))[:, 1]
amt = base.amount.values; ar = np.arange(len(base))
def val_of(idx): return true_mat[ar, idx]
pol = {"Retry at 1h (fixed)": val_of(np.full(len(base), 0)),
       "Retry at 24h (fixed)": val_of(np.full(len(base), list(delays).index(24))),
       "Retry at 72h (fixed)": val_of(np.full(len(base), list(delays).index(72))),
       "Model-picked delay": val_of(pred_mat.argmax(1)),
       "Oracle best delay": val_of(true_mat.argmax(1))}
res["policy"] = {k: dict(recovery_rate=float(v.mean()), recovered_amount=float((v * amt).sum())) for k, v in pol.items()}
res["policy_total_declined_amount"] = float(amt.sum())

# "don't retry" rule: skip when best predicted prob < 3%
skip = pred_mat.max(1) < 0.03
res["skip_rule"] = dict(share_skipped=float(skip.mean()),
                        true_recovery_of_skipped=float(true_mat[skip].max(1).mean()) if skip.any() else None)

best_idx = pred_mat.argmax(1); rows = []
for code in sim.DECLINE_CODES:
    m = (base.decline_code == code).values
    rows.append(dict(code=code, fixed24=float(true_mat[m, list(delays).index(24)].mean()),
                     model=float(true_mat[m][np.arange(m.sum()), best_idx[m]].mean()),
                     median_best_delay_h=float(np.median(delays[best_idx[m]]))))
res["by_code"] = rows
res["meta"] = dict(n_train=len(train), n_validation=len(val), n_test=len(test), features=FEATURES,
                   delays=list(map(int, delays)), params=best, n_trees=int(gbm.n_iter_))
for k, v in res["policy"].items():
    print(f"{k:24s} recovery={v['recovery_rate']:.3f}  ${v['recovered_amount']:,.0f}")
print("skip rule:", res["skip_rule"])
json.dump(res, open(os.path.join(DOCS, "results.json"), "w"), indent=1)
json.dump(res, open(os.path.join(REP, "test_results.json"), "w"), indent=1)

# export trees for in-browser inference
trees = []
for it in gbm._predictors:
    n = it[0].nodes
    trees.append({"f": n["feature_idx"].astype(int).tolist(), "t": [float(x) for x in n["num_threshold"]],
                  "l": n["left"].astype(int).tolist(), "r": n["right"].astype(int).tolist(),
                  "v": [float(x) for x in n["value"]], "leaf": n["is_leaf"].astype(int).tolist(),
                  "ml": n["missing_go_to_left"].astype(int).tolist()})
json.dump({"baseline": float(gbm._baseline_prediction.ravel()[0]), "features": FEATURES, "trees": trees},
          open(os.path.join(DOCS, "model.json"), "w"), separators=(",", ":"))
ref = Xte.iloc[:25]
json.dump({"X": ref.values.tolist(), "p": gbm.predict_proba(ref)[:, 1].tolist()},
          open(os.path.join(REP, "reference.json"), "w"))
# small sample of the data for people browsing the repo
test.drop(columns=[]).sample(3000, random_state=0).sort_values("decline_ts").to_csv(
    os.path.join(HERE, "..", "data", "sample_declines.csv"), index=False)
print("trees:", len(trees))
