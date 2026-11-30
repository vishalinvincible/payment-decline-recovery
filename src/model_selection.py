"""Benchmarks and model selection.

Everything here is scored on the VALIDATION window (Aug 1 - Oct 14). The test window
is not touched until train_final.py. Selection rule: lowest validation log loss,
because the app uses the probabilities themselves (to rank retry times and to
compare against a 3% "don't retry" cutoff), not just their ordering.

Run:  python src/model_selection.py
"""
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

import common
import simulator as sim

HERE = os.path.dirname(__file__)
REP = os.path.join(HERE, "..", "reports"); FIG = os.path.join(HERE, "..", "docs", "figures")
os.makedirs(REP, exist_ok=True); os.makedirs(FIG, exist_ok=True)

df = common.load()
train, val, test = common.split(df)
Xtr, ytr = common.design(train), train.retry_success.values
Xva, yva = common.design(val), val.retry_success.values
print(f"train {len(train):,}  validation {len(val):,}  (test {len(test):,} untouched)")


def metrics(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(auc=float(roc_auc_score(yva, p)), pr_auc=float(average_precision_score(yva, p)),
                logloss=float(log_loss(yva, p)), brier=float(brier_score_loss(yva, p)))


from model_selection_utils import with_interactions


rows = {}
preds = {}

# ---------- benchmarks ----------
t = time.time()
p = np.full(len(val), ytr.mean()); preds["B0 Constant base rate"] = p
code_rate = train.groupby("decline_code").retry_success.mean()
p = val.decline_code.map(code_rate).values; preds["B1 Decline-code average"] = p

# ---------- candidates ----------
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xtr, ytr)
preds["M1 Logistic regression"] = lr.predict_proba(Xva)[:, 1]

Xtr_i, Xva_i = with_interactions(Xtr), with_interactions(Xva)
lri = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5)).fit(Xtr_i, ytr)
preds["M2 Logistic + hand-built interactions"] = lri.predict_proba(Xva_i)[:, 1]

rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=30, max_features=0.5,
                            n_jobs=-1, random_state=0).fit(Xtr, ytr)
preds["M3 Random forest"] = rf.predict_proba(Xva)[:, 1]

hgb0 = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
preds["M4 Gradient boosting (defaults)"] = hgb0.predict_proba(Xva)[:, 1]

# ---------- tune gradient boosting: random search, scored on validation ----------
rng = np.random.default_rng(0)
space = dict(learning_rate=[0.03, 0.05, 0.08, 0.12], max_depth=[3, 4, 6, 8, None],
             max_leaf_nodes=[15, 31, 63], min_samples_leaf=[20, 60, 150, 400],
             l2_regularization=[0.0, 1.0, 5.0], max_iter=[150, 300, 500])
trials = []
for i in range(14):
    cfg = {k: v[rng.integers(len(v))] for k, v in space.items()}
    m = HistGradientBoostingClassifier(random_state=0, early_stopping=True, validation_fraction=0.15,
                                       n_iter_no_change=20, **cfg).fit(Xtr, ytr)
    pv = m.predict_proba(Xva)[:, 1]
    trials.append({**{k: (None if v is None else (int(v) if isinstance(v, (int, np.integer)) else float(v))) for k, v in cfg.items()},
                   "val_logloss": float(log_loss(yva, pv)), "n_trees": int(m.n_iter_)})
trials.sort(key=lambda r: r["val_logloss"])
best_cfg = {k: trials[0][k] for k in space}
print("best tuned config:", best_cfg, "val logloss %.4f" % trials[0]["val_logloss"])
tuned = HistGradientBoostingClassifier(random_state=0, early_stopping=True, validation_fraction=0.15,
                                       n_iter_no_change=20, **best_cfg).fit(Xtr, ytr)
preds["M5 Gradient boosting (tuned)"] = tuned.predict_proba(Xva)[:, 1]

for k, p in preds.items():
    rows[k] = metrics(p)

# ---------- policy value on validation (uses simulator's true probabilities) ----------
base = val.drop(columns=["retry_success"]).reset_index(drop=True)
delays = np.array(sim.CANDIDATE_DELAYS)
true_mat = np.zeros((len(base), len(delays)))
mats = {}
cands = {"M1 Logistic regression": (lr, False), "M2 Logistic + hand-built interactions": (lri, True),
         "M3 Random forest": (rf, False), "M5 Gradient boosting (tuned)": (tuned, False)}
for k in cands: mats[k] = np.zeros_like(true_mat)
for j, dly in enumerate(delays):
    d = base.copy(); d["delay_hours"] = dly; d = sim.add_time_features(d)
    true_mat[:, j] = sim.true_prob(d)
    X = common.design(d)
    for k, (m, inter) in cands.items():
        mats[k][:, j] = m.predict_proba(with_interactions(X) if inter else X)[:, 1]
idx24 = list(delays).index(24)
policy = {"Fixed 24h retry (business benchmark)": float(true_mat[:, idx24].mean()),
          "Oracle best delay (ceiling)": float(true_mat.max(1).mean())}
for k, M in mats.items():
    policy[k] = float(true_mat[np.arange(len(base)), M.argmax(1)].mean())
for k in rows:
    rows[k]["policy_recovery"] = policy.get(k)

print(f"\n{'model':42s} {'AUC':>6} {'PR-AUC':>7} {'logloss':>8} {'Brier':>7} {'policy':>7}")
for k in rows:
    r = rows[k]; pv = "" if r["policy_recovery"] is None else f"{r['policy_recovery']:.3f}"
    print(f"{k:42s} {r['auc']:6.3f} {r['pr_auc']:7.3f} {r['logloss']:8.4f} {r['brier']:7.4f} {pv:>7}")
print("fixed 24h policy: %.3f   oracle: %.3f" % (policy["Fixed 24h retry (business benchmark)"], policy["Oracle best delay (ceiling)"]))

# ---------- decision rule ----------
# 1) lowest validation log loss is best.  2) Any model whose paired-bootstrap 95% CI for the
# log-loss difference vs the best includes zero is treated as TIED.  3) Among tied models prefer
# the one that finds structure on its own (no hand-specified interactions), because in real data we
# would not know which interactions to write down.
def per_row_ll(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(yva * np.log(p) + (1 - yva) * np.log(1 - p))
cand = [k for k in rows if k.startswith("M")]
best = min(cand, key=lambda k: rows[k]["logloss"])
rs = np.random.default_rng(1)
ties, gaps = [best], {}
for k in cand:
    if k == best: continue
    diff = per_row_ll(preds[k]) - per_row_ll(preds[best])
    bs = [diff[rs.integers(0, len(diff), len(diff))].mean() for _ in range(300)]
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    gaps[k] = dict(mean_gap=float(diff.mean()), ci95=[lo, hi], tied=bool(lo <= 0 <= hi))
    if lo <= 0 <= hi: ties.append(k)
    print(f"  {k:42s} gap vs best {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {'TIED' if lo <= 0 <= hi else 'worse'}")
prefer = ["M5 Gradient boosting (tuned)", "M4 Gradient boosting (defaults)", "M3 Random forest",
          "M2 Logistic + hand-built interactions", "M1 Logistic regression"]
winner = next(k for k in prefer if k in ties)
print("best by log loss:", best, "| tied set:", ties, "\nWINNER after tie-break:", winner)

json.dump({"validation": rows, "policy_validation": policy, "winner": winner, "best_params": best_cfg,
           "best_by_logloss": best, "tied_models": ties, "gaps_vs_best": gaps, "tuning_trials": trials},
          open(os.path.join(REP, "model_selection.json"), "w"), indent=1)
json.dump(best_cfg, open(os.path.join(REP, "best_params.json"), "w"))

# ---------- figure ----------
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 9.5, "axes.titleweight": "bold"})
names = list(rows); ll = [rows[k]["logloss"] for k in names]
cols = ["#0b6e6e" if k == winner else "#9aa6b5" for k in names]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].barh(names[::-1], ll[::-1], color=cols[::-1]); ax[0].set_xlim(0, max(ll) * 1.12)
ax[0].set_title("Validation log loss (lower is better)"); ax[0].set_xlabel("log loss")
pk = list(policy); pv = [policy[k] * 100 for k in pk]
pc = ["#0b6e6e" if k == winner else ("#b42318" if "Fixed" in k else "#9aa6b5") for k in pk]
ax[1].barh(pk[::-1], pv[::-1], color=pc[::-1]); ax[1].set_xlim(0, max(pv) * 1.12)
for a, vals, fmt in ((ax[0], ll[::-1], "{:.4f}"), (ax[1], pv[::-1], "{:.1f}%")):
    for i, v in enumerate(vals): a.text(v + a.get_xlim()[1] * 0.01, i, fmt.format(v), va="center", fontsize=8)
ax[1].set_title("Expected recovery under each retry policy (%)"); ax[1].set_xlabel("% of declines recovered")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "model_selection.png"), bbox_inches="tight")
