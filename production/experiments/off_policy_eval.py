"""Why production needs a randomized exploration slice, shown with ground truth.

Story
-----
Real retry logs come from a business rule ("retry insufficient funds after 72h, generic declines after
24h, ..."). A model trained on those logs only ever sees ONE delay per decline type, so it cannot learn
what happens at other delays, and an offline test of a new policy has nothing to compare against.
If a small share (epsilon) of retries is sent at a random delay, both problems go away.

What this script does (all numbers come from the simulator, where the true approval probability of
every (decline, delay) pair is known, which real data never gives you):

  1. Log retries under the business rule + epsilon-random exploration, for several epsilon values.
  2. Train the model on each log and let it pick delays (the "learned policy").
  3. Measure the learned policy's TRUE value, and compare it to the business rule and the oracle.
  4. Estimate the learned policy's value OFFLINE from the log with four estimators (direct method, IPS,
     self-normalized IPS, doubly robust) and compare each to the truth.

Run:  python production/experiments/off_policy_eval.py   (about 1-2 minutes)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import common
import simulator as sim

OUT_DIR = os.path.join(ROOT, "production", "experiments")
DELAYS = np.array(sim.CANDIDATE_DELAYS)
K = len(DELAYS)
EPSILONS = [0.0, 0.02, 0.05, 0.10, 0.20]

# the "business rule" that produced the historical logs (delay in hours, by decline code)
RULE = {"insufficient_funds": 72, "do_not_honor": 24, "issuer_unavailable": 3, "exceeds_limit": 48,
        "cvv_mismatch": 24, "expired_card": 24, "lost_stolen": 24, "suspected_fraud": 24}


def contexts(n, seed):
    df, _ = sim.generate(n=n, seed=seed)
    return df.drop(columns=["delay_hours", "retry_success", "retry_hour", "retry_dow", "retry_dom",
                            "retry_is_payday"]).reset_index(drop=True)


def at_delay(ctx, delay):
    d = ctx.copy(); d["delay_hours"] = delay
    return sim.add_time_features(d)


def true_matrix(ctx):
    return np.column_stack([sim.true_prob(at_delay(ctx, d)) for d in DELAYS])


def model_matrix(model, ctx):
    return np.column_stack([model.predict_proba(common.design(at_delay(ctx, d)))[:, 1] for d in DELAYS])


def logging_propensities(ctx, eps):
    """P[x, j] = probability the business logs delay j for context x."""
    rule_idx = np.array([list(DELAYS).index(RULE[c]) for c in ctx.decline_code])
    P = np.full((len(ctx), K), eps / K)
    P[np.arange(len(ctx)), rule_idx] += 1.0 - eps
    return P


def sample_log(ctx, P, TM, rng):
    cum = P.cumsum(1)
    a = (rng.random(len(ctx))[:, None] > cum).sum(1).clip(0, K - 1)
    r = (rng.random(len(ctx)) < TM[np.arange(len(ctx)), a]).astype(float)
    return a, r


def boot_ci(terms, rng, B=300):
    idx = rng.integers(0, len(terms), (B, len(terms)))
    m = terms[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    rng = np.random.default_rng(11)
    train_ctx, eval_ctx = contexts(120_000, 101), contexts(60_000, 202)
    TM_tr, TM_ev = true_matrix(train_ctx), true_matrix(eval_ctx)
    ar = np.arange(len(eval_ctx))

    ref = {
        "business_rule": float((logging_propensities(eval_ctx, 0.0) * TM_ev).sum(1).mean()),
        "fixed_24h": float(TM_ev[:, list(DELAYS).index(24)].mean()),
        "oracle": float(TM_ev.max(1).mean()),
    }
    print("reference values (true recovery rate):", {k: round(v, 4) for k, v in ref.items()})

    results = []
    for eps in EPSILONS:
        P_tr, P_ev = logging_propensities(train_ctx, eps), logging_propensities(eval_ctx, eps)
        a_tr, r_tr = sample_log(train_ctx, P_tr, TM_tr, rng)
        logged = at_delay(train_ctx, DELAYS[a_tr])
        model = HistGradientBoostingClassifier(random_state=0, max_depth=6, min_samples_leaf=60,
                                               l2_regularization=1.0, max_iter=250)
        model.fit(common.design(logged), r_tr)

        Q = model_matrix(model, eval_ctx)               # model's predicted probabilities for every delay
        a1 = Q.argmax(1)                                # learned policy's chosen delay
        truth = float(TM_ev[ar, a1].mean())             # what the learned policy REALLY achieves

        a_ev, r_ev = sample_log(eval_ctx, P_ev, TM_ev, rng)      # a fresh log used only for evaluation
        p1 = P_ev[ar, a1]                                         # logging prob. of the action the policy takes
        match = (a_ev == a1).astype(float)
        support = float((p1 > 0).mean())
        w = np.where(p1 > 0, match / np.where(p1 > 0, p1, 1.0), 0.0)

        dm_terms = Q[ar, a1]
        ips_terms = w * r_ev
        dr_terms = dm_terms + w * (r_ev - Q[ar, a_ev])
        snips = float((w * r_ev).sum() / max(w.sum(), 1e-12))
        # what production would actually recover if it ran this learned policy WITH the exploration slice
        v_random = float(TM_ev.mean())
        row = {"epsilon": eps, "true_value_of_learned_policy": truth, "overlap_share": support,
               "production_value_with_exploration": (1 - eps) * truth + eps * v_random,
               "share_policy_agrees_with_rule": float((p1 >= 1 - eps).mean()),
               "estimators": {}}
        for name, terms in (("Direct method", dm_terms), ("IPS", ips_terms), ("DR", dr_terms)):
            est = float(terms.mean())
            lo, hi = boot_ci(terms, rng)
            row["estimators"][name] = {"estimate": est, "ci95": [lo, hi], "error": est - truth}
        row["estimators"]["SNIPS"] = {"estimate": snips, "ci95": None, "error": snips - truth}
        row["max_ips_weight"] = float(w.max())
        results.append(row)
        print(f"\neps={eps:.2f}  production value incl. exploration cost = {row['production_value_with_exploration']:.4f}")
        print(f"eps={eps:.2f}  true value of learned policy = {truth:.4f}   (rule {ref['business_rule']:.4f}, "
              f"oracle {ref['oracle']:.4f})   overlap={support:.0%}  max IPS weight={w.max():.0f}")
        for n, e in row["estimators"].items():
            ci = "" if e["ci95"] is None else f"  95% CI [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}]"
            print(f"   {n:14s} estimate {e['estimate']:.4f}  error {e['error']:+.4f}{ci}")

    json.dump({"reference": ref, "results": results}, open(os.path.join(OUT_DIR, "off_policy_results.json"), "w"), indent=1)

    # ---- figure ----
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "font.size": 9.5, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = [f"{int(e*100)}%" for e in EPSILONS]
    ax[0].plot(x, [r["true_value_of_learned_policy"] * 100 for r in results], marker="o", color="#0b6e6e", label="Model trained on this log")
    ax[0].plot(x, [r["production_value_with_exploration"] * 100 for r in results], marker="s", color="#6d5bd0", ls="--", label="Same model, after paying for exploration")
    ax[0].axhline(ref["business_rule"] * 100, color="#b42318", ls="--", label="Business rule that made the log")
    ax[0].axhline(ref["oracle"] * 100, color="#9aa6b5", ls=":", label="Oracle ceiling")
    ax[0].set_xlabel("Exploration rate (share of retries at a random delay)"); ax[0].set_ylabel("True recovery rate (%)")
    ax[0].set_title("A little exploration lets the model learn timing"); ax[0].legend(frameon=False, fontsize=8)
    e = [r for r in results if abs(r["epsilon"] - 0.05) < 1e-9][0]
    names = ["Direct method", "IPS", "SNIPS", "DR"]
    for i, n in enumerate(names):
        est = e["estimators"][n]
        ax[1].errorbar(i, est["estimate"] * 100, yerr=None if est["ci95"] is None else
                       [[(est["estimate"] - est["ci95"][0]) * 100], [(est["ci95"][1] - est["estimate"]) * 100]],
                       fmt="o", color="#0b6e6e", capsize=4)
    ax[1].axhline(e["true_value_of_learned_policy"] * 100, color="#b42318", ls="--", label="True value (known only in simulation)")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(names); ax[1].set_ylabel("Estimated recovery rate (%)")
    ax[1].set_title("Offline estimates at 5% exploration"); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "figures", "off_policy_eval.png"), bbox_inches="tight")


if __name__ == "__main__":
    main()
