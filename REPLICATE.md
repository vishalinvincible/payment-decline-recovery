# Replicate this for your own problem

This repo solves one problem: *given a declined card payment, when should we retry it?* The method is general.
This guide shows how to reuse it for any problem of the same shape, and which file to change at each step.

## 1. Does your problem have this shape?

You are a good fit if **all** of these are true:

1. You make a **repeatable decision about an individual case** (a customer, a payment, an account).
2. You choose among a **small set of actions** you control (when to send, which offer, which channel).
3. You observe an **outcome** afterwards, ideally yes/no (paid, converted, stayed, replied).
4. Different actions work differently for different cases, so a single rule for everyone leaves value behind.
5. Some cases should get **no action at all**.

| Problem | Case | Action choices | Outcome |
|---|---|---|---|
| This project: failed-payment retry | A declined payment | Retry delay (10 options) or none | Retry approved |
| Collections reminder timing | An overdue invoice | Send time / channel | Paid within 7 days |
| Churn-save offers | A customer who clicked "cancel" | Which offer, or none | Still subscribed after 60 days |
| Notification send time | A user | Hour of day to send | Opened or converted |
| Fraud step-up | A risky transaction | Which verification challenge | Completed legitimately |

Poor fit: nothing you can control (pure forecasting), outcomes you can never observe, or one-off decisions with no history.

## 2. Map the vocabulary to your problem

Fill this in first. Everything else follows from it.

| This project | Your problem |
|---|---|
| Declined payment (one row) | ______ |
| Retry delay (the action) | ______ |
| Retry approved (the label) | ______ |
| "Do not retry" | ______ (what does "no action" mean for you?) |
| Fixed 24-hour retry (status quo benchmark) | ______ |
| Hard declines (rules, never retried) | ______ |
| Recovered dollars (business metric) | ______ |

If you cannot fill the status-quo row, find out what the business does today. That is your benchmark.

## 3. Steps, with the file to change at each

### Step 0. Write down the decision (no code)
Decision, action set, outcome and when it is observed, what "no action" means, the business metric (net of cost), hard rules, and the status-quo policy.
Decide **now** how you will pick a winner (metric and tie rule). This repo refined its tie rule after seeing a tie, and the README discloses it. Deciding in advance is cleaner.

### Step 1. Get data
- **You have real logs:** adapt `production/sql/01_training_table.sql` (one row per past action with its outcome, features taken from *before* the action) and `02_data_quality_checks.sql`.
- **You do not:** simulate. Edit `src/simulator.py`:
  - the category lists at the top (`DECLINE_CODES`, `MERCHANTS`, `CARD_TYPES`) and their probabilities,
  - `CANDIDATE_DELAYS`, your list of actions,
  - `true_logit()`, where you encode how outcomes depend on features and on the action,
  - `add_time_features()` if calendar features matter for you,
  - `generate()`, to emit your columns.
  Keep the pattern that `true_prob(df)` can be evaluated for **any** (case, action). That is what lets you score a *policy* in simulation, which real data never allows.
- Be honest in your write-up: simulated results demonstrate a method, not a finding about the world.

### Step 2. Split by time, never at random
`src/common.py`: set `VAL_START` and `TEST_START`, and edit `NUM` / `CATS` (the feature lists) and `design()`. Train on the past, tune on a later window, and touch the test window once at the end.

### Step 3. Explore the data (training window only)
Edit `src/eda.py`. Plots worth making for any version of this problem:
1. Outcome rate by segment, plus segment mix.
2. **Outcome vs action, per segment.** This is where you see that one rule cannot fit all.
3. Calendar effects (day of month, weekday, hour) of the *action* time.
4. Interaction views (heatmaps) of the biggest drivers.
5. Class balance and the **historical action schedule**. If past actions cover few options, your logs cannot teach the others (see Step 8).

### Step 4. Set benchmarks
Constant base rate, segment average (a rules-only approach), the **status-quo policy**, and the oracle if you simulate.
Read the oracle as the best an expected-value policy can do with your features and your action set. It is a simulation-only reference, not an absolute limit (README section 6).

### Step 5. Select a model
`src/model_selection.py` runs five candidates on the validation window and applies a written decision rule. Reuse the structure:
- a plain linear model and a **linear model with hand-built interactions** (a fair test of the simple family),
- a tree ensemble with defaults, then tuned,
- score **both** model metrics (log loss, AUC) **and** the policy outcome, because a better AUC does not always mean a better decision,
- check whether the top models are statistically tied before picking one.

### Step 6. Final fit and one-time test
`src/train_final.py`: refit the chosen configuration on train + validation, score the untouched test window once, then report calibration, policy value against the benchmarks, per-segment gains, and the "do not act" share. Edit the `by_code` section for your segments.

### Step 7. Ship a demo (optional)
`train_final.py` exports the boosted trees to `docs/model.json`. `docs/index.html` scores them in the browser. Edit its `CODES`, `DELAYS`, `PRESETS`, form fields, the `features()` function, and the copy. `tests/check_js_parity.js` must keep passing: it proves the browser matches scikit-learn.
Works for small ensembles. For large models use a server (`production/serving/app.py`).

### Step 8. Plan production (see `production/`)
| Change | File |
|---|---|
| Feature building must mirror `common.design()` | `production/serving/features.py` (parity test checks it) |
| Hard rules, known category levels, cost placeholders | `production/serving/rules.py`, `production/config/policy.json` |
| Economics (value of a success, cost of an action) | `net_value()` in `production/serving/decisioning.py` |
| Schedule and shadow mode | `production/serving/batch_score.py` |
| Exploration rate and offline policy evaluation | `production/experiments/off_policy_eval.py` (edit `RULE`, the status-quo logging rule) |
| A/B sample size | `production/experiments/ab_test_design.py` (set your base rate, volume, clustering) |
| Drift and calibration monitor | `production/monitoring/monitor.py` (edit `NUMERIC`, `CATEGORICAL`) |
| Rollout gates, guardrails, rollback | `production/RUNBOOK.md` |

## 4. Setup and what was tested

Use a project-local virtual environment managed by [uv](https://docs.astral.sh/uv/), so the environment is isolated and exact.

```bash
git clone https://github.com/vishalinvincible/payment-decline-recovery && cd payment-decline-recovery
uv sync                                    # builds .venv from pyproject.toml and uv.lock
uv run python src/eda.py && uv run python src/model_selection.py && uv run python src/train_final.py
node tests/check_js_parity.js              # Node 18+
uv run python -m unittest discover -s production/tests
```

For your own copy:
1. Rename the project and edit the dependency list in `pyproject.toml`. It is the only place dependencies are declared.
2. Add packages with `uv add <package>` (this updates `uv.lock`), never with `pip install`.
3. Commit `pyproject.toml`, `.python-version` and `uv.lock`. The lockfile is what makes your results reproducible.
4. In CI, use `uv sync --locked` so a stale lockfile fails the build.

Notes:
- The author's environment was Python 3.13, scikit-learn 1.9, NumPy 2.5, pandas 3.0, Matplotlib 3.11, SciPy 1.18 and Node 22. The version bounds in `pyproject.toml` are looser minimums that were **not** tested individually, and the lockfile is the reproducible record.
- `train_final.py` exports trees from scikit-learn's private `_predictors` attribute. It may change between versions, which is why the parity tests exist. If they fail after an upgrade, fix the export first.
- LightGBM, XGBoost and SHAP were not available when this was built. If you have them, they are good upgrades (tree export differs, and SHAP replaces permutation importance).
- The scripts are deterministic (fixed seeds) and take a few minutes in total.

## 5. Pitfalls this repo was built to avoid

| Pitfall | What to do instead |
|---|---|
| Random train/test split | Split by time |
| Features that include information from after the decision | Build features from the decision moment only; write the SQL so a retry never sees its own outcome |
| Picking by AUC alone | Also check calibration and the **policy** result |
| Tuning on the test set | Tune on a validation window; test once |
| Training only on a business rule's logs | Add a small randomized exploration slice (README section 9, `production/README.md`) |
| Two copies of feature logic drifting apart | One definition plus a parity test |
| Trusting the model on unseen inputs | Reject unknown levels and out-of-range values before scoring |
| Unpinned, shared Python environment | A project `.venv` from `uv sync` plus a committed `uv.lock` |
| Calling simulated results real | Say "synthetic" in the title block of the README and on the demo page |

## 6. Before you publish it

- No real customer, issuer or company data anywhere in the repo (including the sample CSV and any history).
- No secrets, tokens or internal URLs in code, configs or the commit history.
- Say plainly that the data is synthetic, and list what the simulator assumes.
- Add a licence file that fits how you want others to reuse the work.
- Replace placeholder costs, thresholds and URLs, and write down the limitations.

## 7. If you use an AI coding assistant

Give it this guide and the repo, then something like:

> Read `REPLICATE.md` and `README.md`. My problem: [one paragraph using the table in section 2]. Reuse the structure of this repo. Start with Step 0: ask me for anything missing about the decision, action set, outcome and status-quo policy. Then adapt `src/simulator.py` or the SQL, keep the time-based split, keep the parity tests passing, and report results against the status-quo benchmark. Flag anything synthetic.
