# Payment Decline Recovery Predictor

**When a card payment is declined, should you retry it, and when?**
A machine-learning model scores ten possible retry times for each declined transaction and recommends the best one, or recommends not retrying at all.

**Live demo:** `https://vishalinvincible.github.io/payment-decline-recovery/` (see [Deployment](#9-deployment))

![Model selection](docs/figures/model_selection.png)

## Results at a glance

| | Fixed 24h retry (benchmark) | This model | Oracle (best possible timing) |
|---|---|---|---|
| Declines recovered (test period) | 35.1% | **41.4%** | 41.8% |
| Declined dollars recovered | $997K | **$1,236K** (+23.9%) | $1,252K |

- Timing advice is only worth something for *soft* declines. For hard declines (expired, lost or stolen card) the best action is to skip the retry. The model flags 17% of declines as "do not retry," and only 0.8% of those would have been approved.
- **The data is synthetic** (explained in [section 4](#4-data)). The numbers demonstrate the method. They are not a claim about any real issuer or merchant.

---

## Contents
1. [Business problem](#1-business-problem)
2. [Framing the ML problem](#2-framing-the-ml-problem)
3. [Success metrics](#3-success-metrics)
4. [Data](#4-data)
5. [Exploratory data analysis](#5-exploratory-data-analysis)
6. [Benchmarks](#6-benchmarks)
7. [Model selection: how we landed on the winner](#7-model-selection-how-we-landed-on-the-winner)
8. [Final evaluation](#8-final-evaluation)
9. [Deployment](#9-deployment)
10. [Limitations](#10-limitations)
11. [Reproduce it](#11-reproduce-it)
12. [Repo map](#12-repo-map)
13. [Replicate this for your own problem](REPLICATE.md)

---

## 1. Business problem

Every merchant that charges cards sees declines. Many are not final:

- **Soft declines** can succeed later. The customer was short on funds this morning, the issuer's system was down, or a limit reset.
- **Hard declines** will not succeed however many times you try: a closed account, an expired card, a card reported lost or stolen.

For subscription and recurring-billing businesses, a failed payment that is never recovered becomes *involuntary churn*: the customer leaves without having decided to. Recovering even a few more percent of declined payments is real revenue.

Retrying has costs, so "retry everything, immediately, many times" is not the answer:

- Each attempt can carry processing fees.
- Card networks and regulators limit how often a declined payment can be retried.
- Repeated failures can hurt the merchant's standing with issuers.
- Customers get frustrated by repeated failed charges.

Most teams settle on a fixed schedule, for example "retry after 24 hours, then 3 days." The question this project asks is whether a model can do better than one schedule for everybody.

## 2. Framing the ML problem

For a declined transaction with features **x** and a candidate retry delay **d**:

> **P(approved | x, d)**, the probability a retry sent *d* hours after the decline is approved.

The model is a binary classifier trained on past retries. The decision layer wraps it:

1. Score the same transaction at ten delays: 1h, 3h, 6h, 12h, 1d, 2d, 3d, 5d, 7d, 14d.
2. Recommend the delay with the highest probability.
3. If even the best probability is below 3%, recommend **no retry** and a request for a new payment method.

The model predicts a probability. The *policy* built on top of it creates the business value, so we evaluate both.

## 3. Success metrics

| Level | Metric | Why |
|---|---|---|
| Business | **Recovery rate** and **recovered dollars** under each retry policy | What the business cares about |
| Model (ranking) | ROC-AUC, PR-AUC | Can it order retries from likely to unlikely? |
| Model (probabilities) | **Log loss**, Brier score, calibration | The app compares probabilities across delays and against a 3% cutoff, so they must be trustworthy, not just well-ordered |

**Selection metric:** validation log loss, for the reason in the last row.

## 4. Data

There is no public dataset of card declines and retries, because issuer responses are confidential. So the data is **simulated** (`src/simulator.py`, 200,000 declines across one year, fixed seed).

Each row is one declined payment that was retried once. The label is whether the retry was approved.

| Field | Meaning |
|---|---|
| `decline_code` | One of 8 reasons: insufficient funds (51), do not honor (05), issuer unavailable (91), exceeds limit (61), CVV mismatch, expired card (54), lost/stolen (41/43), suspected fraud (59) |
| `amount`, `merchant_category`, `card_type` | Transaction details (5 merchant types, credit/debit/prepaid) |
| `is_recurring`, `customer_tenure_months`, `prior_retries` | Customer and billing history |
| `decline_ts`, `delay_hours` | When it was declined and how long until the retry |
| `retry_hour`, `retry_dow`, `retry_dom`, `retry_is_payday` | Calendar features of the **retry** time (derived) |
| `retry_success` | **Label.** 1 if the retry was approved |

**What the simulator assumes** (written to mirror well-known payments behavior, not measured from real data):

- Issuer outages clear quickly, so early retries work and later ones decay.
- Insufficient-funds retries do better when they land near payday and in the early morning.
- Limit declines improve as time passes.
- Hard declines almost never recover.
- Bigger amounts, more failed retries, and prepaid cards lower the odds; recurring billing and longer tenure raise them.

Because the true approval probability is known for any transaction and delay, we can evaluate a retry *policy* by simulation, which is impossible with real logs, where we observe only the single retry that was actually sent.

**Time-based split** (never shuffled, so the model is always tested on a future it has not seen):

| Window | Dates | Rows | Use |
|---|---|---|---|
| Train | Jan 1 – Jul 31 | 116,178 | Fit models, EDA |
| Validation | Aug 1 – Oct 14 | 41,334 | Compare models, tune |
| Test | Oct 15 – Dec 31 | 42,488 | Scored once, at the end |

## 5. Exploratory data analysis

EDA uses the **training window only** (`src/eda.py`), so nothing we engineer is informed by validation or test data. Data quality is clean: no missing values, no duplicate rows, a 33.8% overall approval rate (a mildly imbalanced target, which is fine for a probability model). Amounts are right-skewed (median $41, 99th percentile $945).

### Decline reason dominates
![Mix and recovery](docs/figures/eda_1_mix_and_recovery.png)

Approval rates range from 0.1% (lost/stolen) to 86% (issuer unavailable). Decline reason alone explains a lot, and it is the benchmark in [section 6](#6-benchmarks).

### Timing matters, and differently for each reason
![Delay by code](docs/figures/eda_2_delay_by_code.png)

- Issuer-unavailable declines recover fastest if retried within hours and decay after a few days.
- Limit declines keep improving the longer you wait.
- Generic "do not honor" declines peak around one day.
- A single schedule cannot be right for all of these. This is the opening for a model.

### Payday effect
![Payday effect](docs/figures/eda_3_payday_effect.png)

For insufficient-funds declines, a retry that lands on the 1st–2nd, 15th–16th or 30th–31st is approved about 27 points more often. This is a *retry-time* calendar feature, which is why the dataset derives `retry_dom` and `retry_is_payday` from the decline time plus the delay.

### Other signals
![Card heatmap](docs/figures/eda_4_card_type_heatmap.png)
![Amount, prior retries, recurring](docs/figures/eda_5_amount_prior_recurring.png)
![Hour of day](docs/figures/eda_6_hour_of_day.png)

- Credit cards recover insufficient-funds and limit declines more than debit or prepaid.
- Larger amounts recover less. Every failed retry lowers the odds. Recurring billing recovers more.
- Early-morning retries do better for insufficient funds.

### A warning the EDA surfaces
![Balance and schedule](docs/figures/eda_7_balance_and_schedule.png)

The historical retry schedule is lumpy: 30% of retries went out at 24 hours and under 3% at 14 days. In real logs, outcomes at delays nobody tried are unobserved, so a model can only learn what the old schedule explored. See [limitations](#10-limitations).

**Features engineered from the EDA:** retry hour, day of week, day of month and a payday-window flag (all computed at the *retry* time), plus one-hot encodings of reason, card type and merchant type. 28 features in total.

## 6. Benchmarks

A model needs something to beat. We use two kinds.

**Prediction benchmarks** (what a model must beat to justify its existence):

| ID | Benchmark | What it represents |
|---|---|---|
| B0 | Constant base rate | Knowing nothing: always predict 34% |
| B1 | **Decline-code average** | What a rules-based team would do: look up the approval rate for the decline reason. Needs no ML. |

**Business benchmark** (what the *decision* must beat):

| Policy | Recovery (validation) |
|---|---|
| **Fixed 24h retry for everything** | **35.0%** |
| Oracle: pick the truly best delay for each decline | 41.7% (best possible with these features and these ten delays) |

The fixed 24-hour retry is the realistic status quo. The gap between 35.0% and 41.7% is the **prize on the table**.

**What "oracle" means, and does not mean.** The oracle is a reference policy that knows the *true* approval probability of every decline at every one of the ten delays and always picks the highest. It is only possible here because the data is simulated, so the true probabilities are known. Real data never provides them.

- It is the best an *expected-value* policy can do using these features and these ten delays. No such policy can beat it on average.
- It is not clairvoyant. It knows the odds, not which individual retries will succeed, so its AUC of 0.869 is limited by randomness.
- It is not an absolute limit. A finer delay grid (for example "6 a.m. on payday") or more informative features could score higher, and in any single sample a policy can beat it by luck.

The model's progress is best read as a share of the achievable gain: it gets 6.3 of a possible 6.7 points over the fixed 24-hour retry (about 94%) on the test period.

## 7. Model selection: how we landed on the winner

### The candidates

| ID | Model | Why it is in the race |
|---|---|---|
| M1 | Logistic regression | Simple, fast, interpretable linear baseline |
| M2 | Logistic regression + hand-built interactions | Fair test for the linear family: we give it reason × payday, reason × delay, reason × amount and more |
| M3 | Random forest | Strong non-linear baseline, little tuning needed |
| M4 | Gradient boosting, defaults | Usually the best on tabular data |
| M5 | Gradient boosting, tuned | 14-config random search, scored on the validation window |

All use the same features and are fit on the training window only. (Installing LightGBM or XGBoost was not possible in the build environment, so scikit-learn's histogram gradient boosting stands in. It is the same algorithm family.)

### Validation results

| Model | AUC | Log loss | Brier | Policy recovery |
|---|---|---|---|---|
| B0 Constant base rate | 0.500 | 0.6401 | 0.2240 | n/a |
| B1 Decline-code average | 0.782 | 0.4905 | 0.1676 | n/a |
| M1 Logistic regression | 0.851 | 0.4449 | 0.1473 | 37.6% |
| M2 Logistic + hand-built interactions | 0.863 | **0.4282** | 0.1412 | 41.4% |
| M3 Random forest | 0.860 | 0.4328 | 0.1426 | 40.4% |
| M4 Gradient boosting (defaults) | 0.862 | 0.4292 | 0.1415 | n/a |
| M5 Gradient boosting (tuned) | 0.862 | 0.4285 | 0.1413 | 41.2% |

### How the story unfolds

1. **Any model beats the benchmarks by a wide margin.** Even the plain logistic regression cuts log loss from 0.49 (decline-code average) to 0.44 and lifts policy recovery above the fixed-24h schedule.
2. **Plain logistic regression leaves value behind** (37.6% policy recovery vs 41%+). The relationships are not additive: the payday effect applies only to some decline reasons, and delay helps some reasons and hurts others.
3. **Random forest improves** but is the weakest non-linear model here.
4. **Gradient boosting reaches the top tier with no manual feature interactions.** Tuning (14 random configurations) took log loss from 0.4292 to 0.4285, a small gain.
5. **M2 is numerically best, and the margin is noise.** A logistic regression to which we hand-fed the right interactions beats tuned boosting by 0.0003 log loss. A paired bootstrap on validation rows gives a 95% interval of −0.0005 to +0.0012 for that gap, which includes zero. Statistically it is a tie.

### The decision rule, and a disclosure

The rule coded in `src/model_selection.py`:

1. The best model is the one with the lowest validation log loss.
2. Any model whose bootstrap interval for the gap to the best includes zero is **tied** with it.
3. Among tied models, prefer the one that **finds interactions by itself** over one that needs them written by hand.

**Transparency note:** steps 2 and 3 were added after the first run showed the M2 vs M5 tie. The reasoning behind step 3 is below, but a reader should know the rule was refined with the result in view.

**Why tuned gradient boosting wins the tie-break:** M2 only works because we told it which interactions to build, and we knew which because *we wrote the simulator*. On real data nobody knows those interactions in advance. Boosting discovers them. In this synthetic world the true process is nearly a logistic model with interactions, so a well-specified linear model ties. On messier real data, I would expect the gap to favor boosting, but that is an expectation, not something shown here.

**Winner: M5, tuned gradient boosting** (`max_depth=3`, `max_leaf_nodes=15`, `min_samples_leaf=400`, `learning_rate=0.12`, early stopping; about 300 trees). Heavy regularization (shallow trees, large leaves) was what the search preferred.

## 8. Final evaluation

The winner is refit on train + validation, then scored **once** on the untouched test window (`src/train_final.py`).

| Model (test) | AUC | PR-AUC | Log loss | Brier |
|---|---|---|---|---|
| Decline-code average | 0.788 | 0.604 | 0.4893 | 0.1668 |
| Logistic regression | 0.855 | 0.739 | 0.4423 | 0.1460 |
| Logistic + hand-built interactions | 0.868 | 0.767 | 0.4237 | 0.1390 |
| **Gradient boosting (this app)** | **0.867** | **0.766** | **0.4239** | **0.1391** |
| Oracle (true probability) | 0.869 | 0.769 | 0.4216 | 0.1383 |

**Calibration:** in every decile of predicted probability, the observed approval rate is within 0.9 points of the prediction, so the probabilities can be taken at face value.

**Business outcome** (test period, 42,488 declines worth $4.22M, scored against true probabilities):

| Retry policy | Recovered | Dollars recovered |
|---|---|---|
| Fixed 1h | 30.6% | $867K |
| Fixed 24h (benchmark) | 35.1% | $997K |
| Fixed 72h | 33.9% | $947K |
| **Model-picked delay** | **41.4%** | **$1,236K** |
| Oracle best delay | 41.8% | $1,252K |

Where the gain comes from:

| Decline reason | Fixed 24h | Model | Typical model delay |
|---|---|---|---|
| Insufficient funds | 47.1% | **65.1%** | 7 days (payday timing) |
| Exceeds limit | 41.2% | **58.3%** | 14 days |
| Issuer unavailable | 89.9% | 91.7% | 6 hours |
| Do not honor | 38.3% | 37.9% | 1 day |
| CVV mismatch, expired, lost/stolen, fraud | ≤ 6.5% | same | n/a (skip) |

The model does not win everywhere. On generic "do not honor" declines, the 24-hour rule is already close to optimal, and the model is 0.4 points *worse*, because picking the maximum of ten noisy estimates occasionally lands on the wrong delay. Nearly all the gain comes from insufficient-funds and limit declines.

**What drives the score** (permutation importance, drop in AUC when a feature is shuffled): decline reason by far, then amount. The interactive page shows the full ranked list.

## 9. Deployment

### Where it runs

**GitHub Pages**, serving the `docs/` folder of this repo as a static website. There is no server to run.

This works because scoring does not need Python. After training, `train_final.py` exports the 295 trees of the boosted model to `docs/model.json` (about 0.3 MB). The page (`docs/index.html`) loads the JSON and walks the trees in JavaScript, so predictions happen in the visitor's browser. Nothing a visitor enters leaves their device.

```
 Python (offline)                              Browser (online)
 simulator → EDA → model selection             docs/index.html
        → train_final.py ──► docs/model.json ──► JavaScript tree scorer
                         └─► docs/results.json   → ten delay scores → recommendation
```

**Correctness check:** `tests/check_js_parity.js` scores 25 held-out rows with the JavaScript scorer and compares against scikit-learn. The maximum difference is about 3e-17. A GitHub Actions workflow (`.github/workflows/ci.yml`) runs it on every push, so the browser model cannot silently drift from the Python model.

### Turn it on

1. Push this repo to GitHub.
2. Repo **Settings → Pages → Build and deployment**: source *Deploy from a branch*, branch `main`, folder `/docs`.
3. After about a minute the site is live at `https://vishalinvincible.github.io/payment-decline-recovery/`.
4. On your personal website, link to it or embed it with an `<iframe>`.

To update the model: re-run `python src/train_final.py`, commit the new `docs/model.json` and `docs/results.json`, and push.

### Alternatives considered

| Option | Good for | Why not the default |
|---|---|---|
| **GitHub Pages, static** (chosen) | Portfolio demo: free, fast, no maintenance, private inputs | The model must be small enough to ship to the browser |
| Streamlit (Community Cloud) | Python-native interactive app | Needs a running server, and cold starts make a portfolio piece feel slow |
| FastAPI on Cloud Run / similar | Real production scoring behind an API | Costs money and needs maintenance, and is overkill for a demo with no live data |

### What production would look like

A merchant system would not use a web page. **A worked, tested implementation of everything below is in [`production/`](production/README.md)**: SQL training table, guardrails, batch scorer with shadow mode and fallback, off-policy evaluation, A/B sizing, monitoring and a rollout runbook. In outline:

- **Scoring service:** a batch job or API call that scores each new decline at all ten delays and writes a "retry at" time to the billing system's scheduler.
- **Compliance layer** in front of the model, enforcing network and regulatory retry limits. The model suggests, rules decide.
- **Exploration:** send a small randomized share of retries at random delays, so the model keeps seeing outcomes at delays the old schedule never tried (see limitations).
- **A/B test:** model-picked timing vs the fixed schedule, measured on recovered dollars and net of fees, before any full rollout.
- **Monitoring:** calibration drift, recovery rate by decline code, share of "do not retry" recommendations, and input drift on issuer mix. Retrain on a schedule.

## 10. Limitations

- **The data is simulated.** Every effect in it is an assumption. The model recovering those effects shows the pipeline works. It does not show these effects exist in your data.
- **The model is close to the oracle because the simulated world is simple.** The oracle is a simulation-only reference (see section 6). Real declines depend on many unobserved things, and real data has no oracle at all, so judge a real model by an A/B test, not by distance to a ceiling.
- **Selection bias in real logs.** Historical retries followed a schedule, so outcomes at unused delays are missing, and the model could mistake the schedule's choices for causal effects. Randomized retry timing is the fix.
- **One retry per row.** The simulator gives each decline a single retry. Real recovery is a sequence, and the best first retry affects the best second one.
- **Costs are not modeled.** The policy maximizes recovery. A production objective would include per-attempt fees and customer friction.
- **Boosting library.** LightGBM, XGBoost and SHAP were not installable here, so the project uses scikit-learn's boosting and permutation importance.
- **Tie-break rule** was refined after seeing the validation results, as disclosed in section 7.

## 11. Reproduce it

The environment is managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` declares the dependencies, `.python-version` pins the interpreter (3.13), and `uv.lock` pins every package to an exact version, so you get the same environment as the author.

```bash
# one-time: install uv  (see https://docs.astral.sh/uv/getting-started/installation/)
git clone https://github.com/vishalinvincible/payment-decline-recovery && cd payment-decline-recovery
uv sync                                         # creates .venv and installs the locked versions

uv run python src/eda.py                        # figures -> docs/figures/eda_*.png
uv run python src/model_selection.py            # benchmarks, tuning, selection -> reports/ + docs/figures/model_selection.png
uv run python src/train_final.py                # refit, test once, export docs/model.json + results.json
node tests/check_js_parity.js                   # browser scorer matches scikit-learn (Node 18+)
uv run python -m unittest discover -s production/tests
```

`uv run` always uses the project's `.venv`, so there is no need to activate it. For the optional real-time API, add `--extra api` to `uv sync`.

Everything is seeded and deterministic. Total runtime is a few minutes on a laptop.

## 12. Repo map

Want to reuse this for a different problem? See **[REPLICATE.md](REPLICATE.md)**.

```
pyproject.toml, uv.lock     dependencies and exact pinned versions (managed with uv)
src/
  simulator.py            synthetic decline data + true approval probability
  common.py               loading, features, time-based split
  eda.py                  exploratory analysis and figures (training window only)
  model_selection.py      benchmarks, candidates, tuning, decision rule
  model_selection_utils.py hand-built interactions for the logistic benchmark
  train_final.py          final fit, test evaluation, policy simulation, web export
docs/                     the deployed site (GitHub Pages root)
  index.html  model.json  results.json  figures/
reports/                  eda_summary.json, model_selection.json, test_results.json
data/sample_declines.csv  3,000-row sample for browsing
tests/check_js_parity.js  JS vs scikit-learn prediction check
production/               path to production: sql/, serving/, experiments/, monitoring/, RUNBOOK.md
.github/workflows/ci.yml  runs the parity check on every push
```
