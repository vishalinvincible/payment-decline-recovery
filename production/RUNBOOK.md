# Runbook: rolling out and operating the retry-timing model

Owner roles to fill in before go-live: **Model owner** (data science), **Payments ops**, **Risk/fraud**, **Finance**, **Engineering on-call**.

## 1. Rollout stages and go / no-go gates

| Stage | What runs | Exit criteria (all must hold) |
|---|---|---|
| 0. Offline | Training table from SQL, model trained, `tests/` green | Time-based test beats the fixed schedule on the offline policy estimate; calibration error < 0.02; data-quality checks return zero rows |
| 1. Shadow | `batch_score.py --mode shadow` for 2+ weeks. The incumbent schedule is actioned; the model's recommendation is only logged | Zero unhandled failures; fallback rate < 0.5%; every decision logged with versions; recommended-vs-actual comparison reviewed by payments ops and risk |
| 2. Exploration | Set `exploration_rate` to 0.02–0.05 on the **incumbent** schedule (live), so the log gains random timing | Propensities logged for every retry; no breach of guardrails; enough exploration rows per decline type to estimate timing effects |
| 3. A/B | Customers randomized 50/50 to incumbent vs model (`--mode live` for the treatment arm). Size and duration from `experiments/ab_test_design.py`; run at least one full month | Net recovered dollars up with the confidence interval above zero, **and** no guardrail breached |
| 4. Ramp | 10% → 25% → 50% → 100% of eligible traffic, one week per step, keeping a small holdout on the incumbent | Same metrics hold at each step |

**Do not skip stage 2.** `experiments/off_policy_eval.py` shows that a model trained on logs with no random timing can underperform the rule that produced them while its own offline estimate looks excellent.

## 2. Guardrail metrics (stop the test and fall back if breached)

| Metric | Why | Limit (placeholder) |
|---|---|---|
| Issuer approval rate on **first** attempts | Retry behavior can affect how issuers score the merchant | Drop of more than 0.5 pt vs control |
| Dispute / chargeback rate | Retrying at awkward times can trigger disputes | Increase of more than 5% relative |
| Complaints about repeat charges | Customer friction | Any sustained increase |
| Attempts per recovered payment | Fees and network limits | Must not rise vs control |
| Net recovered dollars after fees | The objective | Must be positive and significant |

## 3. Monitoring (weekly job, `monitoring/monitor.py`)

| Signal | Watch | Act | First response |
|---|---|---|---|
| Calibration error, overall | ≥ 0.02 | ≥ 0.04 | Check for an issuer or network change; compare by decline code |
| Observed vs predicted, by decline code (n ≥ 100) | n/a | gap ≥ 5 pts | Pause the model's timing for that code (route to incumbent), investigate, retrain with recent data |
| Feature PSI | ≥ 0.10 | ≥ 0.25 | Check upstream data changes (new codes, new card products) |
| Fallback rate | > 0.5% | > 2% | Scoring errors; check logs by exception type |
| Share of "no retry" | ±5 pts vs 4-week average | ±10 pts | Check rules config and decline-code mapping |

> Lesson from the demo in `monitoring/demo_report.json`: an issuer-behavior change moved outcomes for one decline type while input PSI stayed near 0.04. **Calibration by decline code caught it. Input drift alone did not.** Keep both.

## 4. Failure behavior

- **Scoring error on a row:** that row falls back to the incumbent fixed schedule, flagged `fallback_used=1`, and the batch continues.
- **Model or config cannot load:** the batch job exits non-zero. Scheduler keeps running the incumbent schedule. Page engineering.
- **Rules always win:** hard declines, retry caps, unknown categories and out-of-range amounts never reach the model.
- **Rollback:** set `--mode shadow` (or point `MODEL_PATH` at the previous versioned artifact). No code deploy needed.

## 5. Retraining

Retrain monthly, or sooner on any ACT alert. Each retrain: rebuild the table from SQL, run the data-quality checks, repeat model selection, run `tests/`, ship as a **new versioned artifact**, and go through shadow again if the model family or feature set changed.

## 6. Before go-live: things only you can fill in

- Current card-network and regulatory retry rules for your merchants and regions, encoded in `config/policy.json` (`no_retry_codes`, `max_prior_retries`) and reviewed by compliance.
- Real values for `attempt_cost` and `friction_cost` from finance.
- Real eligible-decline volume and customer clustering for the A/B sizing.
- PCI review: features use tokens, BINs and categories, never card numbers.
