# Production path

The main project shows a model and a static demo. This folder shows what it takes to run the same model on real
declines safely: data, scoring, guardrails, experimentation, monitoring and a rollout plan.

```mermaid
flowchart LR
  A[Auth logs] -->|sql/01_training_table.sql| B[Training table]
  B --> C[Train and validate<br/>src/]
  C --> D[(Versioned model artifact)]
  N[New declines] --> R[Rules<br/>serving/rules.py]
  R -->|blocked| X[No retry + reason]
  R -->|allowed| S[Score 10 delays<br/>serving/scorer.py]
  D --> S
  S --> E[Net value + floor<br/>decisioning.py]
  E --> O[Exploration slice]
  O --> Q[Retry schedule]
  Q --> L[(Decision log)]
  L --> M[Monitoring<br/>monitoring/monitor.py]
  M -->|retrain / pause| C
```

## What is in here

| Step to production | File | Status |
|---|---|---|
| Real training data with point-in-time correctness | `sql/01_training_table.sql`, `sql/02_data_quality_checks.sql` | Tested on SQLite with a mock auth log (`tests/test_sql.py`) |
| Guardrails that run before the model | `serving/rules.py`, `config/policy.json` | Tested. **Values are placeholders** |
| Single source of truth for features | `serving/features.py` | Tested for exact parity with training code |
| Scoring without scikit-learn | `serving/scorer.py` | Tested against scikit-learn |
| Decision: rules, model, economics, exploration | `serving/decisioning.py` | Tested |
| Scheduled job with shadow mode and safe fallback | `serving/batch_score.py` | Tested end to end on `sample/new_declines.csv` |
| Real-time API (only if you need it) | `serving/app.py`, `Dockerfile` | **Not run**: FastAPI was not installable where this was built. Test it first |
| Why randomized timing is needed | `experiments/off_policy_eval.py` | Run, results below |
| Sizing the live test | `experiments/ab_test_design.py` | Run, formula checked by simulation |
| Watching it after launch | `monitoring/monitor.py` | Run on a healthy and a drifted week |
| Rollout, gates, rollback, alerts | `RUNBOOK.md` | Written, thresholds are starting points |

## Try it

```bash
# from the repo root, after `uv sync` (see the main README)
uv run python -m unittest discover -s production/tests                      # 18 tests

uv run python production/serving/batch_score.py \
   --input production/sample/new_declines.csv \
   --output /tmp/out/schedule.csv --log /tmp/out/decisions.jsonl --mode shadow

uv run python production/experiments/off_policy_eval.py                      # about 2 minutes
uv run python production/experiments/ab_test_design.py
uv run python production/monitoring/monitor.py --demo

# optional real-time API (untested, see the table above)
uv sync --extra api
uv run uvicorn app:app --app-dir production/serving --port 8080
```

## What the experiments showed

All numbers come from the simulator, where the true approval probability of every decline and delay is known.
Real data never gives you that, which is exactly why the checks matter.

**1. A model trained on logs with no random timing can lose to the rule that produced the logs.**

![Off-policy evaluation](../docs/figures/off_policy_eval.png)

| Exploration rate | True recovery of the model's policy | After paying for the exploration |
|---|---|---|
| 0% | **32.6%** (the business rule that made the log gets 36.2%) | 32.6% |
| 2% | 39.7% | 39.6% |
| 5% | 40.1% | **39.8%** |
| 10% | 40.4% | 39.7% |
| 20% | 40.7% | 39.2% |

With no exploration, the model's own offline "direct method" estimate said 84%. Its true value was 32.6%.
A small randomized slice (2–5%) gives the model the timing variation it needs, and past about 5% the cost of
sending retries at poor times outweighs the extra learning. The sweet spot depends on your data.

**2. Offline estimates screen policies, they do not confirm them.** At 5% exploration the best estimators
(doubly robust, self-normalized IPS) landed within about 1 point of the truth, but the 95% interval for DR was
roughly ±3.5 points on 60,000 logged retries. That is too wide to prove a 4-point lift, so the live A/B test is
still required.

**3. Input drift alone misses real problems.** In the monitoring demo, debit-card insufficient-funds retries
started failing more. Feature PSI stayed near 0.04 (no alert), but calibration by decline code showed 35.5%
observed against 44.0% predicted. Keep both checks.

## Ground rules this code follows

- Rules decide **whether** a retry is allowed. The model only decides **when**.
- Unknown input (new decline code, new card type, out-of-range amount) is rejected and flagged, never silently scored.
- Any scoring error falls back to the incumbent schedule for that row and is logged.
- Every decision is logged with the model version, policy version, scores and the probability of having chosen that delay.
- Exploration is deterministic from the decline id, so it is reproducible and auditable, and it never picks a delay with negative expected value.

## Placeholders you must replace

Retry caps and no-retry codes (check current network and regulatory rules), `attempt_cost` and `friction_cost`,
eligible volume and customer clustering in the A/B calculator, and monitoring thresholds. They are marked in the
code and in `RUNBOOK.md`.
