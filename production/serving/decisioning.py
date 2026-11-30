"""Turn one raw decline into a retry decision: rules -> model -> economics -> (optional) exploration."""
import hashlib
from datetime import timedelta

from features import build_features, parse_ts
from rules import check_rules


def net_value(p, amount, policy):
    return p * amount - policy.attempt_cost - (1.0 - p) * policy.friction_cost


def _uniform01(key):
    """Deterministic pseudo-random number in [0,1) from a string, so exploration is reproducible and auditable."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16 ** 12)


def explore_pick(decline_id, delays, best_delay, rate):
    """Epsilon-greedy over delays. Returns (delay, propensity_of_that_delay)."""
    k = len(delays)
    u = _uniform01("explore-flag:" + str(decline_id))
    if u < rate:
        idx = min(int(_uniform01("explore-pick:" + str(decline_id)) * k), k - 1)
        d = delays[idx]
    else:
        d = best_delay
    prop = rate / k + ((1.0 - rate) if d == best_delay else 0.0)
    return d, prop


def recommend(rec, model, policy, decline_id=None):
    """Return a decision dict. Never raises on business-rule blocks; raises only on genuine scoring errors."""
    base = {"decline_id": decline_id, "model_version": model.version, "policy_version": policy.version,
            "fallback_used": False}
    blocked = check_rules(rec, policy)
    if blocked:
        return {**base, "action": "no_retry", "reason": blocked, "retry_delay_hours": None, "retry_at": None,
                "probability": None, "net_value": None, "scores": None, "propensity": 1.0}

    scores = {}
    for d in policy.allowed_delays:
        scores[d] = model.predict_proba(build_features(rec, d, model.feature_names))
    values = {d: net_value(p, float(rec["amount"]), policy) for d, p in scores.items()}
    best = max(values, key=lambda d: (values[d], -d))     # ties -> earliest
    if values[best] <= 0 or scores[best] < policy.min_probability:
        return {**base, "action": "no_retry", "reason": "low_expected_value", "retry_delay_hours": None,
                "retry_at": None, "probability": scores[best], "net_value": values[best],
                "scores": scores, "propensity": 1.0}

    chosen, prop, reason = best, 1.0, "model_best_net_value"
    if policy.exploration_rate > 0 and decline_id is not None:
        # only explore among delays that still have positive expected value, never into losing retries
        ok = [d for d in policy.allowed_delays if values[d] > 0 and scores[d] >= policy.min_probability]
        chosen, prop = explore_pick(decline_id, ok, best, policy.exploration_rate)
        reason = "model_best_net_value" if chosen == best else "exploration"
    retry_at = parse_ts(rec["decline_ts"]) + timedelta(hours=chosen)
    return {**base, "action": "retry", "reason": reason, "retry_delay_hours": chosen,
            "retry_at": retry_at.isoformat(timespec="minutes"), "probability": scores[chosen],
            "net_value": values[chosen], "best_delay_hours": best, "scores": scores, "propensity": prop}


def fallback(rec, policy, decline_id=None, error=None):
    """Incumbent behaviour when the model is unavailable or errors: fixed schedule, rules still apply."""
    blocked = check_rules(rec, policy)
    base = {"decline_id": decline_id, "model_version": None, "policy_version": policy.version,
            "fallback_used": True, "scores": None, "probability": None, "net_value": None, "propensity": 1.0}
    if blocked:
        return {**base, "action": "no_retry", "reason": blocked, "retry_delay_hours": None, "retry_at": None}
    d = policy.fallback_delay_hours
    return {**base, "action": "retry", "reason": "fallback_fixed_schedule" + (":" + error if error else ""),
            "retry_delay_hours": d, "retry_at": (parse_ts(rec["decline_ts"]) + timedelta(hours=d)).isoformat(timespec="minutes")}
