"""Guardrails that run BEFORE the model. The model only picks timing among retries these rules allow.

Every number here is a placeholder to be set with finance, risk and your acquirer. Network and
regulatory retry limits change, so confirm the current rules before go-live.
"""
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import List

DEFAULT_DELAYS = [1, 3, 6, 12, 24, 48, 72, 120, 168, 336]


@dataclass
class Policy:
    # Declines that must never be retried automatically (customer must update the payment method
    # or the case goes to fraud review). Issuer advice / "do not retry" codes belong here too.
    no_retry_codes: List[str] = field(default_factory=lambda: ["expired_card", "lost_stolen", "suspected_fraud"])
    max_prior_retries: int = 3           # the model has no data beyond this
    amount_min: float = 1.0              # outside the training range the model is not trusted
    amount_max: float = 5000.0
    allowed_delays: List[int] = field(default_factory=lambda: list(DEFAULT_DELAYS))
    # Economics (placeholders). Expected net value of a retry = p*amount - attempt_cost - (1-p)*friction_cost
    attempt_cost: float = 0.15           # fees per attempt
    friction_cost: float = 0.40          # cost of a failed attempt (support contacts, issuer standing, customer annoyance)
    min_probability: float = 0.03        # extra floor so tiny-ticket noise cannot trigger retries
    fallback_delay_hours: int = 24       # the incumbent fixed schedule, used if scoring fails
    exploration_rate: float = 0.0        # share of retries sent at a random allowed delay (see experiments/)

    @property
    def version(self):
        return "policy-" + hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]


def load_policy(path=None):
    if not path:
        return Policy()
    return Policy(**json.load(open(path)))


# The model only knows these levels. An unseen level (a new issuer code, a new card product) would be
# silently scored as "none of the above", so it is rejected and sent for review instead.
KNOWN = {
    "decline_code": {"insufficient_funds", "do_not_honor", "issuer_unavailable", "exceeds_limit",
                     "cvv_mismatch", "expired_card", "lost_stolen", "suspected_fraud"},
    "merchant_category": {"subscription", "ecommerce", "travel", "gaming", "utilities"},
    "card_type": {"credit", "debit", "prepaid"},
}


def check_rules(rec, policy):
    """Return a reason string if the rules forbid a retry, else None."""
    from features import parse_ts
    missing = [k for k in ("decline_ts", "decline_code", "amount", "merchant_category", "card_type",
                           "is_recurring", "customer_tenure_months", "prior_retries") if rec.get(k) in (None, "")]
    if missing:
        return "invalid_input:missing_" + ",".join(missing)
    try:
        parse_ts(rec["decline_ts"]); float(rec["amount"]); int(rec["prior_retries"])
        int(rec["is_recurring"]); float(rec["customer_tenure_months"])
    except (ValueError, TypeError):
        return "invalid_input:unparseable_field"
    for col, levels in KNOWN.items():
        if rec[col] not in levels:
            return f"invalid_input:unknown_{col}"
    if rec["decline_code"] in policy.no_retry_codes:
        return "rule:hard_decline_code"
    if int(rec["prior_retries"]) > policy.max_prior_retries:
        return "rule:max_retries_reached"
    amt = float(rec["amount"])
    if not (policy.amount_min <= amt <= policy.amount_max):
        return "rule:amount_outside_supported_range"
    return None
