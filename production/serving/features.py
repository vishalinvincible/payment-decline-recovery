"""Build the model's feature vector from ONE raw decline record. Pure Python, no pandas.

This must stay identical to src/common.py::design(). tests/test_features_parity.py
checks that on real rows, so a change to either side fails CI.
"""
from datetime import datetime, timedelta

PAYDAY_DOMS = {1, 2, 15, 16, 30, 31}

REQUIRED = ["decline_ts", "decline_code", "amount", "merchant_category", "card_type",
            "is_recurring", "customer_tenure_months", "prior_retries"]


def parse_ts(v):
    if isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v).replace("Z", "").replace(" ", "T"))


def time_fields(decline_ts, delay_hours):
    d0 = parse_ts(decline_ts)
    d1 = d0 + timedelta(hours=delay_hours)
    return {
        "decline_hour": d0.hour, "decline_dow": d0.weekday(), "decline_dom": d0.day,
        "retry_hour": d1.hour, "retry_dow": d1.weekday(), "retry_dom": d1.day,
        "retry_is_payday": 1 if d1.day in PAYDAY_DOMS else 0,
    }


def build_features(rec, delay_hours, feature_names):
    """Return the vector in the exact column order the model was trained on."""
    v = {
        "amount": float(rec["amount"]),
        "is_recurring": float(int(rec["is_recurring"])),
        "customer_tenure_months": float(rec["customer_tenure_months"]),
        "prior_retries": float(rec["prior_retries"]),
        "delay_hours": float(delay_hours),
    }
    v.update({k: float(x) for k, x in time_fields(rec["decline_ts"], delay_hours).items()})
    cats = {"decline_code": rec["decline_code"], "merchant_category": rec["merchant_category"],
            "card_type": rec["card_type"]}
    out = []
    for name in feature_names:
        if name in v:
            out.append(v[name])
        else:
            col, level = name.split("=", 1)
            out.append(1.0 if cats[col] == level else 0.0)
    return out
