"""
Synthetic card-decline simulator for the Payment Decline Recovery Predictor.

Every decline gets ONE retry at some delay (hours after the original decline).
The label is whether that retry was approved.

All relationships below are ASSUMPTIONS written to mimic well-known payments
behaviour (payday effects on insufficient funds, fast recovery of issuer
outages, near-zero recovery on hard declines). They are not real issuer data.
Because the true retry-success probability is known for any (transaction, delay)
pair, the project can evaluate a retry *policy* honestly via simulation.
"""
import numpy as np
import pandas as pd

DECLINE_CODES = {
    "insufficient_funds": "51 - Insufficient funds",
    "do_not_honor": "05 - Do not honor (generic soft decline)",
    "issuer_unavailable": "91 - Issuer or switch unavailable",
    "exceeds_limit": "61 - Exceeds withdrawal / credit limit",
    "cvv_mismatch": "N7 - CVV2 mismatch",
    "expired_card": "54 - Expired card",
    "lost_stolen": "41/43 - Lost or stolen card",
    "suspected_fraud": "59 - Suspected fraud",
}
CODE_PROBS = [0.27, 0.26, 0.09, 0.08, 0.07, 0.10, 0.03, 0.10]
MERCHANTS = ["subscription", "ecommerce", "travel", "gaming", "utilities"]
MERCHANT_PROBS = [0.34, 0.30, 0.10, 0.10, 0.16]
CARD_TYPES = ["credit", "debit", "prepaid"]
CARD_PROBS = [0.52, 0.40, 0.08]

# candidate retry delays (hours) the recommender chooses among
CANDIDATE_DELAYS = [1, 3, 6, 12, 24, 48, 72, 120, 168, 336]
# the naive historical policy used to generate training retries
LOG_DELAY_WEIGHTS = [0.05, 0.05, 0.08, 0.10, 0.30, 0.10, 0.12, 0.05, 0.12, 0.03]

PAYDAY_DOMS = {1, 2, 15, 16, 30, 31}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def add_time_features(df):
    """Derive retry-time features from decline timestamp + delay."""
    retry_ts = df["decline_ts"] + pd.to_timedelta(df["delay_hours"], unit="h")
    df["decline_hour"] = df["decline_ts"].dt.hour
    df["decline_dow"] = df["decline_ts"].dt.dayofweek
    df["decline_dom"] = df["decline_ts"].dt.day
    df["retry_hour"] = retry_ts.dt.hour
    df["retry_dow"] = retry_ts.dt.dayofweek
    df["retry_dom"] = retry_ts.dt.day
    df["retry_is_payday"] = df["retry_dom"].isin(PAYDAY_DOMS).astype(int)
    return df


def true_logit(df):
    """Ground-truth logit of retry approval. df must already have time features."""
    code = df["decline_code"].values
    d = df["delay_hours"].values.astype(float)
    amt = np.log(df["amount"].values / 50.0)
    credit = (df["card_type"].values == "credit").astype(float)
    debit = (df["card_type"].values == "debit").astype(float)
    prepaid = (df["card_type"].values == "prepaid").astype(float)
    recurring = df["is_recurring"].values.astype(float)
    tenure = np.minimum(df["customer_tenure_months"].values, 60) / 12.0
    prior = df["prior_retries"].values.astype(float)
    payday = df["retry_is_payday"].values.astype(float)
    rh = df["retry_hour"].values
    morning = ((rh >= 6) & (rh <= 10)).astype(float)
    night = ((rh >= 0) & (rh <= 4)).astype(float)

    z = np.zeros(len(df))

    m = code == "insufficient_funds"
    z[m] = (-1.1 + 1.4 * payday[m] + 0.35 * morning[m] - 0.55 * amt[m]
            + 0.7 * credit[m] - 0.5 * prepaid[m] - 0.15 * debit[m]
            + 0.25 * np.log1p(d[m]) / np.log(337) * 2.0
            - 0.45 * prior[m] + 0.10 * tenure[m])

    m = code == "do_not_honor"
    z[m] = (-1.5 + 0.4 * credit[m] - 0.35 * amt[m] + 0.45 * recurring[m]
            + 0.12 * tenure[m] - 0.55 * prior[m]
            + 0.5 * np.exp(-((np.log(d[m] + 1) - np.log(25)) ** 2) / 1.2)
            - 0.25 * night[m])

    m = code == "issuer_unavailable"
    z[m] = (2.4 - 0.012 * np.minimum(d[m], 120) - 0.1 * prior[m]
            - 0.1 * amt[m] + 0.05 * tenure[m])

    m = code == "exceeds_limit"
    z[m] = (-1.9 + 0.9 * credit[m] - 0.7 * amt[m]
            + 0.9 * np.log1p(d[m]) / np.log(337) * 2.0
            + 0.5 * payday[m] - 0.5 * prior[m])

    m = code == "cvv_mismatch"
    z[m] = -3.0 + 0.7 * recurring[m] - 0.9 * prior[m] - 0.2 * amt[m]

    m = code == "expired_card"
    z[m] = -5.0 + 0.2 * recurring[m]

    m = code == "lost_stolen"
    z[m] = np.full(m.sum(), -6.5)

    m = code == "suspected_fraud"
    z[m] = -3.6 - 0.5 * amt[m] - 0.6 * prior[m] + 0.3 * tenure[m]

    # merchant category shift (applies to all soft/hard declines)
    mc = df["merchant_category"].values
    z += np.where(mc == "subscription", 0.3, 0.0)
    z += np.where(mc == "utilities", 0.2, 0.0)
    z += np.where(mc == "gaming", -0.3, 0.0)
    z += np.where(mc == "travel", -0.4, 0.0)
    return z


def true_prob(df):
    return _sigmoid(true_logit(df))


def generate(n=200_000, seed=7):
    rng = np.random.default_rng(seed)
    codes = rng.choice(list(DECLINE_CODES), size=n, p=CODE_PROBS)
    merch = rng.choice(MERCHANTS, size=n, p=MERCHANT_PROBS)
    card = rng.choice(CARD_TYPES, size=n, p=CARD_PROBS)

    base_amt = {"subscription": 18, "ecommerce": 55, "travel": 380,
                "gaming": 25, "utilities": 95}
    med = np.array([base_amt[m] for m in merch], dtype=float)
    amount = np.clip(med * rng.lognormal(0, 0.7, n), 1, 5000).round(2)

    recurring = ((merch == "subscription") | (merch == "utilities")
                 | (rng.random(n) < 0.08)).astype(int)
    tenure = rng.gamma(2.0, 14.0, n).astype(int)
    prior = rng.choice([0, 1, 2, 3], size=n, p=[0.62, 0.23, 0.10, 0.05])

    start = pd.Timestamp("2025-01-01")
    decline_ts = start + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, n), unit="m")
    delay = rng.choice(CANDIDATE_DELAYS, size=n, p=LOG_DELAY_WEIGHTS)

    df = pd.DataFrame({
        "decline_ts": decline_ts,
        "decline_code": codes,
        "amount": amount,
        "merchant_category": merch,
        "card_type": card,
        "is_recurring": recurring,
        "customer_tenure_months": tenure,
        "prior_retries": prior,
        "delay_hours": delay,
    })
    df = add_time_features(df)
    p = true_prob(df)
    df["retry_success"] = (rng.random(n) < p).astype(int)
    return df.sort_values("decline_ts").reset_index(drop=True), p


if __name__ == "__main__":
    df, p = generate()
    df.to_csv("synthetic_declines.csv", index=False)
    print(df.shape, "overall retry success: %.3f" % df.retry_success.mean())
    print(df.groupby("decline_code").retry_success.agg(["mean", "size"]).round(3))
