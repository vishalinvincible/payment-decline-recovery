"""Shared data loading, feature design and time-based splits."""
import numpy as np
import pandas as pd
import simulator as sim

NUM = ["amount", "is_recurring", "customer_tenure_months", "prior_retries",
       "delay_hours", "decline_hour", "decline_dow", "decline_dom",
       "retry_hour", "retry_dow", "retry_dom", "retry_is_payday"]
CATS = {"decline_code": list(sim.DECLINE_CODES),
        "merchant_category": sim.MERCHANTS,
        "card_type": sim.CARD_TYPES}

# Time-based split. Never shuffle: the model must predict a future it has not seen.
VAL_START = pd.Timestamp("2025-08-01")    # tuning / model selection window
TEST_START = pd.Timestamp("2025-10-15")   # final, touched once


def load(n=200_000, seed=7):
    df, _ = sim.generate(n=n, seed=seed)
    return df


def split(df):
    train = df[df.decline_ts < VAL_START]
    val = df[(df.decline_ts >= VAL_START) & (df.decline_ts < TEST_START)]
    test = df[df.decline_ts >= TEST_START]
    return train, val, test


def design(d):
    X = d[NUM].astype(float).copy()
    for c, levels in CATS.items():
        for lv in levels:
            X[f"{c}={lv}"] = (d[c] == lv).astype(float)
    return X
