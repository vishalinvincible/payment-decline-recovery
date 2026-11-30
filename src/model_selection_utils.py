"""Shared helper: hand-built reason x feature interactions for the logistic benchmark."""
import numpy as np


def with_interactions(X):
    """Give logistic regression a fair shot: hand-built reason x feature interactions."""
    X = X.copy()
    code_cols = [c for c in X.columns if c.startswith("decline_code=")]
    for c in code_cols:
        X[c + "*payday"] = X[c] * X["retry_is_payday"]
        X[c + "*log_delay"] = X[c] * np.log1p(X["delay_hours"])
        X[c + "*log_delay_sq"] = X[c] * np.log1p(X["delay_hours"]) ** 2
        X[c + "*log_amt"] = X[c] * np.log(X["amount"])
        X[c + "*prior"] = X[c] * X["prior_retries"]
        X[c + "*credit"] = X[c] * X["card_type=credit"]
        X[c + "*morning"] = X[c] * ((X["retry_hour"] >= 6) & (X["retry_hour"] <= 10))
    return X
