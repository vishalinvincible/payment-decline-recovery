"""Sample size and duration for the live A/B test: model-picked retry timing vs the fixed schedule.

Randomize by CUSTOMER (or subscription), not by decline, so one customer's retries never land in both arms.
That clustering inflates variance by the design effect  DEFF = 1 + (m - 1) * rho,
where m = average declines per customer in the test window and rho = within-customer correlation of outcomes.

Every input below is a placeholder. Replace it with your own volumes and, if you can, estimate rho from
history (the intraclass correlation of approval outcomes within customer).

Run:  python production/experiments/ab_test_design.py
"""
import math
import numpy as np
from scipy.stats import norm


def n_per_arm(p_control, lift, alpha=0.05, power=0.80, deff=1.0):
    """Two-sided test on two proportions; returns declines needed PER ARM (after clustering inflation)."""
    p1, p2 = p_control, p_control + lift
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return n * deff


def simulated_power(p_control, lift, n, trials=4000, alpha=0.05, seed=0):
    """Monte Carlo check of the formula (no clustering)."""
    rng = np.random.default_rng(seed)
    a = rng.binomial(n, p_control, trials) / n
    b = rng.binomial(n, p_control + lift, trials) / n
    pbar = (a + b) / 2
    z = (b - a) / np.sqrt(2 * pbar * (1 - pbar) / n)
    return float((np.abs(z) > norm.ppf(1 - alpha / 2)).mean())


if __name__ == "__main__":
    P_CONTROL = 0.35            # recovery rate of the fixed schedule (from the offline evaluation)
    DECLINES_PER_WEEK = 6000    # eligible soft declines per week, both arms combined  (PLACEHOLDER)
    M, RHO = 1.5, 0.05          # declines per customer in the window, within-customer correlation (PLACEHOLDERS)
    DEFF = 1 + (M - 1) * RHO
    MIN_WEEKS = 4               # cover at least one full month so payday effects hit both arms equally

    print(f"control recovery {P_CONTROL:.0%} | {DECLINES_PER_WEEK:,} eligible declines/week | design effect {DEFF:.3f}\n")
    print(f"{'detectable lift':>16} {'declines/arm':>14} {'weeks needed':>14}")
    for lift in (0.01, 0.02, 0.03, 0.05, 0.07):
        n = n_per_arm(P_CONTROL, lift, deff=DEFF)
        weeks = max(MIN_WEEKS, math.ceil(2 * n / DECLINES_PER_WEEK))
        print(f"{lift*100:>13.0f} pt {n:>14,.0f} {weeks:>14}")

    # sanity check of the formula against simulation (no clustering)
    n = n_per_arm(P_CONTROL, 0.03)
    print(f"\ncheck: formula says {n:,.0f}/arm for a 3 pt lift at 80% power; simulated power at that n = "
          f"{simulated_power(P_CONTROL, 0.03, int(n)):.2f}")
    print("\nGuardrail metrics to monitor in the same test (stop early if any breaches its limit):")
    for g in ("issuer approval rate on first attempts", "dispute / chargeback rate", "customer complaints about repeat charges",
              "attempts per recovered payment", "net recovered dollars after fees"):
        print("  -", g)
