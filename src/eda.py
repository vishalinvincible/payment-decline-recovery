"""Exploratory data analysis. Uses the TRAINING window only, so nothing we learn
here (or later decide to engineer) is informed by validation or test data.

Run:  python src/eda.py      ->  docs/figures/eda_*.png  and  reports/eda_summary.json
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common
import simulator as sim

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
REP = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(OUT, exist_ok=True); os.makedirs(REP, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
TEAL, GREY, RED = "#0b6e6e", "#9aa6b5", "#b42318"

df = common.load()
train, val, test = common.split(df)
d = train.copy()
y = "retry_success"
LABEL = {k: v.split(" - ")[1].split(" (")[0] for k, v in sim.DECLINE_CODES.items()}


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)


summary = {}

# ---- 0. data quality ----
summary["rows"] = {"train": len(train), "validation": len(val), "test": len(test)}
summary["missing_values"] = int(d.isna().sum().sum())
summary["overall_retry_success"] = round(float(d[y].mean()), 4)
summary["amount_quantiles"] = {str(q): round(float(d.amount.quantile(q)), 2) for q in (.01, .25, .5, .75, .99)}
summary["duplicate_rows"] = int(d.duplicated().sum())

# ---- 1. mix of decline reasons and recovery rate ----
g = d.groupby("decline_code")[y].agg(["mean", "size"]).sort_values("mean")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1]})
ax[0].barh([LABEL[c] for c in g.index], g["size"] / g["size"].sum() * 100, color=GREY)
ax[0].set_title("Share of declines (%)"); ax[0].set_xlabel("% of declines")
ax[1].barh([LABEL[c] for c in g.index], g["mean"] * 100, color=TEAL)
ax[1].axvline(d[y].mean() * 100, color=RED, ls="--", lw=1); ax[1].text(d[y].mean() * 100 + 1, 0.1, "overall", color=RED, fontsize=8)
ax[1].set_title("Retry approval rate (%)"); ax[1].set_xlabel("% of retries approved"); ax[1].set_yticklabels([])
save(fig, "eda_1_mix_and_recovery.png")
summary["recovery_by_code"] = {k: round(float(v), 4) for k, v in g["mean"].items()}

# ---- 2. recovery vs retry delay, by code ----
soft = ["insufficient_funds", "do_not_honor", "issuer_unavailable", "exceeds_limit"]
fig, ax = plt.subplots(figsize=(7.5, 4))
cols = [TEAL, "#d98e04", "#6d5bd0", "#b42318"]
for c, col in zip(soft, cols):
    r = d[d.decline_code == c].groupby("delay_hours")[y].mean()
    ax.plot(range(len(r)), r.values * 100, marker="o", color=col, label=LABEL[c])
ax.set_xticks(range(len(sim.CANDIDATE_DELAYS)))
ax.set_xticklabels([f"{h}h" if h < 24 else f"{h//24}d" for h in sim.CANDIDATE_DELAYS])
ax.set_xlabel("Delay before retry"); ax.set_ylabel("Approval rate (%)")
ax.set_title("Timing matters, and differently for each decline reason"); ax.legend(frameon=False, fontsize=8)
save(fig, "eda_2_delay_by_code.png")

# ---- 3. payday effect (insufficient funds) ----
f = d[d.decline_code == "insufficient_funds"]
r = f.groupby("retry_dom")[y].mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(r.index, r.values, color=[TEAL if k in sim.PAYDAY_DOMS else GREY for k in r.index])
ax.set_xlabel("Day of month the retry lands on"); ax.set_ylabel("Approval rate (%)")
ax.set_title("Insufficient funds: retries near payday recover far more (teal = payday window)")
save(fig, "eda_3_payday_effect.png")
pay = f.groupby("retry_is_payday")[y].mean()
summary["insufficient_funds_payday_lift_pts"] = round(float((pay[1] - pay[0]) * 100), 1)

# ---- 4. card type x decline reason heatmap ----
h = d.pivot_table(index="decline_code", columns="card_type", values=y, aggfunc="mean").loc[list(sim.DECLINE_CODES)] * 100
fig, ax = plt.subplots(figsize=(5.4, 4))
im = ax.imshow(h.values, cmap="Greens", aspect="auto", vmin=0, vmax=100); ax.grid(False)
ax.set_xticks(range(3)); ax.set_xticklabels(h.columns); ax.set_yticks(range(len(h))); ax.set_yticklabels([LABEL[c] for c in h.index])
for i in range(h.shape[0]):
    for j in range(h.shape[1]):
        ax.text(j, i, f"{h.values[i, j]:.0f}", ha="center", va="center", fontsize=8, color="black")
ax.set_title("Approval rate (%) by reason and card type"); fig.colorbar(im, ax=ax, shrink=.8)
save(fig, "eda_4_card_type_heatmap.png")

# ---- 5. amount, prior retries, recurring ----
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
d["amt_bin"] = pd.qcut(d.amount, 8, duplicates="drop")
a = d.groupby("amt_bin", observed=True)[y].mean() * 100
ax[0].plot(range(len(a)), a.values, marker="o", color=TEAL); ax[0].set_title("Larger amounts recover less")
ax[0].set_xlabel("Amount octile (low to high)"); ax[0].set_ylabel("Approval rate (%)")
p = d.groupby("prior_retries")[y].mean() * 100
ax[1].bar(p.index.astype(str), p.values, color=TEAL); ax[1].set_title("Each failed retry lowers the odds"); ax[1].set_xlabel("Failed retries so far")
rc = d.groupby("is_recurring")[y].mean() * 100
ax[2].bar(["One-time", "Recurring"], rc.values, color=[GREY, TEAL]); ax[2].set_title("Recurring billing recovers more")
save(fig, "eda_5_amount_prior_recurring.png")

# ---- 6. hour of retry, insufficient funds ----
hr = f.groupby("retry_hour")[y].mean() * 100
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(hr.index, hr.values, color=TEAL, marker="o", ms=3)
ax.axvspan(6, 10, color=TEAL, alpha=.12); ax.set_xlabel("Hour of retry (local)"); ax.set_ylabel("Approval rate (%)")
ax.set_title("Insufficient funds: early-morning retries do better (shaded)")
save(fig, "eda_6_hour_of_day.png")

# ---- 7. class balance and the logged retry schedule ----
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(["Declined again", "Approved"], [(1 - d[y].mean()) * 100, d[y].mean() * 100], color=[GREY, TEAL]); ax[0].set_title("Outcome balance (%)")
dl = d.delay_hours.value_counts(normalize=True).reindex(sim.CANDIDATE_DELAYS) * 100
ax[1].bar([f"{h}h" if h < 24 else f"{h//24}d" for h in dl.index], dl.values, color=GREY)
ax[1].set_title("Historical retry schedule (% of retries)")
save(fig, "eda_7_balance_and_schedule.png")
summary["logged_delay_share_pct"] = {int(k): round(float(v), 1) for k, v in dl.items()}

json.dump(summary, open(os.path.join(REP, "eda_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
