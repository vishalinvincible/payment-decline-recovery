"""Build a small SQLite auth log from the sample data so 01_training_table.sql can be run and tested."""
import sqlite3
from datetime import datetime, timedelta
import pandas as pd

DDL = """
CREATE TABLE auth_events(event_id INTEGER PRIMARY KEY, chain_id TEXT, customer_id TEXT, event_ts TEXT,
  attempt_type TEXT, approved INTEGER, decline_code TEXT, amount REAL, merchant_category TEXT,
  card_type TEXT, is_recurring INTEGER);
CREATE TABLE customers(customer_id TEXT PRIMARY KEY, first_seen_ts TEXT);
"""


def build(sample_csv, con=None):
    con = con or sqlite3.connect(":memory:")
    con.executescript(DDL)
    df = pd.read_csv(sample_csv, parse_dates=["decline_ts"])
    ev, cust, eid = [], [], 1
    for i, r in df.reset_index(drop=True).iterrows():
        cid, chain = f"c{i}", f"d{i}"
        T, p = r.decline_ts.to_pydatetime(), int(r.prior_retries)
        cust.append((cid, (T - timedelta(days=30.4375 * float(r.customer_tenure_months) + p + 0.5)).isoformat(sep=" ")))  # first seen before the chain's first decline
        common = (r.amount, r.merchant_category, r.card_type, int(r.is_recurring))
        # initial decline + p failed retries; the last failure is at T, then the retry we want to learn from
        for k in range(p + 1):
            ts = T - timedelta(hours=24 * (p - k))
            ev.append((eid, chain, cid, ts.isoformat(sep=" "), "initial" if k == 0 else "retry", 0, r.decline_code) + common); eid += 1
        ts = T + timedelta(hours=int(r.delay_hours))
        ev.append((eid, chain, cid, ts.isoformat(sep=" "), "retry", int(r.retry_success),
                   None if r.retry_success else r.decline_code) + common); eid += 1
    con.executemany("INSERT INTO auth_events VALUES (?,?,?,?,?,?,?,?,?,?,?)", ev)
    con.executemany("INSERT INTO customers VALUES (?,?)", cust)
    return con
