"""Run the SQL on a mock auth log and check it reproduces the known training rows, with no leakage."""
import os, sys, unittest
import _paths
import pandas as pd
sys.path.insert(0, os.path.join(_paths.ROOT, "production", "sql"))
from mock_db import build

SQL = open(os.path.join(_paths.ROOT, "production", "sql", "01_training_table.sql")).read()
CSV = os.path.join(_paths.ROOT, "data", "sample_declines.csv")


class TrainingTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = build(CSV)
        cls.out = pd.read_sql_query(SQL, cls.con)
        cls.out["decline_ts"] = pd.to_datetime(cls.out["decline_ts"])
        cls.src = pd.read_csv(CSV, parse_dates=["decline_ts"]).reset_index(drop=True)
        cls.src["decline_id"] = [f"d{i}" for i in range(len(cls.src))]

    def test_one_row_per_retry_including_earlier_failed_retries(self):
        # every retry in a chain is a training example: a chain with p prior failed retries yields p+1 rows
        expected = int((self.src.prior_retries + 1).sum())
        self.assertEqual(len(self.out), expected)
        per_chain = self.out.groupby("decline_id").size()
        exp_chain = self.src.set_index("decline_id").prior_retries + 1
        self.assertTrue((per_chain.sort_index() == exp_chain.sort_index()).all())

    def test_columns_reproduce_known_rows(self):
        # the target retry of each chain is the one whose decline time equals the sample's decline_ts
        m = self.out.merge(self.src, on=["decline_id", "decline_ts"], suffixes=("_sql", "_src"))
        self.assertEqual(len(m), len(self.src))
        for col in ("decline_code", "merchant_category", "card_type", "is_recurring", "prior_retries",
                    "delay_hours", "retry_success"):
            self.assertTrue((m[col + "_sql"] == m[col + "_src"]).all(), col)
        self.assertTrue(((m.amount_sql - m.amount_src).abs() < 1e-9).all())
        self.assertLessEqual((m.customer_tenure_months_sql - m.customer_tenure_months_src).abs().max(), 1)

    def test_no_leakage(self):
        self.assertTrue((self.out.delay_hours > 0).all())             # retry strictly after the decline
        # prior_retries only counts earlier retries: within a chain it must run 0,1,2,... in time order
        for _, g in self.out.sort_values("decline_ts").groupby("decline_id"):
            self.assertEqual(list(g.prior_retries), list(range(len(g))))
        # tenure is measured at decision time: first_seen must precede the decline
        chk = pd.read_sql_query("""SELECT COUNT(*) AS n FROM customers c JOIN auth_events e ON e.customer_id=c.customer_id
                                   WHERE e.attempt_type='initial' AND e.event_ts < c.first_seen_ts""", self.con)
        self.assertEqual(int(chk.n[0]), 0)

    def test_quality_checks_return_nothing(self):
        self.out.to_sql("training_table", self.con, index=False)
        checks = open(os.path.join(_paths.ROOT, "production", "sql", "02_data_quality_checks.sql")).read()
        code = "\n".join(l for l in checks.splitlines() if not l.strip().startswith("--"))   # drop comments first
        stmts = [x.strip() for x in code.split(";") if x.strip()]
        self.assertEqual(len(stmts), 4)
        for q in stmts:
            self.assertEqual(len(pd.read_sql_query(q, self.con)), 0, q[:80])


if __name__ == "__main__":
    unittest.main()
