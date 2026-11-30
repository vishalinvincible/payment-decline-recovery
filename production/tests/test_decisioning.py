import csv, json, os, tempfile, unittest
import _paths
from decisioning import recommend, fallback, explore_pick
from rules import Policy
from scorer import TreeModel
import batch_score

MODEL = TreeModel(_paths.MODEL_PATH)
BASE = json.load(open(os.path.join(_paths.ROOT, "production", "sample", "one_decline.json")))


def rec(**kw):
    r = dict(BASE); r.update(kw); return r


class Rules(unittest.TestCase):
    def test_hard_declines_never_retried(self):
        for code in ("expired_card", "lost_stolen", "suspected_fraud"):
            d = recommend(rec(decline_code=code), MODEL, Policy())
            self.assertEqual((d["action"], d["reason"]), ("no_retry", "rule:hard_decline_code"))
            self.assertIsNone(d["scores"])           # model is not even consulted

    def test_invalid_inputs_blocked(self):
        cases = {"decline_ts": "garbage", "amount": 10**6, "merchant_category": "crypto", "decline_code": "brand_new_code"}
        for k, v in cases.items():
            d = recommend(rec(**{k: v}), MODEL, Policy())
            self.assertEqual(d["action"], "no_retry", k)
        self.assertEqual(recommend(rec(prior_retries=9), MODEL, Policy())["reason"], "rule:max_retries_reached")
        self.assertEqual(recommend(rec(amount=None), MODEL, Policy())["reason"], "invalid_input:missing_amount")


class Decisions(unittest.TestCase):
    def test_payday_timing_found(self):
        d = recommend(BASE, MODEL, Policy())
        self.assertEqual(d["action"], "retry")
        self.assertEqual(d["retry_delay_hours"], 168)                 # lands on Dec 1 payday window
        self.assertEqual(d["retry_at"], "2026-12-01T14:30")
        self.assertGreater(d["probability"], d["scores"][24] + 0.15)

    def test_tiny_low_probability_ticket_is_skipped_on_economics(self):
        d = recommend(rec(decline_code="cvv_mismatch", amount=1.0), MODEL, Policy())
        self.assertEqual((d["action"], d["reason"]), ("no_retry", "low_expected_value"))

    def test_fallback_is_fixed_schedule_and_respects_rules(self):
        f = fallback(BASE, Policy(), "x", error="Boom")
        self.assertEqual((f["retry_delay_hours"], f["fallback_used"]), (24, True))
        self.assertEqual(fallback(rec(decline_code="expired_card"), Policy())["action"], "no_retry")

    def test_versions_present(self):
        d = recommend(BASE, MODEL, Policy())
        self.assertTrue(d["model_version"].startswith("gbm-") and d["policy_version"].startswith("policy-"))


class Exploration(unittest.TestCase):
    def test_deterministic_and_propensity_correct(self):
        delays = [1, 3, 6, 12, 24, 48, 72, 120, 168, 336]; rate = 0.10; best = 168
        self.assertEqual(explore_pick("abc", delays, best, rate), explore_pick("abc", delays, best, rate))
        n, hit = 20000, 0
        for i in range(n):
            d, p = explore_pick(f"id{i}", delays, best, rate)
            hit += d == best
            self.assertAlmostEqual(p, rate / 10 + (0.9 if d == best else 0.0))
        self.assertAlmostEqual(hit / n, rate / 10 + 0.9, delta=0.01)

    def test_exploration_never_picks_negative_value_delay(self):
        pol = Policy(exploration_rate=1.0)           # always explore
        for i in range(300):
            d = recommend(BASE, MODEL, pol, decline_id=f"id{i}")
            self.assertGreater(d["net_value"], 0)


class Batch(unittest.TestCase):
    def test_shadow_mode_actions_incumbent_and_logs_model(self):
        src = os.path.join(_paths.ROOT, "production", "sample", "new_declines.csv")
        with tempfile.TemporaryDirectory() as t:
            out, log = os.path.join(t, "s.csv"), os.path.join(t, "d.jsonl")
            n, fb = batch_score.run(src, out, log, _paths.MODEL_PATH, None, "shadow")
            rows = list(csv.DictReader(open(out)))
            self.assertEqual(len(rows), n); self.assertEqual(len(open(log).read().splitlines()), n)
            for r in rows:
                if r["actioned_action"] == "retry":
                    self.assertEqual(r["actioned_delay_hours"], "24")    # incumbent schedule
            self.assertTrue(any(r["model_delay_hours"] not in ("", "24") for r in rows))   # model differs somewhere


if __name__ == "__main__":
    unittest.main()
