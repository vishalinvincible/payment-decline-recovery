"""Nightly / hourly batch job: score new declines and write a retry schedule.

  python serving/batch_score.py --input sample/new_declines.csv --output out/schedule.csv \
         --log out/decisions.jsonl --mode shadow

--mode shadow : the ACTIONED schedule is the incumbent fixed schedule; the model's recommendation is
                logged beside it so you can compare outcomes without risk. Start here.
--mode live   : the actioned schedule is the model's recommendation.

Safety behaviour: any scoring error falls back to the incumbent schedule for that row (and is flagged),
business rules always apply, and every decision is logged with model + policy versions.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from decisioning import recommend, fallback
from rules import load_policy
from scorer import TreeModel

OUT_COLS = ["decline_id", "mode", "actioned_action", "actioned_delay_hours", "actioned_retry_at",
            "model_action", "model_delay_hours", "model_retry_at", "model_probability", "model_net_value",
            "reason", "fallback_used", "propensity", "model_version", "policy_version"]


def run(input_csv, output_csv, log_path, model_path, policy_path, mode):
    model, policy = TreeModel(model_path), load_policy(policy_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    n = n_fallback = n_retry = 0
    with open(input_csv) as f, open(output_csv, "w", newline="") as fo, open(log_path, "a") as lg:
        w = csv.DictWriter(fo, fieldnames=OUT_COLS); w.writeheader()
        for row in csv.DictReader(f):
            did = row.get("decline_id")
            try:
                m = recommend(row, model, policy, decline_id=did)
            except Exception as e:                     # never let one bad row stop the batch
                m = fallback(row, policy, did, error=type(e).__name__)
            inc = fallback(row, policy, did)           # incumbent schedule for the same row
            act = m if mode == "live" else inc
            w.writerow({"decline_id": did, "mode": mode, "actioned_action": act["action"],
                        "actioned_delay_hours": act["retry_delay_hours"], "actioned_retry_at": act["retry_at"],
                        "model_action": m["action"], "model_delay_hours": m["retry_delay_hours"],
                        "model_retry_at": m["retry_at"],
                        "model_probability": None if m["probability"] is None else round(m["probability"], 4),
                        "model_net_value": None if m["net_value"] is None else round(m["net_value"], 3),
                        "reason": m["reason"], "fallback_used": int(m["fallback_used"]),
                        "propensity": round(m["propensity"], 6), "model_version": m["model_version"],
                        "policy_version": m["policy_version"]})
            lg.write(json.dumps({"input": row, "model_decision": m, "incumbent_decision": inc, "mode": mode},
                                default=str) + "\n")
            n += 1; n_fallback += m["fallback_used"]; n_retry += (act["action"] == "retry")
    print(f"scored {n} declines | mode={mode} | retries scheduled={n_retry} | fallbacks={n_fallback} "
          f"| model={model.version} | policy={policy.version}")
    return n, n_fallback


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", os.path.join(here, "..", "..", "docs", "model.json")))
    ap.add_argument("--policy", default=os.environ.get("POLICY_PATH"))
    ap.add_argument("--mode", choices=["shadow", "live"], default="shadow")
    a = ap.parse_args()
    run(a.input, a.output, a.log, a.model, a.policy, a.mode)
