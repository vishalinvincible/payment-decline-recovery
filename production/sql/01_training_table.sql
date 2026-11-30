-- Training table: one row per RETRY of a declined payment, with the outcome as the label.
--
-- Source: auth_events  (one row per authorization attempt)
--   event_id, chain_id (all attempts for the same payment), customer_id, event_ts,
--   attempt_type ('initial' | 'retry'), approved (0/1), decline_code (NULL when approved),
--   amount, merchant_category, card_type, is_recurring
-- Source: customers (customer_id, first_seen_ts)
--
-- Point-in-time rules this query enforces (these are what stop leakage):
--   1. Every feature comes from the decline that PRECEDED the retry (LAG), never from the retry itself.
--   2. Customer tenure is measured at the decline time, not "today".
--   3. prior_retries counts only retries that happened before this one.
--   4. Only retries with an observed outcome are included (pending retries have no label yet).
--   5. The decision timestamp is the decline time. The label is the retry's own result.
--
-- Runs on SQLite (tested in tests/test_sql.py). For Postgres replace julianday(a)-julianday(b) with
-- EXTRACT(EPOCH FROM a-b)/86400, and for BigQuery/Snowflake use TIMESTAMP_DIFF / DATEDIFF.

WITH ordered AS (
    SELECT
        e.*,
        LAG(e.event_ts)    OVER w AS prev_ts,
        LAG(e.approved)    OVER w AS prev_approved,
        LAG(e.decline_code) OVER w AS prev_decline_code,
        SUM(CASE WHEN e.attempt_type = 'retry' THEN 1 ELSE 0 END) OVER (
            PARTITION BY e.chain_id ORDER BY e.event_ts ROWS UNBOUNDED PRECEDING) AS retry_rank
    FROM auth_events e
    WINDOW w AS (PARTITION BY e.chain_id ORDER BY e.event_ts)
)
SELECT
    o.chain_id                                                        AS decline_id,
    o.prev_ts                                                         AS decline_ts,          -- decision time
    o.prev_decline_code                                               AS decline_code,
    o.amount,
    o.merchant_category,
    o.card_type,
    o.is_recurring,
    CAST((julianday(o.prev_ts) - julianday(c.first_seen_ts)) / 30.4375 AS INTEGER)
                                                                      AS customer_tenure_months,
    o.retry_rank - 1                                                  AS prior_retries,
    CAST(ROUND((julianday(o.event_ts) - julianday(o.prev_ts)) * 24) AS INTEGER)
                                                                      AS delay_hours,
    o.approved                                                        AS retry_success        -- LABEL
FROM ordered o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.attempt_type = 'retry'
  AND o.prev_approved = 0                       -- the event before the retry must be a decline
  AND o.prev_decline_code IS NOT NULL
  AND o.event_ts > o.prev_ts                    -- retry strictly after the decline
  AND o.approved IS NOT NULL                    -- outcome observed
ORDER BY o.prev_ts;
