-- Run these on the output of 01_training_table.sql (materialize it as training_table first).
-- Each query should return zero rows. Wire them into the pipeline so a bad load stops training.

-- 1. retries that happened before their decline (would mean broken joins or clock skew)
SELECT * FROM training_table WHERE delay_hours <= 0;

-- 2. impossible values the model was never trained on
SELECT * FROM training_table WHERE amount <= 0 OR customer_tenure_months < 0 OR prior_retries < 0;

-- 3. unseen categorical levels (the serving rules reject these; training should not contain them silently)
SELECT decline_code, COUNT(*) AS n FROM training_table
WHERE decline_code NOT IN ('insufficient_funds','do_not_honor','issuer_unavailable','exceeds_limit',
                           'cvv_mismatch','expired_card','lost_stolen','suspected_fraud')
GROUP BY decline_code;

-- 4. duplicate rows for the same decline and delay
SELECT decline_id, decline_ts, delay_hours, COUNT(*) AS n FROM training_table
GROUP BY decline_id, decline_ts, delay_hours HAVING COUNT(*) > 1;

-- Monitoring query (not a failing check): approval rate by decline code and week, to eyeball drift.
-- SELECT decline_code, strftime('%Y-%W', decline_ts) AS wk, COUNT(*) AS n, AVG(retry_success) AS approval_rate
-- FROM training_table GROUP BY 1, 2 ORDER BY 1, 2;
