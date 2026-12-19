-- =====================================================================
-- Credit Card Portfolio Analytics — business questions in SQL
-- Engine: DuckDB (ANSI SQL with window functions; ports to PostgreSQL,
-- Snowflake, BigQuery or SQL Server with minor date-function changes)
-- Tables: customers, transactions, monthly_statements
-- Observation window: Jan–Dec 2025. Attrition = card closed Oct–Dec 2025.
-- Each query starts with "-- name: <id>" so src/run_sql.py can run it
-- and save the result to outputs/sql_results/<id>.csv
-- =====================================================================


-- name: q01_portfolio_kpis
-- Q1. What does the portfolio look like at a glance?
SELECT
    COUNT(DISTINCT c.customer_id)                                        AS card_members,
    ROUND(SUM(s.total_spend) / 1e7, 2)                                   AS total_spend_cr_inr,
    ROUND(SUM(s.total_spend) / COUNT(DISTINCT c.customer_id) / 12, 0)    AS avg_monthly_spend_per_member,
    ROUND(AVG(CASE WHEN s.statement_balance > 0 THEN 1.0 ELSE 0 END) * 100, 1) AS pct_statements_revolving,
    ROUND(AVG(CASE WHEN c.account_closed_month IS NOT NULL THEN 1.0 ELSE 0 END) * 100, 2) AS attrition_rate_pct
FROM customers c
JOIN monthly_statements s USING (customer_id);


-- name: q02_product_economics
-- Q2. Which products drive spend, and do members get value for their fee?
-- value_to_fee = annual reward value (1 point ≈ ₹0.25) ÷ annual fee
SELECT
    c.card_product,
    COUNT(DISTINCT c.customer_id)                                   AS members,
    c.annual_fee,
    ROUND(SUM(s.total_spend) / COUNT(DISTINCT c.customer_id), 0)    AS annual_spend_per_member,
    ROUND(SUM(s.total_spend) / 1e7, 2)                              AS total_spend_cr_inr,
    ROUND(100.0 * SUM(s.total_spend) / SUM(SUM(s.total_spend)) OVER (), 1) AS spend_share_pct,
    ROUND(SUM(s.reward_points_earned) * 0.25 / COUNT(DISTINCT c.customer_id) / NULLIF(c.annual_fee, 0), 2) AS value_to_fee
FROM customers c
JOIN monthly_statements s USING (customer_id)
GROUP BY c.card_product, c.annual_fee
ORDER BY total_spend_cr_inr DESC;


-- name: q03_category_mix_by_product
-- Q3. Where does each product's spend go? (share of product spend by merchant category)
WITH cat AS (
    SELECT c.card_product, t.merchant_category, SUM(t.amount_inr) AS spend
    FROM transactions t
    JOIN customers c USING (customer_id)
    GROUP BY 1, 2
)
SELECT
    card_product,
    merchant_category,
    ROUND(spend / 1e5, 1)                                                    AS spend_lakh_inr,
    ROUND(100.0 * spend / SUM(spend) OVER (PARTITION BY card_product), 1)    AS share_of_product_pct,
    RANK() OVER (PARTITION BY card_product ORDER BY spend DESC)              AS category_rank
FROM cat
ORDER BY card_product, category_rank;


-- name: q04_monthly_trend
-- Q4. How is spend trending month over month? (festive season, MoM growth)
WITH m AS (
    SELECT month,
           SUM(total_spend)                                   AS spend,
           COUNT(*) FILTER (WHERE account_status = 'Active')  AS active_members,
           SUM(txn_count)                                     AS txns
    FROM monthly_statements
    GROUP BY month
)
SELECT
    month,
    ROUND(spend / 1e7, 2)                                                AS spend_cr_inr,
    active_members,
    txns,
    ROUND(spend / active_members, 0)                                     AS spend_per_active,
    ROUND(100.0 * (spend - LAG(spend) OVER (ORDER BY month)) / LAG(spend) OVER (ORDER BY month), 1) AS mom_growth_pct
FROM m
ORDER BY month;


-- name: q05_city_tier
-- Q5. How do Tier-1 and Tier-2 cities compare on spend, revolve and attrition?
SELECT
    c.city_tier,
    c.city,
    COUNT(DISTINCT c.customer_id)                                            AS members,
    ROUND(SUM(s.total_spend) / COUNT(DISTINCT c.customer_id), 0)             AS annual_spend_per_member,
    ROUND(100.0 * AVG(CASE WHEN s.statement_balance > 0 THEN 1 ELSE 0 END), 1) AS revolve_rate_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN c.account_closed_month IS NOT NULL THEN c.customer_id END)
          / COUNT(DISTINCT c.customer_id), 2)                                AS attrition_pct
FROM customers c
JOIN monthly_statements s USING (customer_id)
GROUP BY 1, 2
ORDER BY 1, annual_spend_per_member DESC;


-- name: q06_rfm_segments
-- Q6. Segment card members by Recency, Frequency and Monetary value (Jan–Sep, before the attrition window)
WITH base AS (
    SELECT customer_id,
           DATE_DIFF('day', MAX(CAST(txn_date AS DATE)), DATE '2025-09-30') AS recency_days,
           COUNT(*)                                                         AS frequency,
           SUM(amount_inr)                                                  AS monetary
    FROM transactions
    WHERE txn_date < '2025-10-01'
    GROUP BY customer_id
),
scored AS (
    SELECT *,
           NTILE(5) OVER (ORDER BY recency_days DESC) AS r,   -- 5 = most recent
           NTILE(5) OVER (ORDER BY frequency)         AS f,
           NTILE(5) OVER (ORDER BY monetary)          AS m
    FROM base
),
seg AS (
    SELECT *,
           CASE
               WHEN r >= 4 AND f >= 4 AND m >= 4 THEN '1. Champions'
               WHEN r >= 3 AND f >= 3 AND m >= 3 THEN '2. Loyal high-value'
               WHEN r >= 4 AND f <= 2              THEN '3. New / light users'
               WHEN r <= 2 AND m >= 3              THEN '4. At-risk high-value'
               WHEN r <= 2                         THEN '5. Dormant / lapsing'
               ELSE                                     '6. Steady mid-value'
           END AS segment
    FROM scored
)
SELECT
    segment,
    COUNT(*)                                                         AS members,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)               AS pct_members,
    ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1)     AS pct_spend,
    ROUND(AVG(monetary), 0)                                          AS avg_spend_jan_sep,
    ROUND(100.0 * AVG(CASE WHEN c.account_closed_month IS NOT NULL THEN 1 ELSE 0 END), 1) AS later_attrition_pct
FROM seg
JOIN customers c USING (customer_id)
GROUP BY segment
ORDER BY segment;


-- name: q07_attrition_drivers
-- Q7. Who leaves? Attrition rate by tenure, autopay and product
SELECT
    CASE WHEN tenure_months <= 12 THEN '0-12m'
         WHEN tenure_months <= 36 THEN '13-36m'
         WHEN tenure_months <= 72 THEN '37-72m'
         ELSE '72m+' END                                       AS tenure_band,
    CASE WHEN autopay_enabled = 1 THEN 'Autopay' ELSE 'No autopay' END AS autopay,
    card_product,
    COUNT(*)                                                   AS members,
    ROUND(100.0 * AVG(CASE WHEN account_closed_month IS NOT NULL THEN 1 ELSE 0 END), 1) AS attrition_pct
FROM customers
GROUP BY 1, 2, 3
HAVING COUNT(*) >= 50
ORDER BY attrition_pct DESC;


-- name: q08_early_warning_spend_drop
-- Q8. Do leavers signal it in advance? Spend in Jul–Sep vs Apr–Jun, leavers vs stayers
WITH q AS (
    SELECT s.customer_id,
           SUM(CASE WHEN s.month BETWEEN '2025-04' AND '2025-06' THEN s.total_spend END) AS spend_q2,
           SUM(CASE WHEN s.month BETWEEN '2025-07' AND '2025-09' THEN s.total_spend END) AS spend_q3
    FROM monthly_statements s
    GROUP BY s.customer_id
)
SELECT
    CASE WHEN c.account_closed_month IS NOT NULL THEN 'Closed card (Oct-Dec)' ELSE 'Stayed' END AS group_name,
    COUNT(*)                                                       AS members,
    ROUND(AVG(spend_q2), 0)                                        AS avg_spend_apr_jun,
    ROUND(AVG(spend_q3), 0)                                        AS avg_spend_jul_sep,
    ROUND(100.0 * (AVG(spend_q3) - AVG(spend_q2)) / AVG(spend_q2), 1) AS change_pct,
    ROUND(100.0 * AVG(CASE WHEN spend_q3 < 0.6 * spend_q2 THEN 1 ELSE 0 END), 1) AS pct_with_40pct_plus_drop
FROM q
JOIN customers c USING (customer_id)
GROUP BY 1;


-- name: q09_delinquency_roll_rates
-- Q9. Delinquency roll rates: of accounts in each bucket this month, where are they next month?
WITH b AS (
    SELECT customer_id, month,
           CASE WHEN days_past_due = 0 THEN '0 Current'
                WHEN days_past_due = 30 THEN '1 30 DPD'
                WHEN days_past_due = 60 THEN '2 60 DPD'
                ELSE '3 90+ DPD' END                                   AS bucket,
           LEAD(CASE WHEN days_past_due = 0 THEN '0 Current'
                     WHEN days_past_due = 30 THEN '1 30 DPD'
                     WHEN days_past_due = 60 THEN '2 60 DPD'
                     ELSE '3 90+ DPD' END) OVER (PARTITION BY customer_id ORDER BY month) AS next_bucket
    FROM monthly_statements s
    JOIN customers c USING (customer_id)
    WHERE c.card_product NOT LIKE '%Charge%'
)
SELECT bucket AS from_bucket, next_bucket AS to_bucket,
       COUNT(*) AS accounts,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY bucket), 1) AS roll_pct
FROM b
WHERE next_bucket IS NOT NULL
GROUP BY 1, 2
ORDER BY 1, 2;


-- name: q10_utilization_risk
-- Q10. Is high utilisation in Jan–Jun an early signal of 60+ DPD in Oct–Dec?
WITH u AS (
    SELECT customer_id,
           AVG(CASE WHEN month <= '2025-06' THEN utilization END) AS avg_util_h1,
           MAX(CASE WHEN month >= '2025-10' THEN days_past_due END) AS max_dpd_q4
    FROM monthly_statements
    WHERE utilization IS NOT NULL
    GROUP BY customer_id
)
SELECT
    CASE WHEN avg_util_h1 < 0.10 THEN '1. <10%'
         WHEN avg_util_h1 < 0.30 THEN '2. 10-30%'
         WHEN avg_util_h1 < 0.50 THEN '3. 30-50%'
         WHEN avg_util_h1 < 0.75 THEN '4. 50-75%'
         ELSE '5. 75%+' END                                       AS utilization_band,
    COUNT(*)                                                      AS accounts,
    ROUND(100.0 * AVG(CASE WHEN max_dpd_q4 >= 60 THEN 1 ELSE 0 END), 2) AS pct_60plus_dpd_q4
FROM u
GROUP BY 1
ORDER BY 1;


-- name: q11_pareto_top_spenders
-- Q11. How concentrated is spend? Share of spend from the top 1%, 5%, 10%, 20% of members
WITH s AS (
    SELECT customer_id, SUM(total_spend) AS spend,
           PERCENT_RANK() OVER (ORDER BY SUM(total_spend) DESC) AS pr
    FROM monthly_statements
    GROUP BY customer_id
)
SELECT tier,
       ROUND(100.0 * SUM(CASE WHEN pr < cutoff THEN spend END) / SUM(spend), 1) AS pct_of_total_spend
FROM s
CROSS JOIN (VALUES ('Top 1%', 0.01), ('Top 5%', 0.05), ('Top 10%', 0.10), ('Top 20%', 0.20)) v(tier, cutoff)
GROUP BY tier, cutoff
ORDER BY cutoff;


-- name: q12_rewards_engagement
-- Q12. Do members who redeem rewards stay longer?
WITH r AS (
    SELECT customer_id,
           SUM(CASE WHEN month <= '2025-09' THEN reward_points_redeemed END) AS redeemed,
           SUM(CASE WHEN month <= '2025-09' THEN reward_points_earned END)   AS earned
    FROM monthly_statements
    GROUP BY customer_id
)
SELECT
    CASE WHEN redeemed = 0 THEN '1. Never redeemed'
         WHEN redeemed < 0.5 * earned THEN '2. Redeemed <50% of earned'
         ELSE '3. Redeemed 50%+ of earned' END                     AS redemption_behaviour,
    COUNT(*)                                                       AS members,
    ROUND(100.0 * AVG(CASE WHEN c.account_closed_month IS NOT NULL THEN 1 ELSE 0 END), 1) AS attrition_pct
FROM r
JOIN customers c USING (customer_id)
GROUP BY 1
ORDER BY 1;
