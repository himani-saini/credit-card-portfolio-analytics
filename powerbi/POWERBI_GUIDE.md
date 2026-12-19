# Power BI dashboard — build guide (≈ 1.5–2 hours)

## 1. Load data (Get Data → Text/CSV)
- `data/customers.csv`
- `data/monthly_statements.csv`
- `data/transactions.csv`
- `outputs/attrition_scores.csv`

In Power Query: set `month` to Text (or add `MonthDate = Date.FromText([month] & "-01")`), `txn_date` to Date,
and replace empty `account_closed_month` with null.

## 2. Model (star schema)
- **Dim:** `customers` (customer_id)
- **Facts:** `monthly_statements`, `transactions` → many-to-one on `customer_id`
- `attrition_scores` → one-to-one with `customers` on `customer_id`
- Add a `Calendar` table: `Calendar = CALENDAR(DATE(2025,1,1), DATE(2025,12,31))`, relate to `transactions[txn_date]`
  and to `monthly_statements[MonthDate]`.

## 3. DAX measures
```DAX
Total Spend = SUM(monthly_statements[total_spend])
Card Members = DISTINCTCOUNT(customers[customer_id])
Active Members = CALCULATE(DISTINCTCOUNT(monthly_statements[customer_id]), monthly_statements[account_status] = "Active")
Spend per Member = DIVIDE([Total Spend], [Card Members])
Attrition Rate = DIVIDE(CALCULATE([Card Members], NOT ISBLANK(customers[account_closed_month])), [Card Members])
Revolve Rate = DIVIDE(CALCULATE(COUNTROWS(monthly_statements), monthly_statements[statement_balance] > 0),
                      COUNTROWS(monthly_statements))
Spend MoM % =
VAR cur = [Total Spend]
VAR prev = CALCULATE([Total Spend], DATEADD('Calendar'[Date], -1, MONTH))
RETURN DIVIDE(cur - prev, prev)
60+ DPD Accounts = CALCULATE(DISTINCTCOUNT(monthly_statements[customer_id]), monthly_statements[days_past_due] >= 60)
60+ DPD Rate = DIVIDE([60+ DPD Accounts], CALCULATE([Card Members], NOT CONTAINSSTRING(customers[card_product], "Charge")))
High-Risk Members = CALCULATE([Card Members], attrition_scores[risk_tier] IN {"High", "Very high"})
Spend at Risk = CALCULATE(SUM(attrition_scores[annual_spend]), attrition_scores[risk_tier] = "Very high")
```

## 4. Pages
**Page 1 — Portfolio overview:** KPI cards (Card Members, Total Spend, Spend per Member, Revolve Rate,
Attrition Rate) · line chart Total Spend by month · bar Spend per Member by product · bar spend by merchant
category · slicers: product, city tier, acquisition channel.

**Page 2 — Attrition & retention:** cards (High-Risk Members, Spend at Risk) · bar Attrition Rate by tenure band
and autopay · bar member count by risk_tier · table of top 100 members by p_attrition (customer_id, product,
annual_spend, risk_tier) — the retention team's call list.

**Page 3 — Credit risk:** 60+ DPD Rate card · column chart 60+ DPD rate by utilisation band (from
`outputs/sql_results/q10_utilization_risk.csv`) · matrix roll rates (from `q09_delinquency_roll_rates.csv`) ·
line chart of accounts in 30/60/90+ DPD by month.

Export a screenshot of each page to `powerbi/` and add it to the README. Publish to the web only if you are
comfortable sharing it publicly (the data is simulated, so this is safe).
