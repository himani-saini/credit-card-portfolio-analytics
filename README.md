# Credit Card Portfolio Analytics: Spend, Attrition & Credit Risk

End-to-end analytics on a credit-card portfolio of an Indian premium card issuer: **SQL** for business
questions, **Python** for feature engineering and predictive models, and a **Power BI** dashboard for
stakeholders. The project answers three questions a card issuer's analytics team works on every day:

1. **Spend:** where card members spend, which products earn their fee, and how concentrated spend is
2. **Attrition:** which members will close their card next quarter, and how deep a retention campaign should go
3. **Credit risk:** which revolving accounts will reach 60+ days past due (DPD), and what the early signals are

> **Data note:** card-member data is confidential, so the dataset is **simulated** by `src/generate_data.py`
> (12,000 members, ~840K transactions, 144K monthly statements, Jan–Dec 2025, 5 card products, 14 Indian cities).
> Behaviour patterns (festive-season spend, revolving, delinquency roll-forward, disengagement before attrition) are
> built in so the analysis has real signal to find. All numbers below come from this simulated data.

## Headline results

| Area | Result |
|---|---|
| Attrition model | **AUC 0.90 / Gini 0.81 / KS 0.67** on a held-out test set (logistic regression) |
| Targeting power | Riskiest **10%** of members contain **65%** of all leavers (lift 6.5×) |
| Campaign value | Optimal retention campaign: contact top **5%** → **₹10.4 lakh net** value (ROI 1.4×) vs **–₹5.8 lakh** with random targeting |
| 60+ DPD model | **AUC 0.77 / Gini 0.55 / KS 0.48**; top decile captures **46%** of future delinquents |
| Early warning | Members who closed their card cut spend **49%** in the prior quarter; members who stayed: flat |
| Spend concentration | Top **20%** of members drive **49%** of spend |
| Rewards | Members who never redeem points churn at **9.0%** vs **4.3%** for active redeemers |
| Utilisation | 75%+ utilisation in H1 → **13.8%** reach 60+ DPD in Q4 vs **1.6%** below 10% utilisation |

![Retention campaign value](outputs/charts/07_campaign_value.png)

## Approach

**No look-ahead leakage.** All features are built from **Jan–Sep 2025**; outcomes are measured in
**Oct–Dec 2025** — the way a model is actually deployed.

**36 features per member:** quarterly spend and transaction counts, spend and transaction **trends**,
inactive months, utilisation (avg/max), months revolving, months paying minimum only, payment ratio,
delinquency history, reward redemption ratio, category diversity, travel and online share, fee-to-spend,
tenure, income, autopay, product and acquisition channel.

**Models:** logistic regression (interpretable, scorecard-style) vs gradient boosting, compared on
AUC, Gini and KS with decile lift tables. Drivers explained with permutation importance.

**Business translation:** every member is scored; a net-value curve (benefit of saved members − cost of
offers) picks the targeting depth that maximises value. Assumptions are explicit and easy to change.

## SQL analysis (`sql/analysis_queries.sql`)

12 business questions using CTEs and window functions (`LAG`, `LEAD`, `NTILE`, `RANK`, `PERCENT_RANK`,
`SUM() OVER`):

| # | Question | Technique |
|---|---|---|
| Q1 | Portfolio KPIs | aggregation |
| Q2 | Product economics and reward value-to-fee | window share of total |
| Q3 | Category mix by product | `RANK() OVER (PARTITION BY)` |
| Q4 | Monthly trend and MoM growth | `LAG` |
| Q5 | City and tier comparison | conditional aggregation |
| Q6 | RFM segmentation | `NTILE(5)` scoring + rules |
| Q7 | Attrition by tenure, autopay, product | banding |
| Q8 | Spend drop before attrition | quarter pivot |
| Q9 | Delinquency roll rates | `LEAD` transition matrix |
| Q10 | Utilisation vs future 60+ DPD | banding |
| Q11 | Pareto spend concentration | `PERCENT_RANK` |
| Q12 | Reward redemption vs attrition | conditional aggregation |

Results are saved in `outputs/sql_results/`.

## Project structure

```
├── data/                     customers.csv, transactions.csv, monthly_statements.csv
├── sql/analysis_queries.sql  12 business questions
├── notebooks/card_portfolio_analysis.ipynb   EDA, features, models, business impact (executed)
├── src/
│   ├── generate_data.py      builds the simulated dataset (seeded, reproducible)
│   ├── run_sql.py            loads data into DuckDB and runs every query
│   └── build_notebook.py     builds the notebook
├── outputs/
│   ├── charts/               7 charts used below
│   ├── sql_results/          one CSV per SQL question
│   └── attrition_scores.csv  risk score + tier for each member (feeds the dashboard)
└── powerbi/POWERBI_GUIDE.md  data model, DAX measures and page layout
```

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib duckdb nbconvert ipykernel
python src/generate_data.py      # ~10 s
python src/run_sql.py
jupyter nbconvert --to notebook --execute --inplace notebooks/card_portfolio_analysis.ipynb
```

## Charts

| | |
|---|---|
| ![](outputs/charts/01_spend_by_product.png) | ![](outputs/charts/02_monthly_spend.png) |
| ![](outputs/charts/03_pareto.png) | ![](outputs/charts/05_attrition_lift.png) |
| ![](outputs/charts/04_attrition_drivers.png) | ![](outputs/charts/06_default_drivers.png) |

## Recommendations

1. **Run a targeted retention campaign** on the riskiest ~5% each month instead of broad offers.
2. **Trigger an alert when quarterly spend falls 40%+**: 61% of leavers show this drop vs 18% of stayers.
3. **Push reward redemption** (nudges, easy catalogue) for members who have never redeemed.
4. **Review Platinum Charge value messaging**: points alone return ~0.17× the fee, so lounge/travel benefits
   must be made visible to justify it.
5. **Limit review and EMI-conversion offers** for accounts above 30% utilisation, before they roll into 30 DPD.

## Tools
Python (pandas, NumPy, scikit-learn, matplotlib) · SQL (DuckDB) · Power BI · Jupyter
