"""
Generate a realistic, simulated credit-card portfolio for an Indian card issuer.

Why simulated: real card-member data is confidential. This generator builds data with
the same structure and behaviour patterns an issuer's analytics team works with
(products, spend by category, revolving balances, delinquency, attrition), with
known signal baked in so the analysis and models have something real to find.

Outputs (data/):
  customers.csv          one row per card member
  transactions.csv       card transactions, Jan 2025 - Dec 2025
  monthly_statements.csv one row per card member per month
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_CUSTOMERS = 12_000
MONTHS = pd.period_range("2025-01", "2025-12", freq="M")
OUT = Path(__file__).resolve().parents[1] / "data"
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- customers
products = pd.DataFrame({
    "card_product": ["Platinum Charge", "Gold Charge", "Platinum Travel", "Membership Rewards", "SmartEarn"],
    "annual_fee":   [66_000, 4_500, 5_000, 1_500, 495],
    "mix":          [0.05, 0.15, 0.25, 0.30, 0.25],
    "limit_mult":   [6.0, 3.5, 1.4, 1.1, 0.75],   # credit limit as a multiple of monthly income
    "spend_mult":   [2.6, 1.6, 1.4, 1.1, 0.8],
})
cities = {
    "Mumbai": 1, "Delhi NCR": 1, "Bengaluru": 1, "Hyderabad": 1, "Chennai": 1, "Pune": 1, "Kolkata": 1,
    "Ahmedabad": 2, "Jaipur": 2, "Chandigarh": 2, "Lucknow": 2, "Kochi": 2, "Indore": 2, "Coimbatore": 2,
}
city_w = np.array([0.15, 0.17, 0.15, 0.09, 0.07, 0.07, 0.05, 0.05, 0.04, 0.03, 0.04, 0.03, 0.03, 0.03])
city_w = city_w / city_w.sum()

n = N_CUSTOMERS
prod_idx = rng.choice(len(products), size=n, p=products["mix"])
prod = products.iloc[prod_idx].reset_index(drop=True)

age = np.clip(rng.normal(36, 9, n), 22, 70).round().astype(int)
occupation = rng.choice(["Salaried", "Self-employed", "Business owner", "Professional"], n, p=[0.58, 0.14, 0.13, 0.15])
# monthly income (INR), product-linked
base_inc = np.exp(rng.normal(np.log(110_000), 0.45, n))
inc_boost = np.array([2.8, 1.7, 1.4, 1.1, 0.75])[prod_idx]
monthly_income = (base_inc * inc_boost).round(-3)
income_band = pd.cut(monthly_income * 12, [0, 900_000, 1_800_000, 3_000_000, 6_000_000, np.inf],
                     labels=["<9L", "9-18L", "18-30L", "30-60L", "60L+"]).astype(str)
city = rng.choice(list(cities.keys()), n, p=city_w)
tenure_months = np.clip(rng.gamma(2.0, 18, n), 1, 180).round().astype(int)  # as of Dec 2025
channel = rng.choice(["Digital", "Branch/Partner", "Referral", "Corporate tie-up"], n, p=[0.45, 0.2, 0.2, 0.15])
is_charge = prod["card_product"].str.contains("Charge").to_numpy()
credit_limit = np.where(is_charge, 0, (monthly_income * prod["limit_mult"].to_numpy()).round(-4))
autopay = rng.random(n) < 0.42

# latent traits: engagement (how much they use the card) and credit risk
engagement = rng.normal(0, 1, n) + 0.25 * (channel == "Referral") + 0.004 * np.minimum(tenure_months, 60)
risk = (rng.normal(0, 1, n) - 0.5 * np.log(monthly_income / 110_000) + 0.4 * (occupation == "Self-employed")
        - 0.6 * autopay - 0.01 * (age - 36))
risk = np.where(is_charge, risk - 0.8, risk)  # charge cards are paid in full -> lower revolve risk

customers = pd.DataFrame({
    "customer_id": [f"C{100000 + i}" for i in range(n)],
    "age": age, "occupation": occupation, "city": city,
    "city_tier": [cities[c] for c in city],
    "monthly_income": monthly_income, "income_band": income_band,
    "card_product": prod["card_product"], "annual_fee": prod["annual_fee"],
    "credit_limit": credit_limit, "tenure_months": tenure_months,
    "acquisition_channel": channel, "autopay_enabled": autopay.astype(int),
})

# ------------------------------------------------- outcome labels (latent, then expressed in behaviour)
# Attrition: card closed in Oct-Dec 2025. Driven by low engagement, fee vs value, new customers, no autopay.
fee_to_income = prod["annual_fee"].to_numpy() / (monthly_income * 12)
logit_churn = (-2.55 - 1.0 * engagement + 18 * fee_to_income - 0.012 * np.minimum(tenure_months, 72)
               + 0.35 * (tenure_months <= 12) - 0.3 * autopay + 0.25 * (channel == "Corporate tie-up"))
will_churn = rng.random(n) < 1 / (1 + np.exp(-logit_churn))
churn_month_idx = np.where(will_churn, rng.integers(9, 12, n), 99)  # 9=Oct,10=Nov,11=Dec

# Default: reaches 60+ days past due in Oct-Dec 2025 (credit cards only).
logit_def = -3.6 + 1.1 * risk
will_default = (~is_charge) & (~will_churn) & (rng.random(n) < 1 / (1 + np.exp(-logit_def)))
default_start = np.where(will_default, rng.integers(8, 11, n), 99)  # stress starts Sep-Nov

# ---------------------------------------------------------------- transactions
cats = pd.DataFrame({
    "merchant_category": ["Groceries & Supermarkets", "Dining", "Travel - Airlines", "Travel - Hotels",
                          "Fuel", "Online Shopping", "Electronics", "Utilities & Bills",
                          "Entertainment", "Health & Pharmacy", "Fashion & Apparel", "Education"],
    "w":        [0.21, 0.15, 0.04, 0.03, 0.09, 0.18, 0.025, 0.09, 0.06, 0.05, 0.05, 0.015],
    "mu":       [7.5, 7.6, 8.9, 8.8, 7.6, 7.9, 9.0, 7.9, 7.2, 7.3, 8.2, 9.0],  # log INR
    "sd":       [0.6, 0.6, 0.6, 0.6, 0.35, 0.8, 0.7, 0.6, 0.6, 0.6, 0.7, 0.6],
})
travel_boost = np.where(prod["card_product"].isin(["Platinum Travel", "Platinum Charge"]), 2.6, 1.0)

rows = []
for m_i, month in enumerate(MONTHS):
    # engagement fades in the 4 months before attrition; risk customers spend less as stress builds
    months_to_churn = churn_month_idx - m_i
    fade = np.where((months_to_churn >= 1) & (months_to_churn <= 4), 0.55 ** (5 - months_to_churn) + 0.15, 1.0)
    fade = np.where(m_i >= churn_month_idx, 0.0, fade)
    stress = np.where(m_i >= default_start, 0.7, 1.0)
    season = 1.25 if month.month in (10, 11) else (1.1 if month.month == 12 else 1.0)  # festive season
    lam = (np.exp(0.55 * engagement) * 3.6 * (monthly_income / 110_000) ** 0.35 * prod["spend_mult"].to_numpy() ** 0.5 * fade * stress * season)
    k = rng.poisson(lam)
    tot = k.sum()
    cust_idx = np.repeat(np.arange(n), k)
    # category choice with travel tilt per customer
    w = np.tile(cats["w"].to_numpy(), (tot, 1))
    w[:, 2:4] *= travel_boost[cust_idx, None]
    w /= w.sum(1, keepdims=True)
    cat_idx = (w.cumsum(1) > rng.random((tot, 1))).argmax(1)
    amt = np.exp(rng.normal(cats["mu"].to_numpy()[cat_idx], cats["sd"].to_numpy()[cat_idx]))
    amt *= 2.0 * prod["spend_mult"].to_numpy()[cust_idx] ** 0.6
    days = rng.integers(1, month.days_in_month + 1, tot)
    chan = np.where(cat_idx == 5, "Online",
                    rng.choice(["POS", "Online", "Contactless", "International"], tot, p=[0.45, 0.3, 0.2, 0.05]))
    rows.append(pd.DataFrame({
        "customer_id": customers["customer_id"].to_numpy()[cust_idx],
        "txn_date": [f"{month.year}-{month.month:02d}-{d:02d}" for d in days],
        "merchant_category": cats["merchant_category"].to_numpy()[cat_idx],
        "channel": chan,
        "amount_inr": amt.round(2),
    }))

tx = pd.concat(rows, ignore_index=True).sort_values(["txn_date", "customer_id"]).reset_index(drop=True)
tx.insert(0, "txn_id", [f"T{10_000_000 + i}" for i in range(len(tx))])

# ---------------------------------------------------------------- monthly statements
tx["month"] = tx["txn_date"].str[:7]
spend = tx.groupby(["customer_id", "month"]).agg(total_spend=("amount_inr", "sum"),
                                                 txn_count=("txn_id", "count")).reset_index()
grid = pd.MultiIndex.from_product([customers["customer_id"], [str(p) for p in MONTHS]],
                                  names=["customer_id", "month"]).to_frame(index=False)
st = grid.merge(spend, how="left").fillna({"total_spend": 0, "txn_count": 0})
st["txn_count"] = st["txn_count"].astype(int)
cidx = st["customer_id"].str[1:].astype(int).to_numpy() - 100000
m_idx = np.tile(np.arange(len(MONTHS)), n)

# payment behaviour -> revolving balance and days past due, month by month
r = risk[cidx]
is_ch = is_charge[cidx]
pay_full_p = np.clip(1 / (1 + np.exp(-(1.0 - 1.1 * r))), 0.05, 0.98)
pay_full_p = np.where(is_ch, 0.995, pay_full_p)
bal = np.zeros(n); dpd = np.zeros(n, dtype=int)
out_bal, out_pay, out_min, out_dpd, out_util = [], [], [], [], []
spend_mat = st["total_spend"].to_numpy().reshape(n, len(MONTHS))
lim = np.where(is_charge, np.nan, credit_limit)
for mi in range(len(MONTHS)):
    stmt = bal * 1.035 + spend_mat[:, mi]              # 3.5%/month finance charge on revolve
    min_due = np.maximum(0.05 * stmt, np.minimum(stmt, 200))
    stressed = mi >= default_start
    u = rng.random(n)
    full = (u < pay_full_p[::len(MONTHS)]) & ~stressed
    missed = stressed & (rng.random(n) < 0.8) | (~stressed & (u > 0.985))
    partial_amt = min_due + rng.random(n) * (stmt - min_due) * 0.5
    pay = np.where(full, stmt, np.where(missed, 0, partial_amt))
    pay = np.where(mi >= churn_month_idx, stmt, pay)   # closers settle balance
    dpd = np.where(pay + 1e-6 < min_due, dpd + 30, 0)
    bal = np.maximum(stmt - pay, 0)
    out_bal.append(bal.copy()); out_pay.append(pay); out_min.append(min_due); out_dpd.append(dpd.copy())
    out_util.append(np.where(is_charge, np.nan, bal / lim))

stack = lambda arrs: np.column_stack(arrs).ravel()
st["statement_balance"] = stack(out_bal).round(2)
st["min_due"] = stack(out_min).round(2)
st["payment_amount"] = stack(out_pay).round(2)
st["days_past_due"] = stack(out_dpd)
st["utilization"] = np.clip(stack(out_util), 0, 1.5).round(4)
st["total_spend"] = st["total_spend"].round(2)
pts_rate = np.array([1.25, 1.0, 1.0, 1.0, 0.5])[prod_idx][cidx]
st["reward_points_earned"] = (st["total_spend"] / 50 * pts_rate).round().astype(int)
redeem_p = np.clip(0.25 + 0.1 * engagement[cidx], 0.02, 0.6)
st["reward_points_redeemed"] = np.where(rng.random(len(st)) < redeem_p * 0.4,
                                        (st["reward_points_earned"] * rng.uniform(1, 4, len(st))).round(), 0).astype(int)
st["account_status"] = np.where(m_idx >= churn_month_idx[cidx], "Closed", "Active")

# final customer-level fields
closed_month = np.where(will_churn, [str(MONTHS[i]) if i < 12 else "" for i in churn_month_idx], "")
customers["account_closed_month"] = closed_month

OUT.mkdir(exist_ok=True)
customers.to_csv(OUT / "customers.csv", index=False)
tx.drop(columns="month").to_csv(OUT / "transactions.csv", index=False)
st.to_csv(OUT / "monthly_statements.csv", index=False)
print(f"customers={len(customers):,}  transactions={len(tx):,}  statements={len(st):,}")
print(f"attrition rate={will_churn.mean():.1%}  default (60+DPD) among credit cards="
      f"{will_default.sum() / (~is_charge).sum():.1%}")
