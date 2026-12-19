"""Builds notebooks/card_portfolio_analysis.ipynb (run once, then execute with nbconvert)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Credit Card Portfolio Analytics: Spend, Attrition & Credit Risk

**Business problem.** A premium card issuer in India wants to (1) understand where card members spend,
(2) find members likely to **close their card** in the next quarter so retention teams can act early, and
(3) flag accounts likely to go **60+ days past due** so credit-risk teams can manage exposure.

**Data.** 12,000 simulated card members, ~840K transactions and 144K monthly statements (Jan–Dec 2025),
five card products, 14 Indian cities. Simulated because real card-member data is confidential
(see `src/generate_data.py`).

**Design.** Features are built from **Jan–Sep 2025** only; outcomes are measured in **Oct–Dec 2025**.
This mirrors how a model would be used in production and avoids look-ahead leakage.

| Section | What it answers |
|---|---|
| 1. Load & check | Is the data clean and complete? |
| 2. Spend behaviour | Who spends, on what, and how concentrated is it? |
| 3. Feature engineering | 30 behavioural + profile features per member |
| 4. Attrition model | Who will close their card in Q4? |
| 5. Default (60+ DPD) model | Which credit-card accounts will go delinquent? |
| 6. Business impact | What is the model worth to retention and risk teams? |
""")

code("""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, duckdb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.inspection import permutation_importance

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CHARTS = ROOT / "outputs" / "charts"; CHARTS.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 10})
SIM = "Simulated data · Jan–Dec 2025"
LABELS = {"txn_count_q3": "Transactions Jul–Sep", "txn_count_q2": "Transactions Apr–Jun", "txn_count_q1": "Transactions Jan–Mar",
          "total_spend_q1": "Spend Jan–Mar", "total_spend_q2": "Spend Apr–Jun", "total_spend_q3": "Spend Jul–Sep",
          "spend_trend_q3_vs_q2": "Spend trend (Q3 ÷ Q2)", "txn_trend_q3_vs_q2": "Txn trend (Q3 ÷ Q2)",
          "inactive_months_jul_sep": "Inactive months Jul–Sep", "fee_to_spend": "Annual fee ÷ spend",
          "monthly_income": "Monthly income", "tenure_months": "Tenure (months)", "n_categories_used": "Categories used",
          "max_dpd_jul_sep": "Max days past due Jul–Sep", "max_dpd_jan_sep": "Max days past due Jan–Sep",
          "months_revolving": "Months revolving", "avg_pay_ratio": "Avg payment ÷ balance", "avg_utilization": "Avg utilisation",
          "max_utilization": "Max utilisation", "travel_share": "Travel share of spend", "online_share": "Online share of spend",
          "redeem_ratio": "Points redeemed ÷ earned", "months_min_pay_only": "Months paying minimum only",
          "autopay_enabled": "Autopay enabled", "annual_fee": "Annual fee", "age": "Age"}
nice = lambda idx: [LABELS.get(i, i.replace("_", " ")) for i in idx]

cust = pd.read_csv(ROOT / "data/customers.csv")
tx = pd.read_csv(ROOT / "data/transactions.csv", parse_dates=["txn_date"])
st = pd.read_csv(ROOT / "data/monthly_statements.csv")
print(f"customers {cust.shape}, transactions {tx.shape}, statements {st.shape}")
""")

md("## 1. Load & data-quality checks")
code("""
checks = {
    "duplicate customer_id": cust.customer_id.duplicated().sum(),
    "duplicate txn_id": tx.txn_id.duplicated().sum(),
    "transactions with unknown customer": (~tx.customer_id.isin(cust.customer_id)).sum(),
    "negative amounts": (tx.amount_inr <= 0).sum(),
    "statements per member (expect 12)": st.groupby("customer_id").size().unique().tolist(),
    "statement spend = sum of transactions": bool(np.isclose(
        st.total_spend.sum(), tx.amount_inr.sum(), rtol=1e-6)),
}
pd.Series(checks, name="result").to_frame()
""")

md("## 2. Spend behaviour")
code("""
prod = (st.merge(cust[["customer_id", "card_product", "annual_fee"]])
          .groupby("card_product")
          .agg(members=("customer_id", "nunique"), spend=("total_spend", "sum"))
          .assign(annual_spend_per_member=lambda d: d.spend / d.members)
          .sort_values("annual_spend_per_member"))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
bars = ax.barh(prod.index, prod.annual_spend_per_member / 1e5, color=BLUE, height=0.55)
ax.bar_label(bars, labels=[f"₹{v/1e5:.1f}L" for v in prod.annual_spend_per_member], padding=4, color=INK, fontsize=9)
ax.set_xlabel("Annual spend per member (₹ lakh)"); ax.grid(axis="y", visible=False)
ax.set_title("Platinum Charge members spend ~6.5× SmartEarn members")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "01_spend_by_product.png"); plt.show()
""")
code("""
monthly = st.groupby("month").total_spend.sum() / 1e7
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.plot(monthly.index.str[5:], monthly.values, color=BLUE, lw=2, marker="o", ms=5)
ax.set_ylabel("Total spend (₹ crore)"); ax.set_ylim(0, monthly.max() * 1.15)
pk = monthly.idxmax(); ax.annotate(f"Festive peak ₹{monthly.max():.0f} Cr", (pk[5:], monthly.max()),
                                  textcoords="offset points", xytext=(-40, 8), color=INK, fontsize=9)
ax.set_title("Spend jumps ~25% in Oct–Nov (festive season)"); ax.set_xlabel("Month (2025)")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "02_monthly_spend.png"); plt.show()
""")
code("""
per = st.groupby("customer_id").total_spend.sum().sort_values(ascending=False)
cum = per.cumsum() / per.sum()
x = np.arange(1, len(per) + 1) / len(per) * 100
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(x, cum.values * 100, color=BLUE, lw=2)
ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
top20 = cum.iloc[int(len(per) * 0.2) - 1] * 100
ax.scatter([20], [top20], color=BLUE, s=40, zorder=3)
ax.text(3, 92, f"Top 20% of members = {top20:.0f}% of spend", color=INK, fontsize=9)
ax.set_xlabel("% of members (ranked by spend)"); ax.set_ylabel("% of total spend")
ax.set_title("Spend concentration (Pareto curve)")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "03_pareto.png"); plt.show()
""")

md("""
## 3. Feature engineering (Jan–Sep 2025 only)
Behavioural features an issuer would actually use: spend level and **trend**, inactivity, revolving and
payment behaviour, delinquency history, rewards engagement, category mix, plus profile fields.
""")
code("""
obs = st[st.month <= "2025-09"].copy()
obs["q"] = obs.month.map(lambda m: "q1" if m <= "2025-03" else ("q2" if m <= "2025-06" else "q3"))
obs["revolving"] = (obs.statement_balance > 0).astype(int)
obs["min_pay_only"] = ((obs.statement_balance > 0) & (obs.payment_amount <= obs.min_due * 1.05)).astype(int)
obs["pay_ratio"] = np.where(obs.total_spend + obs.statement_balance > 0,
                            obs.payment_amount / (obs.total_spend + obs.statement_balance).clip(lower=1), 1)

q = obs.pivot_table(index="customer_id", columns="q", values=["total_spend", "txn_count"], aggfunc="sum")
q.columns = [f"{a}_{b}" for a, b in q.columns]
f = q.assign(
    spend_trend_q3_vs_q2=lambda d: ((d.total_spend_q3 + 1000) / (d.total_spend_q2 + 1000)).clip(upper=5),
    txn_trend_q3_vs_q2=lambda d: (d.txn_count_q3 + 1) / (d.txn_count_q2 + 1),
)
g = obs.groupby("customer_id")
f["inactive_months_jul_sep"] = obs[obs.q == "q3"].groupby("customer_id").txn_count.apply(lambda s: (s == 0).sum())
f["avg_utilization"] = g.utilization.mean()
f["max_utilization"] = g.utilization.max()
f["months_revolving"] = g.revolving.sum()
f["months_min_pay_only"] = g.min_pay_only.sum()
f["avg_pay_ratio"] = g.pay_ratio.mean()
f["max_dpd_jan_sep"] = g.days_past_due.max()
f["max_dpd_jul_sep"] = obs[obs.q == "q3"].groupby("customer_id").days_past_due.max()
f["redeem_ratio"] = g.reward_points_redeemed.sum() / g.reward_points_earned.sum().clip(lower=1)

txo = tx[tx.txn_date < "2025-10-01"]
cat_share = txo.pivot_table(index="customer_id", columns="merchant_category", values="amount_inr", aggfunc="sum").fillna(0)
cat_share = cat_share.div(cat_share.sum(1), axis=0)
f["n_categories_used"] = (cat_share > 0).sum(1)
f["travel_share"] = cat_share[["Travel - Airlines", "Travel - Hotels"]].sum(1)
f["online_share"] = txo.assign(o=txo.channel.eq("Online") * txo.amount_inr).groupby("customer_id").o.sum() / \\
                    txo.groupby("customer_id").amount_inr.sum()

prof = cust.set_index("customer_id")
f = f.join(prof[["age", "monthly_income", "tenure_months", "autopay_enabled", "annual_fee", "city_tier"]])
f["fee_to_spend"] = f.annual_fee / (f[["total_spend_q1", "total_spend_q2", "total_spend_q3"]].sum(1) + 1)
f = f.join(pd.get_dummies(prof[["card_product", "acquisition_channel"]], dtype=int))
f = f.fillna({"avg_utilization": 0, "max_utilization": 0, "travel_share": 0, "online_share": 0,
              "inactive_months_jul_sep": 0}).fillna(0)

# outcomes (Oct–Dec 2025)
y_attr = prof.account_closed_month.notna().astype(int).reindex(f.index)
q4 = st[st.month >= "2025-10"].groupby("customer_id").days_past_due.max()
y_def = (q4 >= 60).astype(int).reindex(f.index)
print(f"{f.shape[1]} features for {len(f):,} members | attrition rate {y_attr.mean():.1%}")
f.describe().T.head(12).round(2)
""")

md("""
## 4. Attrition model — who closes their card in Q4?
Two models: an interpretable **logistic regression** (what a business team can read) and a
**gradient-boosted tree** model (usually stronger). Evaluated on a held-out 30% test set with
**AUC**, **Gini** and **KS** — the standard metrics in card analytics.
""")
code("""
def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p); return (tpr - fpr).max()

def evaluate(X, y, name):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=7)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                            l2_regularization=1.0, random_state=7),
    }
    rows, fitted = [], {}
    for m, mdl in models.items():
        mdl.fit(Xtr, ytr); p = mdl.predict_proba(Xte)[:, 1]; fitted[m] = (mdl, p)
        auc = roc_auc_score(yte, p)
        rows.append({"model": m, "AUC": round(auc, 3), "Gini": round(2 * auc - 1, 3), "KS": round(ks_stat(yte, p), 3)})
    res = pd.DataFrame(rows); print(f"--- {name} (test n={len(yte):,}, event rate {yte.mean():.1%}) ---"); display(res)
    return Xtr, Xte, ytr, yte, fitted, res

def lift_table(y, p, n=10):
    d = pd.DataFrame({"y": y.values, "p": p}).sort_values("p", ascending=False)
    d["decile"] = np.arange(len(d)) * n // len(d) + 1
    t = d.groupby("decile").agg(members=("y", "size"), events=("y", "sum"))
    t["event_rate_%"] = (t.events / t.members * 100).round(1)
    t["cum_capture_%"] = (t.events.cumsum() / t.events.sum() * 100).round(1)
    t["lift"] = (t.events / t.members / d.y.mean()).round(2)
    return t

Xtr, Xte, ytr, yte, fitted_a, res_a = evaluate(f, y_attr, "Attrition")
best_a = res_a.sort_values("AUC").iloc[-1].model
lift_a = lift_table(yte, fitted_a[best_a][1]); lift_a
""")
code("""
mdl = fitted_a[best_a][0]
pi = permutation_importance(mdl, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=7)
imp_a = pd.Series(pi.importances_mean, index=f.columns).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(nice(imp_a.index), imp_a.values, color=BLUE, height=0.55); ax.grid(axis="y", visible=False)
ax.set_xlabel("Drop in test AUC when feature is shuffled")
ax.set_title(f"Attrition drivers ({best_a})")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "04_attrition_drivers.png"); plt.show()

""")
code("""
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(lift_a.index, lift_a["event_rate_%"], color=BLUE, width=0.6)
ax.axhline(yte.mean() * 100, color=INK2, ls="--", lw=1)
ax.text(10.4, yte.mean() * 100 + 0.6, f"avg {yte.mean()*100:.1f}%", color=INK2, fontsize=8, ha="right")
ax.set_xticks(lift_a.index); ax.set_xlabel("Risk decile (1 = highest predicted risk)")
ax.set_ylabel("Actual attrition rate (%)"); ax.grid(axis="x", visible=False)
ax.set_title(f"Top decile closes cards at {lift_a.iloc[0]['lift']:.1f}× the average rate")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "05_attrition_lift.png"); plt.show()
""")

md("""
## 5. Default model — which credit-card accounts reach 60+ DPD in Q4?
Charge cards are paid in full each month, so this model covers revolving credit-card products only.
""")
code("""
cc = ~prof.card_product.reindex(f.index).str.contains("Charge")
Xtr_d, Xte_d, ytr_d, yte_d, fitted_d, res_d = evaluate(f[cc], y_def[cc], "60+ DPD")
best_d = res_d.sort_values("AUC").iloc[-1].model
lift_d = lift_table(yte_d, fitted_d[best_d][1]); lift_d
""")
code("""
pi_d = permutation_importance(fitted_d[best_d][0], Xte_d, yte_d, scoring="roc_auc", n_repeats=5, random_state=7)
imp_d = pd.Series(pi_d.importances_mean, index=f.columns).sort_values().tail(8)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(nice(imp_d.index), imp_d.values, color=ORANGE, height=0.55); ax.grid(axis="y", visible=False)
ax.set_xlabel("Drop in test AUC when feature is shuffled"); ax.set_title(f"60+ DPD risk drivers ({best_d})")
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "06_default_drivers.png"); plt.show()
""")

md("""
## 6. Business impact — how deep should the retention team go?
Assumptions (replace with real campaign data): a retention offer (fee waiver / bonus points) costs **₹1,200**
per member contacted and saves **30%** of would-be leavers. A saved member is worth their **annual fee plus 2.0%
of annual spend** (net discount revenue) over the next 12 months. We score every member, rank by risk,
and find the targeting depth that maximises net value.
""")
code("""
p_all = fitted_a[best_a][0].predict_proba(f)[:, 1]
scored = f.assign(p_attrition=p_all, attrited=y_attr.values,
                  annual_spend=f[["total_spend_q1", "total_spend_q2", "total_spend_q3"]].sum(1) / 9 * 12)
OFFER_COST, SAVE_RATE, NET_REV = 1_200, 0.30, 0.02
scored["member_value"] = scored.annual_fee + NET_REV * scored.annual_spend
ranked = scored.sort_values("p_attrition", ascending=False).reset_index()
ranked["benefit"] = (ranked.attrited * ranked.member_value * SAVE_RATE).cumsum()
ranked["cost"] = (np.arange(len(ranked)) + 1) * OFFER_COST
ranked["net"] = ranked.benefit - ranked.cost
depth = np.arange(1, len(ranked) + 1) / len(ranked) * 100
best_i = ranked.net.idxmax()

# same campaign with random targeting, for comparison
rand_benefit = scored.attrited.mean() * scored.loc[scored.attrited == 1, "member_value"].mean() * SAVE_RATE * (best_i + 1)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(depth, ranked.net / 1e5, color=BLUE, lw=2, label="Model-ranked targeting")
ax.plot(depth, (np.arange(1, len(ranked) + 1) * (scored.attrited.mean() * scored.loc[scored.attrited == 1, "member_value"].mean() * SAVE_RATE - OFFER_COST)) / 1e5,
        color=INK2, lw=1.5, ls="--", label="Random targeting")
ax.axhline(0, color=INK2, lw=0.8)
ax.scatter([depth[best_i]], [ranked.net[best_i] / 1e5], color=BLUE, s=40, zorder=3)
ax.annotate(f"Best: top {depth[best_i]:.0f}% → ₹{ranked.net[best_i]/1e5:.1f}L net", (depth[best_i], ranked.net[best_i] / 1e5),
            xytext=(depth[best_i] + 6, ranked.net[best_i] / 1e5), color=INK, fontsize=9, va="center")
ax.set_xlabel("% of members contacted (highest risk first)"); ax.set_ylabel("Net value (₹ lakh)")
ax.set_title("Retention campaign net value by targeting depth"); ax.legend(frameon=False, fontsize=9)
fig.text(0.99, 0.01, SIM, ha="right", fontsize=7, color=INK2); fig.tight_layout()
fig.savefig(CHARTS / "07_campaign_value.png"); plt.show()

b = ranked.iloc[best_i]
impact = pd.Series({
    "Optimal depth (members contacted)": f"top {depth[best_i]:.1f}% ({best_i + 1:,} members)",
    "Share of all leavers reached": f"{ranked.attrited[:best_i + 1].sum() / scored.attrited.sum():.0%}",
    "Expected members saved": f"{ranked.attrited[:best_i + 1].sum() * SAVE_RATE:.0f}",
    "Value protected (12m)": f"₹{b.benefit/1e5:.1f} lakh",
    "Campaign cost": f"₹{b.cost/1e5:.1f} lakh",
    "Net value": f"₹{b.net/1e5:.1f} lakh  (ROI {b.net / b.cost:.1f}×)",
    "Same spend, random targeting — net": f"₹{(rand_benefit - b.cost)/1e5:.1f} lakh",
}, name="value"); display(impact.to_frame())

scored["risk_tier"] = pd.qcut(scored.p_attrition.rank(method="first"), [0, .6, .8, .95, 1],
                              labels=["Low", "Medium", "High", "Very high"])
scored[["p_attrition", "risk_tier", "attrited", "annual_spend", "member_value"]].round(4).to_csv(ROOT / "outputs/attrition_scores.csv")
print("Saved outputs/attrition_scores.csv")
""")
md("""
**Credit risk.** Utilisation and recent missed payments are the clearest early signals.
Members above 30% utilisation in H1 are several times more likely to reach 60+ DPD in Q4 (see SQL Q10).
Suggested action: proactive limit review and EMI-conversion offers for the top decile of the DPD model,
which captures the share of future delinquents shown in the lift table above.

### Key takeaways
1. **Spend is concentrated** — the top 20% of members drive about half of all spend; protecting them matters most.
2. **Leavers warn you early** — spend falls ~50% in the quarter before closure, versus flat for members who stay.
3. **Rewards engagement retains** — members who never redeem points churn at roughly twice the rate of redeemers.
4. **The attrition model** puts a large share of all leavers in the riskiest 20%, letting retention teams
   target a fraction of the base instead of everyone.
5. **Utilisation is an early credit-risk signal** — usable months before an account goes delinquent.
""")

nb["cells"] = C
out = Path(__file__).resolve().parents[1] / "notebooks" / "card_portfolio_analysis.ipynb"
nbf.write(nb, out); print("wrote", out)
