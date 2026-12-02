# Features and triggers (`ptb.features`)

Turns the four observable tables into one model-ready table: a row per
customer per month, holding only what the bank knew by the end of that month.
The answer-key tables are never read when building it; they are used only to
grade the result.

```bash
python -m ptb.features --data data/synthetic --out data/features
```

Outputs `panel.csv.gz` (120,000 rows, 52 features, hot-lead flags and targets
for the default 5,000-customer run) and `triggers.csv.gz` (detected trigger
events), then prints the grading report below.

## The panel

- **Grain:** customer x month. Features use data up to the end of the month.
- **Targets:** revenue in the **next 3 months** (`rev_insurance_next3`,
  `rev_investment_next3`, `rev_total_next3`) and buy flags. They are empty for
  the last 3 months, where the window runs past the data (`target_complete`).
- **`history_months`** is kept for filtering but is not a feature: in a
  24-month window it grows with calendar time, so a model could use it to learn
  the market trend. Train on rows with 6+ months of history.

| Group | Features |
|---|---|
| Profile | age, tenure, occupation, region, branch, digital_active, married, n_dependents, mortgage, declared income, starting deposits |
| Income | `income_est` (median monthly payroll, business and pension income over 6 months, bonuses removed), `income_cv_6m`, `income_growth`, `has_payroll` |
| Saving | `self_transfer_rate_3m/12m`, `self_transfer_amt_ratio_6m` |
| Investing | `invest_rate_3m/12m`, `invest_amt_ratio_6m`, `invest_active_share_12m`, `invest_spike` |
| Cover elsewhere | `ext_premium_annual_est`, `ext_cover_flag`, `ext_cover_est` (premiums paid to other insurers converted to cover with a rough market term rate) |
| Cash flow | `spend_ratio_3m`, `net_inflow_ratio_3m`, `loan_payment_3m` |
| Holdings | in-house life cover, annual premium, policy count, product flags, fund balance, `months_to_next_maturity`, months since last policy and fund |
| Needs | `coverage_need_est` = income x 12 x (5 + 2 per dependent) + mortgage, `coverage_gap_est`. A common rule of thumb, deliberately not the simulator's own formula |
| Triggers | `months_since_*` and `*_last3m` for bonus, salary raise and maturity, `bonus_ratio_last3m`, `maturity_amt_last3m` |

## Trigger detectors

| Trigger | Rule | Reported |
|---|---|---|
| Bonus | A payroll or business credit above 1.5x the customer's usual monthly income from that source (median of the previous 6 months, or declared income at the start) | Same month |
| Salary raise | Base payroll above 105% of the previous 6-month median for two months running | One month later (the confirmation month) |
| Policy maturity | A transfer in from an insurer of 20,000 or more | Same month |
| Marriage, new child | Leave no trace in transactions | Not detected |

## Results (default run: 5,000 customers, seed 42)

**Trigger detection vs the true life events**

| Trigger | True events | Detected | Precision | Recall |
|---|---|---|---|---|
| Bonus | 2,714 | 2,628 | 90% | 87% |
| Salary raise | 700 | 705 | 83% | 83% |
| Policy maturity | 330 | 330 | 100% | 100% |
| Marriage | 189 | 0 | n/a | 0% |
| New child | 431 | 0 | n/a | 0% |

Bonus precision is 100% for salaried customers. The false alarms come from
self-employed and business owners, whose income arrives in lumpy transfers.
The raise threshold was tuned: at 104% with a 3-month reference, payroll noise
produced a false alarm for every true raise.

**Hidden traits**

| Feature | Hidden trait | Spearman |
|---|---|---|
| `self_transfer_amt_ratio_6m` | savings propensity | 0.76 |
| `self_transfer_rate_12m` | savings propensity | 0.54 |
| `invest_rate_12m` | risk appetite | 0.72 |
| `ext_cover_est` | cover at other insurers | 0.85 |

- Cover at other insurers: no false flags; 77% of holders found (the rest pay
  from another bank).
- Estimated vs true coverage gap: Spearman 0.92.

**Strongest single features** (AUC for buying in the next 3 months; 0.5 is no signal)

- Insurance: coverage need 0.61, coverage gap 0.60, income 0.59, mortgage 0.57.
- Investment: broker-transfer rate 0.64, amount invested elsewhere 0.63,
  starting deposits 0.60.

## Finding: triggers fade before a 3-month target starts

Triggers have a strong but short effect. Lift on buying, by months after the
trigger is reported:

| Trigger -> product | Same month | +1 | +2 | +3 |
|---|---|---|---|---|
| Bonus -> investment | 4.1x | 2.7x | 1.3x | 1.2x |
| Maturity -> investment | 8.2x | 2.4x | 2.6x | 3.5x |
| Bonus -> insurance | 1.5x | 1.7x | 0.9x | 1.1x |
| Raise -> insurance | 1.9x | 0.7x | 1.4x | 1.2x |

The 3-month target starts the month after scoring, so it misses the peak and
triggers add little to a monthly batch model (lift 1.1-1.3x, except maturity
-> investment at 2.5x). Many customers buy within the trigger month and then
stop buying for a while, which pulls later months below 1x.

Implication: triggers are a real-time signal. They belong in event-driven
follow-up (the lead pipeline and the bandit), not mainly in the monthly score.
This matches the original finding that waiting for a trigger works best for
high-potential leads.

## Hot leads

Decision: keep the monthly score as it is, and route triggers around it. A
customer with a live trigger is flagged as a **hot lead** for immediate
follow-up, tagged with the trigger and the product to offer
(`ptb/features/hot_leads.py`).

| Trigger | Offer | Hot for | Why |
|---|---|---|---|
| Policy maturity | investment | report month + 1 | 8.2x then 2.4x lift on investment |
| Bonus | investment | report month + 1 | 4.1x then 2.7x |
| Salary raise | insurance | report month only | 1.9x, then below 1x |

When several triggers are live, maturity beats bonus, and bonus beats raise.

Panel columns (not model features): `hot_lead`, `hot_lead_trigger`,
`hot_lead_product`, and `hot_lead_new`, which is true only in a trigger's
first hot month so each lead is counted once. `FeatureSet.hot_leads` returns
just the flagged rows.

**Results** (default run): 3,632 new hot leads over 24 months, 6,237 hot
customer-months.

| Trigger | New hot leads | Bought the offer while hot | Customers not hot | Lift |
|---|---|---|---|---|
| Policy maturity | 321 | 5.3% | 1.0% | 5.5x |
| Bonus | 2,414 | 3.4% | 1.0% | 3.5x |
| Salary raise | 665 | 1.2% | 0.6% | 1.9x |

Salary raise is a weak trigger. Its lift ranges from 0.6x to 1.8x across seeds
at 2,000 customers, because it is detected a month late, after most of the
effect has passed. Maturity and bonus hold up on every seed tried (2.7x to 11x).

