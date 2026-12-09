# Features and triggers

Code: `src/ptb/features/`. Notebook: `02_features_and_triggers`.

## The panel

One row per customer per month (480,000 rows for 20,000 customers over 24 months),
built only from what the bank could see at the end of that month.

- Buy rows (341,512): customers without a policy that month. Target `buy_next3`, a
  purchase in the next 3 months. Base rate 1.3%.
- Claim rows (138,488): policyholders. Targets over the next 3 months: months of cover,
  inpatient and outpatient claim counts and amounts paid. 25% have a claim; claims paid
  average 790 THB per month of cover.

A policy bought in month s covers months s+1 onward, so the purchase month itself is
not counted as cover. Rows whose 3-month window runs past the data are marked
`target_complete = False` and never used for training or grading.

## Feature groups

| Group | Examples | Used by |
|---|---|---|
| Profile | age, married, dependents, tenure, region, occupation | both |
| Income | declared and estimated income, its volatility and growth, payroll | buy |
| Behaviour | self-transfers, spend ratio, net inflow, loan payments, outside premiums | buy |
| Medical | inpatient and outpatient visits and amounts over 3 and 12 months | both |
| Price | reference premium for the customer's age, premium to income | buy |
| History | ever held a policy, months since lapse | buy |
| Triggers | months since each trigger, flags for the last 3 months, bonus size, bill size | buy |
| Package | limit, copay, OPD rider | claims |

Medical features combine what the bank sees from both sides: claims for holders and
hospital or clinic card payments for everyone else. Their Spearman correlation with
hidden health risk is 0.46 for outpatient amounts and 0.10 for inpatient amounts.

## Triggers

Four life events leave a trace in transactions. Each detector uses data up to the
month it reports in.

| Trigger | Rule | Precision | Recall |
|---|---|---|---|
| bonus | payroll or business credit above 1.5x the usual monthly income from that source | 0.89 | 0.88 |
| salary_raise | base payroll above 105% of its 6-month median, two months running (reported a month late) | 0.62 | 0.81 |
| job_change | payroll from a new employer | 1.00 | 0.96 |
| medical_bill | hospital card payment of at least 5,000 THB while uninsured | 0.87 | 0.82 |

Marriage and a new child leave no clear trace and stay hidden. Hospital bills are
gamma-sized, so about a fifth of uninsured stays cost less than 5,000 THB and the
medical-bill rule misses them.

## Hot, warm, cold

Buy rate in the next 3 months by months since the trigger was seen, as a multiple of
the average:

| Trigger | same month | 1 | 2 | 3 |
|---|---|---|---|---|
| medical_bill | 4.6 | 2.6 | 2.3 | 1.4 |
| job_change | 3.2 | 1.9 | 1.6 | 1.2 |
| bonus | 1.7 | 1.1 | 1.2 | 1.0 |
| salary_raise | 1.6 | 1.2 | 0.9 | 0.9 |

The rule follows the lift instead of a fixed window:

| Trigger | hot up to month | warm up to month |
|---|---|---|
| medical_bill | 2 | 3 |
| job_change | 1 | 3 |
| salary_raise | 0 | 1 |
| bonus | 0 | 1 |

Hot customers buy at 4.9% (3.5x the average), warm at 2.4% (1.7x), cold at 1.3%.

## Grading

`ptb.features.evaluate` compares features with the answer key: trigger detection
against true life events, medical features against hidden health, and the AUC of each
buy feature on its own. Premium to income (0.74) and income (0.71) are the strongest
single features. The module reads ground truth, so it is only ever used to check
features, never to build them.
