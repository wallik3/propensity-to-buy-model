# Scoring

Code: `src/ptb/scoring/`. Notebook: `03_scoring`.

## Rolling backtest

At the end of month T the bank knows outcomes only up to T, so a model may train on rows
whose 3-month window has closed: months up to T-3, with at least 6 months of history.
The backtest refits both models every month from Dec 2024 to Sep 2025, scores month T
and grades against the 3 months that followed.

## Buy propensity

Customers without a policy. Logistic regression (L2, C=0.5) on standardised features,
log amounts and one-hot categories, against LightGBM.

| Model | AUC | Top 10% capture | Top 30% capture | Brier |
|---|---|---|---|---|
| Logistic regression | 0.766 | 0.377 | 0.684 | 0.012 |
| LightGBM | 0.761 | 0.339 | 0.674 | 0.012 |

The logistic regression is kept. A model trained on a sliding window misses the
year-end tax-season peak, so scores are multiplied by actual over predicted buyers for
the same three months a year earlier. That cuts the average |A/E - 1| from 0.25 to 0.09.

Tiers: top 10% of scores high, next 20% medium, the rest low. Buy rate in the next
3 months, %, by tier and temperature:

| | hot | warm | cold |
|---|---|---|---|
| high | 9.8 | 4.9 | 4.4 |
| medium | 2.6 | 1.9 | 1.9 |
| low | 0.7 | 0.7 | 0.6 |

The tier separates more than temperature; temperature still adds inside the high tier.
The contact list follows this order: tier first, then temperature.

## Pure premium

Policyholders. The target is claims paid per month of cover, weighted by months of cover.

| Model | Gini | Top 10% capture | A/E | Deviance |
|---|---|---|---|---|
| Frequency x severity | 0.427 | 0.264 | 0.89 | 136.0 |
| LightGBM Tweedie | 0.424 | 0.260 | 0.90 | 136.7 |
| Tweedie GLM (power 1.5) | 0.422 | 0.250 | 0.88 | 136.5 |
| Poisson GLM | 0.418 | 0.251 | 0.89 | 136.6 |

A model that knew each customer's true expected claims would reach a Gini of about 0.52,
so the models get most of what is learnable. A/E sits below 1 because claims are
seasonal and a few large cases land unevenly; it is reported, not corrected.

Frequency x severity is kept. It fits four GLMs: inpatient frequency (Poisson) and
severity (gamma), and the same pair for outpatient claims on policies with the rider.
Deductible and limit do not get coefficients, because a few hundred inpatient claims
cannot pin them down: a first attempt priced the 3M plan below the 1M plan. They
enter as fixed offsets from a layer curve built from hospital bills on policies with
no deductible:

| | 500k | 1M | 3M | 5M |
|---|---|---|---|---|
| no deductible | 0.95 | 1.00 | 1.03 | 1.03 |
| 20k deductible | 0.63 | 0.67 | 0.70 | 0.70 |

(inpatient cost relative to 1M with no deductible). The OPD rider stays a risk factor
in the inpatient models too: customers who choose it also stay in hospital more. Every
model is rescaled after fitting so predicted claims match actual claims on the
training rows.

## Risk level

Everyone is priced on the reference package (1M, no deductible, no OPD) so prospects
and holders compare on the same plan. Bottom 40% preferred, next 40% standard, top 20%
substandard. On holders in the backtest, actual claims per month of cover were 315,
776 and 1,838 THB.

Hot leads are riskier. In Sep 2025, 46% of hot prospects were substandard against 18%
of cold ones: the hospital bill that makes someone want cover also predicts their claims.
