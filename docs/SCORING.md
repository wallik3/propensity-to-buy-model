# Scoring

Code: `src/ptb/scoring/`. Notebook: `03_scoring`.

## Rolling backtest

At the end of month T the bank knows outcomes only up to T, so a model may train on rows
whose 3-month window has closed: months up to T-3, with at least 6 months of history.
The backtest refits both models every month from Dec 2024 to Sep 2025, scores month T
and grades against the 3 months that followed.

## Buy propensity

Customers without a policy. Logistic regression (L2) on standardised features, log
amounts and one-hot categories, against LightGBM. The ridge penalty is chosen each month
on the last 3 training months, from a grid of C between 0.001 and 0.5 (0.003 when there
are too few months to hold out).

| Model | AUC | Top 10% capture | Top 30% capture | Brier |
|---|---|---|---|---|
| Logistic regression | 0.760 | 0.322 | 0.687 | 0.012 |
| LightGBM | 0.756 | 0.324 | 0.679 | 0.012 |

(means over the 10 months). The two are about level; the logistic regression is kept
for its slightly higher AUC and top-30% capture, and because its drivers are easy to
read.

### Calibration

A model trained on a sliding window misses the year-end tax-season peak, so scores are
multiplied by actual over predicted buyers for the same three months a year earlier
(the seasonal factor). That cuts the average |A/E - 1| from 0.25 to 0.10. Out of time,
the calibrated score averages 1.37% against 1.24% bought, and the bottom nine deciles
land within 0.2 points of what they bought. The top decile runs high: 5.2% predicted
against 4.0% bought. At the median, buyers score 2.1% and non-buyers 0.8%.

### Tiers and the 3 x 3 grid

Top 10% of scores high, next 20% medium, the rest low. Buy rate in the next 3 months,
%, by tier and temperature (140,310 customer-months, 1.24% bought):

| | hot | warm | cold | all |
|---|---|---|---|---|
| high | 7.28 | 4.91 | 3.61 | 3.96 |
| medium | 1.77 | 2.92 | 2.20 | 2.23 |
| low | 0.98 | 0.66 | 0.56 | 0.56 |
| all | 3.97 | 2.22 | 1.15 | 1.24 |

The tier separates more than temperature; temperature still adds inside the high tier. In
the medium tier, warm leads bought more than hot ones (on only 452 hot customer-months).
The high tier holds 32% of buyers, and 32% are still in the low tier. The contact list
follows grid order: tier first, then temperature.

## Pure premium

Policyholders. The target is claims paid per month of cover, weighted by months of
cover. 75% of rows have no claim in the next 3 months, and the top 1% of rows hold 66% of
claims paid.

Seven candidates, each fitted per benefit (inpatient on every policy, outpatient on
policies with the rider), each GLM's penalty tuned on the last 3 training months:

| Model | Gini | Top 10% capture | A/E | Deviance |
|---|---|---|---|---|
| Tweedie GLM | 0.379 | 0.237 | 0.92 | 154.1 |
| Frequency x severity (Poisson x gamma) | 0.372 | 0.240 | 0.93 | 154.7 |
| Poisson GLM | 0.368 | 0.241 | 0.91 | 154.5 |
| Hurdle (logit x gamma) | 0.343 | 0.220 | 0.95 | 156.6 |
| OLS | 0.342 | 0.229 | 0.91 | |
| OLS on log claims | 0.330 | 0.226 | 0.94 | |
| LightGBM Tweedie | 0.325 | 0.212 | 0.92 | 159.3 |

(means over the 10 months; OLS can predict zero or below, so its Tweedie deviance is not
comparable). The Tweedie GLM beats frequency x severity in 8 of 10 months on both Gini
and deviance, with half the models. A model that knew each customer's true expected
claims would reach a Gini of 0.54, so the Tweedie GLM gets about 70% of what is
learnable.

The Tweedie power comes from a profile likelihood: fit the GLM at each power, then the
dispersion that best explains each row's claims over its months of cover. It peaks at
1.6 for inpatient claims and at 1.30 to 1.35 for outpatient claims, on training data up
to December 2024 and up to September 2025. The simulator draws claims as exact Tweedie
variables with those powers (a Poisson number of bills a month, each gamma-sized), which
suits a Tweedie model; on real data, check the power before trusting it.

The inpatient GLM models hospital bills before the copay (claims paid divided by 1 minus
the copay), and the prediction is multiplied back by 1 minus the copay, so a 30% copay
cuts expected inpatient claims by exactly 30%. The limit enters as a coefficient on
log(limit / 1M). The OPD rider
stays a risk factor in the inpatient model too: customers who choose it also stay in
hospital more. Every model is rescaled after fitting so predicted claims match actual
claims on the training rows.

## Risk level

Everyone is priced on the reference package (1M, no copay, no OPD) so prospects and
holders compare on the same plan. Bottom 40% preferred, next 40% standard, top 20%
substandard. On holders in the backtest, actual claims per month of cover were 366, 932
and 1,917 THB.

Hot leads are riskier: 39% of hot prospects are substandard against 18% of cold ones.
The hospital bill that makes someone want cover also predicts their claims.
