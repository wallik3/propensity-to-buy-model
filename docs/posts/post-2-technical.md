## How each step works, and how I checked it

Because the simulated bank keeps an answer key (the true life events, hidden traits and true chance of buying for every customer), every step can be scored against the truth, which real data never allows. Here's what each step uses and how it scored.

### 1. Score Customers — Tweedie GLM with a seasonal trend adjustment

We have already how we scored customer via model. what's each customer's expected mutual fund revenue over the next 3 months.

Now's let's we will build and train the model.

The first step is pick the right candidate of being our models; one of the model we pick is tweedie regression model, the reason is the following data problem

#### The data problem

The hard part is the target: it's almost always zero. Here's example: 4 customers as of June 2025:

| Customer | Mutual fund revenue, next 3 months (THB) |
| --- | --- |
| C0000613 | 0 |
| C0003123 | 0 |
| C0000253 | 0 |
| C0001482 | 7,900 |

Without the tweedie regression, the model mostly predict zeros since the majority of it. so, we pick

Across 105,000 customer-months (5000 cust x21 month), 98.4% bring in no mutual fund revenue at all. When someone does buy, amounts vary widely: the median is 960 THB, the maximum 43,480, and the top 1% of customer-months hold 93% of all mutual fund revenue.

[Image: fig-2-revenue-dist-mf.png — share of customer-months with no mutual fund revenue, and how revenue spreads out for the rest]

#### Candidate models

I compared five ways to score the same features:

- Buy/no-buy (logistic regression): the classic propensity score. It ranks by chance of buying and ignores the amount
- Ordinary regression (ridge): predicts revenue directly but assumes symmetric errors, so it can predict negative revenue
- Tweedie GLM: a regression made for this shape, a spike at zero plus a long tail, with a log link that keeps predictions positive
- Poisson GLM: the same log-linear model with the Tweedie power set to 1, a common default for zero-heavy amounts
- LightGBM with a Tweedie objective: the same target with gradient-boosted trees, to test whether non-linear patterns help

There's no feature shortlist. All five models get all 52 features: profile, income, saving and investing behaviour, cover held at other insurers, cash flow, holdings, coverage need and gap, and trigger history. Amounts are log-scaled, and light regularisation handles the overlap between them.

#### Training and testing

A random train/test split would leak the future, because the same customer shows up in neighbouring months and the model would see market conditions it couldn't have known. I used a rolling monthly backtest. For each scoring month from December 2024 to September 2025:

1. Train on every customer-month from June 2024 (the first with six months of history) up to three months before the scoring month, the latest month whose 3-month revenue is already known
2. Score all 5,000 customers in the scoring month
3. Grade the scores on what those customers bought over the following 3 months

The training set grows from 20,000 rows for December 2024 to 65,000 for September 2025. The test covers 50,000 customer-months over 10 months, none of them seen in training.

[Image: fig-2e-oot-splits-mf.png — the ten out-of-time splits. Blue months train the model, the dark orange month is scored, and the light orange months are the purchases it's graded on]

#### Results

Mutual fund model, averages over the 10 test months. "Top 10% captures" is the share of next-quarter revenue that came from the top 10% of the list; a random list gets 10%.

| Model | Top 10% captures | Gini |
| --- | --- | --- |
| Tweedie GLM | 57% | 0.66 |
| Poisson GLM | 49% | 0.61 |
| Ordinary regression | 45% | 0.59 |
| Buy/no-buy (logistic) | 45% | 0.52 |
| LightGBM (Tweedie) | 40% | 0.55 |

I picked the Tweedie GLM. It ranked ahead of ordinary regression in all 10 test months, by about 13 points of top-10% capture on average, and ahead of the Poisson GLM in 8. Ordinary regression also returned negative revenue for 32% of customers, which can't go into step 3's cost-versus-value decision. The buy/no-buy model finds about as many buyers but picks smaller ones, and LightGBM did worse than the plain GLM.

[Image: fig-2a-scoring-ranking-mf.png — share of mutual fund revenue reached by share of customers called, Tweedie GLM]

#### Tuning the Tweedie power (Hyperparameter Tuning)

Tweedie has one setting, the power, which says how fast the spread of revenue grows with its average. At 1.0 it's the Poisson GLM; between 1 and 2 it's a spike at zero plus a continuous tail. I refitted the backtest at every power from 1.0 to 1.9. Poisson did worst: its spread grows only in step with the average, so a handful of very large purchases dominate the fit. Results climb up to about 1.4 and stay flat until 1.7, and 1.5, the textbook middle I started with, sits on that plateau.

Picking the best power from this chart would be tuning on the test set, so I also let the model choose its power each month from the months already graded. Over the seven months where that's possible it captured 57.4%, against 58.5% for a fixed 1.5. The curve is too flat for tuning to pay, so I kept 1.5.

[Image: fig-2d-tweedie-power-mf.png — top-10% capture and Gini by Tweedie power, mutual fund model]

#### Which features carry the signal

Deposits alone get 97% of the full model's ranking power, and money sent to brokers 80%. The "investing elsewhere" signal is real; it just overlaps with being wealthy.

[Image: fig-0b-feature-power-mf.png — ranking power of each feature alone, as a share of the full model's Gini]

I used single-feature power rather than the usual permutation importance because the features overlap heavily. Shuffle income and the model leans on deposits instead, so a strong feature can look useless.

Triggers don't show up in this chart at all: shuffling every trigger feature together moved the Gini from 0.73 to 0.70. Their value isn't in the monthly score. It's in acting the same month, which is why they get their own step next.

#### Why it still needs a trend adjustment

The model learns revenue levels from the months it was trained on, but the market keeps moving: there are seasonal swings and growth from one year to the next. A list can be ranked correctly while its predicted total is off, and step 3 needs the total right, because it weighs revenue against the cost of a call or an ad.

The adjustment rescales the predicted total using last year's seasonal pattern and this year's growth, at half strength so it doesn't chase noise. It cut the error on predicted mutual fund totals from 41% to 34%. A perfect model would still miss by about 15%, because who buys in a given month is partly random, so with two years of history the gain is real but modest.

[Image: fig-2c-scoring-trend-mf.png — calibration error by adjustment method]

### 2. Detect Triggers — rule-based

Three simple rules read the transaction stream:

- Bonus: a payroll credit more than 1.5 times the customer's usual pay
- Salary raise: base pay at least 5% higher than the past six months, two months in a row, so it's reported a month after it starts
- Policy maturity: a transfer of 20,000 THB or more from an insurer

Benchmark against the true life events:

- Bonus: 90% precision, 87% recall
- Salary raise: 83% precision, 83% recall
- Policy maturity: 100% precision, 100% recall

Marriage and a new child leave no trace in transactions, so they can't be detected. My first salary-raise rule raised a false alarm for every real raise, because normal payroll wobbles by a couple of percent; looking back six months instead of three and raising the bar to 5% fixed it.

[Image: fig-1-triggers.png — detection precision and recall, and how fast each trigger's effect fades]

### 3. Choose Actions — expected-value rules, plus a bandit for follow-up timing

Each customer gets whichever action is expected to earn more than it costs:

- RM call (100 THB) if a call is worth more than it costs and more than an ad; hot leads are called in the trigger month, first in line
- Ad (5 THB) if the customer is digitally active and an ad is worth more than it costs
- A click doubles the estimate: if a call is now worth it, the lead goes to an RM, otherwise they get a second ad the next month
- Otherwise, nothing

[Image: fig-3c-journey-flow.png — first action by segment, and where acted-on leads go]

On top of that, a Thompson sampling bandit learns the best follow-up for investment leads: contact now, wait for a trigger, or do nothing. Since the simulated bank has no record of ads or calls, how customers respond to them is an assumption, and I tested how much the results depend on it.

Benchmark:

- Over ten months, the full pipeline earned 39,000 THB more than doing nothing, against 11,000 for using the score alone and a 79,000 loss for sending an ad to every digital customer
- For high-potential leads, waiting for a trigger earned 95 THB per lead, against 81 for doing nothing and a 23 THB loss for calling straight away
- The bandit's shortfall against the best possible choice was 7.5% over three years and 2.3% over ten
- Waiting for a trigger stayed the best choice for high-potential leads in 58 of 72 response assumptions; it fails when a call works just as well whatever the timing

[Image: fig-3b-strategies.png — net gain of the full pipeline, score only, and ads to everyone]

[Image: fig-3a-bandit.png — net revenue per lead for each follow-up, by tier]

### 4. Build Advice — k-means peer groups plus a mixed-integer linear program

For every RM call about insurance, the advisor groups the customer with similar people (eight peer groups by age, income, family, mortgage and savings) and compares their life cover with the group. Their need is income times 5 plus 2 per dependent, plus the mortgage. A small linear program then picks term life, whole life, savings and a health plan in three bundles, at 5%, 10% and 15% of income, with each bigger bundle keeping at least the cover of the smaller one.

Benchmark:

- About 20 ms per customer, 32 ms at the 95th percentile, well under the one-second target
- 0 of 3,000 bundles over budget
- Peer standing tracks the true coverage gap: correlation −0.85
- Recommended term cover vs what the 107 later term buyers actually chose: correlation 0.90
- The Balanced bundle included the product a customer later bought 73% of the time, the same as always offering term and savings, so product choice is the part to prove on real data

[Image: fig-4-advice.png — one customer's peer comparison, cover gap, talking points and three bundles]

### 5. Track the Journey — rule-based logging

Every customer, every month, ends in exactly one journey (50,000 customer-months), with its cost, revenue and net gain. That's what makes the dashboard add up, and it showed two things the summary hid: hot-lead calls brought in about 70% of the extra revenue, and 65% of hot leads got no action at all, because the product they were offered scored too low for even a 5 THB ad to pay. Giving every hot lead at least an ad is the next experiment.

[Image: fig-5-journey-money.png — revenue, cost and net for each journey, and the path from revenue to net gain]
