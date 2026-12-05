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

[Image: fig-1-triggers-mf.png — detection precision and recall, and how fast each trigger's effect fades]

### 3. Choose Actions — expected-value rules, plus a bandit for follow-up timing

Each customer gets whichever action is expected to earn more than it costs:

- RM call (100 THB) if a call is worth more than it costs and more than an ad; hot leads are called in the trigger month, first in line
- Ad (5 THB) if the customer is digitally active and an ad is worth more than it costs
- A click doubles the estimate: if a call is now worth it, the lead goes to an RM, otherwise they get a second ad the next month
- Otherwise, nothing

[Image: fig-3d-routing-rules-mf.png — the expected-value rules behind each lead's first action, and what a click changes]

[Image: fig-3c-journey-flow-mf.png — first action by segment, mutual fund only]

Benchmark:

- Over ten months, the full pipeline earned 39,700 THB more than doing nothing, against a 3,700 loss for using the score alone and a 182,000 loss for sending an ad to every digital customer. On mutual funds the score alone doesn't pay for its calls and ads; the gain comes from calling customers in their bonus or maturity month

[Image: fig-3b-strategies-mf.png — net gain of the full pipeline, score only, and ads to everyone]

#### Follow-up timing as a bandit problem

The rules above decide who's worth contacting this month. The bandit answers a narrower question for mutual fund leads that aren't hot yet: call now, wait for a trigger, or leave them alone? Nobody knows the answer in advance and a wrong guess costs 100 THB a call, which makes it a good fit for a multi-armed bandit: try the options, keep score, and move leads toward whatever earns the most.

#### The dataset

One row per lead per month, built from step 1's backtest scores for December 2024 to September 2025:

1. Rank all 5,000 customers each month by expected mutual fund revenue and give each a tier: high (top 10%), medium (next 20%) or low (the rest)
2. Drop customers who are already hot leads, since the fast lane calls them anyway
3. Keep 47,266 lead-months: 4,525 high, 9,314 medium and 33,427 low

| Field | Source | Seen by the bandit? |
| --- | --- | --- |
| Tier | Step 1 score | Yes, it's the only context |
| Month of the first bonus or maturity in the next 3 months, if any | Step 2 detector | Only through the "wait for trigger" arm |
| Chance of buying in each of the next 3 months | Simulator's answer key | No |
| How in-market the customer is each month | Simulator's answer key | No |
| Fee if they buy (2% of a typical purchase) | Simulator | Only as the reward, 3 months later |

About 6% of leads get a trigger within 3 months, 9% in the high tier.

#### Arms, reward and the response model

Three arms, each followed for 3 months:

- Immediate: call in the first month
- Wait for trigger: call in the month a bonus or maturity is detected, and never if none comes
- None: no contact

The reward is net revenue over those 3 months: the fee if the customer buys, minus 100 THB if they were called. Most rewards are 0 or −100, and a few are in the thousands.

The simulated bank never recorded calls, so how customers respond is an assumption I added on top of the answer key. In the month of a call, the log-odds of buying rise by 0.2 + 0.8 × in-market, where in-market is 0 normally and about 1 to 1.6 right after a bonus or maturity. A call while the customer isn't in market (below 0.3) lowers the log-odds by 0.5 for the next two months.

#### The algorithm: Thompson sampling with a safe start

The bandit keeps 9 cells, one per tier and arm, each holding a count, a mean reward and a variance. For every lead it:

1. Draws a plausible mean reward for each arm from N(mean, variance / n), with a wide prior (standard deviation 500 THB) until the arm has two results
2. Picks the arm with the highest draw
3. Adds the reward to that cell three months later, once the revenue is in

I used normal draws rather than the usual Beta-Bernoulli because the reward is money, not buy or no-buy, and a 4,000 THB buyer shouldn't count the same as a 300 THB one.

The delay is the hard part. Nothing comes back for the first three months, so plain Thompson sampling assigns those batches blind and pays for a lot of calls. The safe start handles that: until every arm in a tier has 30 results, 80% of that tier's leads go to "none" and only 20% follow the draw. After that it's plain Thompson sampling.

[Image: fig-3e-bandit-loop-mf.png — each month's batch updates the bandit's nine cells three months after it was assigned]

#### Training and testing

There's no training set in the usual sense, because a bandit learns online as rewards arrive. To test it I replayed a 36-month stream of 2,000 leads a month, drawn from the 10 real months. Every policy saw the same leads, and the simulator drew one outcome per lead per arm that all policies shared, so the only difference between policies is what they chose. Each was graded on expected net revenue per lead against an oracle that knows the best arm for each tier.

#### Results

First, the answer the bandit has to find: expected net revenue per lead over 3 months, worked out exactly from the simulator.

[Image: fig-3a-bandit.png — net revenue per lead for each follow-up, by tier]

Waiting wins for high-tier leads because it spends the call only when it's likely to land. Calling straight away loses money in every tier, and for medium and low leads doing nothing is best.

How each policy did over the 36-month stream:

| Policy | Net per lead (THB) | Shortfall vs oracle |
| --- | --- | --- |
| Oracle (knows the best arm) | 17.2 | 0% |
| Always none | 16.1 | 6.8% |
| Thompson, safe start | 15.9 | 7.5% |
| Always wait for trigger | 14.2 | 18% |
| Thompson sampling | 13.4 | 22% |
| UCB | 7.8 | 55% |
| Epsilon-greedy (10%) | 5.6 | 68% |
| A/B test, equal split | −17.9 | 204% |
| Always immediate | −84.5 | 590% |

Over three years the safe-start bandit only matches doing nothing, because most of its cost is the cold start. It does find the answer: in the last six months it sent 97% of high-tier leads to "wait for trigger" and over 99% of the rest to "none". Run for ten years its shortfall falls to 2.3%, while doing nothing stays at 6.8%. Plain Thompson sampling takes about a year to settle, with its shortfall falling from 19 THB per lead in the first six months to 3 THB by month 12.

[Image: fig-3f-bandit-learning-mf.png — shortfall against the oracle by month, and where the safe-start bandit sends high-tier leads]

The right panel shows its one wobble. In month 23, one of only two high-tier leads it called straight away brought in about 8,700 THB. That single result, known three months later, made calling look best, so for months 26 to 28 it sent about 90 high-tier leads a month to an immediate call. They lost money, and once those results came back it went back to waiting. With rewards this lumpy, one big buyer can move the bandit for a quarter.

All of this rests on the response model, so I recomputed the best arm across 72 settings: call lift 0.2, 0.8 or 1.5, timing effect from 0 to 1.2, fatigue on or off, and a call cost of 20, 100 or 200 THB. Waiting for a trigger stayed best for high-tier leads in 58 of them. It loses when a call works just as well whatever the timing, which is exactly what a live bandit would find out at a limited cost.

[Image: fig-3g-bandit-sensitivity-mf.png — the best arm for high-tier leads under each response assumption; the outlined cell is the default]

### 4. Track the Journey — rule-based logging

Every customer, every month, ends in exactly one journey (50,000 customer-months), with its cost, revenue and net gain. That's what makes the dashboard add up, and it showed two things the summary hid: hot-lead calls brought in about 94% of the extra revenue, and 85% of hot leads got no action at all, because their mutual fund score was too low for even a 5 THB ad to pay. Giving every hot lead at least an ad is the next experiment.

[Image: fig-5-journey-money-mf.png — the path from extra revenue to net gain, and net gain by journey, mutual fund only]
