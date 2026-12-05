## How each step works, and how I checked it

Because the simulated bank keeps an answer key (the true life events, hidden traits and true chance of buying for every customer), every step can be scored against the truth, which real data never allows. Here's what each step uses and how it scored.

### 1. Score Customers — Tweedie GLM with a seasonal trend adjustment

Each customer gets an expected revenue for the next 3 months, one model per product line. I used a Tweedie model because revenue is zero for most customers and occasionally large, which is exactly the shape it's built for.

Here are nine customers as of June 2025. Three of them bought something in the next 3 months, and only one bought both, which is already more than a random nine would show: only 135 of the 5,000 customers did.

| Customer | Insurance revenue, next 3 months (THB) | Investment revenue, next 3 months (THB) |
| --- | --- | --- |
| C0000613 | 0 | 0 |
| C0003123 | 0 | 0 |
| C0000253 | 0 | 0 |
| C0001482 | 0 | 7,900 |
| C0003537 | 0 | 0 |
| C0004913 | 0 | 0 |
| C0002713 | 0 | 0 |
| C0001361 | 4,808 | 0 |
| C0000334 | 1,635 | 5,420 |

Across all 105,000 customer-months in the training data, 96.6% bring in nothing at all. Insurance revenue is zero 98% of the time; when it isn't, the median is about 3,400 THB and the largest is 35,500. The top 1% of customer-months hold 80% of insurance revenue and 93% of investment revenue. An ordinary regression gets pulled around by those few large values, and a buy/no-buy model throws the amounts away. A Tweedie model handles both: a big spike at zero and a long tail of sales.

To keep the test honest, the model is refitted every month from December 2024 to September 2025 using only data the bank had at the time, then graded on what customers actually bought.

#### Which features carry the signal

The coverage gap was the feature I expected to lead insurance. It does carry signal: ranking customers by the gap alone gets 54% of the full model's Gini. But coverage need alone gets 94%, and when I dropped the gap and refitted, the model lost nothing, because the gap is built from income, family and current cover, which the model already has. It's still the most useful number for the RM to say out loud, which is why the advisor is built around it.

For investment, deposits alone get 97% of the full model's ranking power, and money sent to brokers 80%. The "investing elsewhere" signal is real; it just overlaps with being wealthy.

[Image: fig-0b-feature-power.png — ranking power of each feature alone, as a share of the full model's Gini]

I used single-feature power rather than the usual permutation importance because the features overlap heavily. Shuffle income and the model leans on deposits instead, so a strong feature can look useless.

Triggers don't show up in this chart at all: shuffling every trigger feature together moved the insurance Gini from 0.47 to 0.45. Their value isn't in the monthly score. It's in acting the same month, which is why they get their own step next.

Scorecard:

- The top 10% of customers brought in 57% of next quarter's investment revenue and 34% of insurance revenue (a random list gets 10%)
- Gini of 0.66 for investment and 0.45 for insurance
- The GLM beat gradient boosting (LightGBM) on both lines: 0.55 and 0.41
- Against a classic buy/no-buy model (logistic regression on the same features), the top 10% by expected revenue reached 57% vs 45% of investment revenue and 34% vs 29% of insurance revenue, catching about the same number of buyers

[Image: fig-2a-scoring-ranking.png — revenue reached by share of customers called, and revenue by predicted decile]

[Image: fig-2b-scoring-models.png — Tweedie GLM vs gradient boosting]

The trend adjustment rescales each product line to recent market conditions using last year's season and this year's growth. It cut the error on predicted totals from 41% to 34% for investment. A perfect model would still miss by about 15%, so the gain is real but modest with only two years of history.

[Image: fig-2c-scoring-trend.png — calibration error by adjustment method]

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
