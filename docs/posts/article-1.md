# LinkedIn article: the right customers for health insurance

Mirror of the Claude Docs draft (https://claude.ai/artifact/2syEeKp7743g2bK78gTdZs), 12 Dec 2026.
The doc is the working copy. All data is simulated.

## The goal

As health insurance agents, we want customers who are likely to buy, and we want to avoid customers who over-claim.

Say we can make 1,500 offers a month, and about 14,000 customers have no policy yet. Which 1,500 should we pick?

In this article, I'll show how we pick them, measured by two KPIs:

1. Bought rate: % of offers that turn into a policy within 3 months.
2. Margin per offer: what an offer earns after claims and the cost of contact. A customer who over-claims costs more in claims (ค่าสินไหมทดแทน) than they pay in premium (เบี้ยประกัน).

By the end, you'll see how we took the bought rate from 1.82% to 4.35% and the margin per offer from 32 to 647 THB.

This comes from my own experience plus a lot that the data community has shared. All data here is simulated.

The code is on GitHub at [github.com/wallik3/propensity-to-buy-model](https://github.com/wallik3/propensity-to-buy-model), and each section below links to the notebook that produces its numbers.

## Data

Suppose we work for a bancassurance business, a bank that sells insurance as an agent (ธนาคารที่เป็นตัวแทนขายประกัน). We sell only health insurance on quarterly contracts that renew. The simulated bank has 20,000 customers over 24 months, January 2024 to December 2025:

| Table | One row is | Rows | What we use it for |
| --- | --- | --- | --- |
| Customers | a customer: age, income, occupation, dependents, region, app user or not | 20,000 | profile features |
| Transactions | a card or account transaction | 5.9 million | income, spending, hospital and clinic bills, premiums paid to other insurers, life events |
| Purchases | a health policy bought | 1,548 | the target: bought within 3 months (0/1) |
| Policies | a policy held, with its package and premium | 6,821 | who already has cover |
| Claims | a claim, with the amount paid | 17,169 | the target of the claim model |

The bank has no record of which channel reached a buyer, so we learn that by testing (section 1).

The performance period is 3 months, one contract term. A lead counts as bought if they buy within 3 months of the offer, and the claim model predicts claims over the next 3 months of cover.

![Which months the article uses](img/fig-a1-timeline.png)

*Figure: which months each part of the article uses.*

Code: [01_synthetic_data](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/01_synthetic_data.ipynb) walks through the simulated bank, which [data/generator.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/data/generator.py) builds.

## Solution

We built one solution for each KPI:

1. Bought rate: a propensity-to-buy model, rule-based temperature mixed with an ML score, ranks who is likely to buy. A multi-armed bandit, a simple form of reinforcement learning, then picks the channel (agent call, SMS or app push) for each segment.
2. Margin per offer: a pure premium model estimates each customer's claims over the performance period. Linear programming (LP) then picks a package and a price for each segment, so risky customers pay for their risk.

![One solution for each KPI, and the result](img/fig-a1-flow.png)

*Figure: the two KPIs, the model and solution behind each, and the result.*

Together, they reach more customers who buy, and price the risky ones to cover their claims.

Code: [pipeline/run.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/pipeline/run.py) runs each month's flow, from the scores to the contact list.

## 1. Bought rate

Two modules: a propensity model ranks who to contact, then a multi-armed bandit picks how to reach them.

### Propensity

We frame the problem as: who will buy health insurance within the next 3 months? An ML model learns that from past months.

Some leads go stale fast. A month or two after a life event, the chance of buying drops a lot. That is why we add rule-based temperature (hot, warm, cold), which insurers commonly use.

Each month, every customer without a policy gets a temperature from the rules and a tier from the ML score: high (top 10%), medium (next 20%) or low. Here's how the two compare on the leads the rules picked and an agent called, July to September 2025: 4,500 offers, 1.82% bought. That is the "before" in the result at the end.

![Bought rate by ML tier and temperature, called leads, July to September 2025](img/fig-a1-grid.png)

*Figure: bought rate by ML tier and temperature. Leads the rules picked and an agent called, July to September 2025.*

- The ML tier separates the most: 6.4% of high-tier leads bought, against 0.4% of low-tier ones.
- Temperature adds on top. In the high tier, hot leads bought at 10.4% and cold ones at 3.4%. Part of that gap is the call itself, which this simulation makes stronger for hot leads.
- The rules put 60% of the calls on low-tier leads. So the new contact list goes tier first, then temperature.

Code: the last section of [03_scoring](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/03_scoring.ipynb) has these numbers, and [pipeline/run.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/pipeline/run.py) orders the contact list by tier, then temperature.

### Rule-based temperature scorecard

We set the rules from how buying changes in the months after a life event shows up in transactions. Every event lifts buying most in the month it shows up, then fades, so each one keeps a lead hot or warm for a while:

- A hospital bill: hot for the month it shows up and the next, then warm for one more.
- A job change: hot for 1 month, then warm for 2.
- A bonus or a salary raise: warm for the month it lands.

On the same called leads, hot ones bought at 5.2%, warm ones at 2.1% and cold ones at 0.9%. A hot lead after a job change bought at 5.5%, and after a hospital bill at 5.1%. Most calls (61%) still went to cold leads, because the three months had only about 600 hot and 1,150 warm leads.

![Bought rate of called leads by temperature and the event behind it](img/fig-a1-temperature.png)

*Figure: bought rate of called leads by temperature and the event behind it, July to September 2025.*

Code: [02_features_and_triggers](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/02_features_and_triggers.ipynb) measures how long each event lifts buying and sets the rules from it. The rates on the called leads are in the last section of [03_scoring](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/03_scoring.ipynb).

### Propensity ML scorecard

The model's out-of-time AUC is 0.76, and its top 10% holds 32% of next quarter's buyers, measured on everyone without a policy from December 2024 to September 2025. The top features, ranked by how much AUC the model loses without them, with the bought rate of the called leads:

1. Affordability, the premium as a share of income. Leads whose premium is under 3% of their income bought at 4.6%; above 9%, at 0.1%. It ranks leads better than income alone.
2. Cover held elsewhere. Leads already paying premiums to another insurer bought at 0.6%, against 2.0%. Those payments show up in transactions, so they are a cheap signal to move a lead down the list.
3. Family. Leads with dependents bought at 2.2%, against 1.5%.
4. Life-event triggers. A hospital bill in the last 3 months lifts buying from 1.4% to 4.1%, but few customers have one in any month, so it barely moves the AUC. It works better as a rule on top of the score (the temperature) than as one more feature.
5. Medical spending and app activity add little.

![What drives the ML score](img/fig-a1-scorecard.png)

*Figure: what drives the score, and the bought rate of called leads for each driver.*

Code: [03_scoring](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/03_scoring.ipynb) tests the model out of time, ranks the feature groups by AUC lost, and splits the called leads by each driver. The model is [scoring/buy.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/scoring/buy.py).

### Multi-armed bandit: pick the right channel

Our goal is to pick the right channel for each segment: an agent call (about 100 THB), an SMS (5 THB) or an app push (1 THB). We can't just take the best channel from history. The bank has no record of which channel reached a buyer, and a channel that was never tried would be missed. A multi-armed bandit keeps trying every channel while it moves offers to the one that sells best, so it learns each channel's bought rate in each segment as sales come in.

We pick per segment (the 9 cells of the grid) instead of per person, because a customer buys a policy at most once. Unlike an e-commerce platform has many purchases per person to learn from; we don't.

Each month, the bandit picks a channel for each of 1,500 offers from the grid, and sees who bought 3 months later. For each cell, Thompson sampling keeps a guess of each channel's bought rate, draws from those guesses, and sends each offer through the channel with the highest draw.

![The bandit's monthly loop](img/fig-a1-bandit-loop.png)

*Figure: the bandit's monthly loop. Results arrive 3 months after each offer.*

We simulate 36 months, 20 times. The bandit learns on the earlier contact lists, and we grade the last 3 months on lists it never saw. The channel effects are a mock-up set by hand: a call lifts buying most for hot leads, an app push for cold ones, and an SMS for warm ones. An app push also works better on high-tier leads and reaches only app users (88% of leads). The bandit is told none of this.

The first months are close to random, and the bandit gets better as results come in. It trails always using app push for the first 8 months and leads from month 9. In the last 3 months:

- The bandit sells 5.24% of offers, against 3.84% with agent calls only, 5.02% with app push only, and 5.30% for an oracle that knows the best channel in every cell.
- Most of its edge over app push comes from calling the hot high-tier leads, where a call sells 10.4% against 7.1% for an app push.
- Margin per offer goes from 238 THB with calls only to 460 THB, level with always app push (462 THB), the cheapest channel.

![Channel bandit results](img/fig-a1-channels.png)

*Figure: bought rate by cell and channel and by policy, both in the last 3 months, and the bandit against always app push month by month.*

Each cell learns at its own pace. The cold high-tier cell gets about 1,170 offers a month, and by month 12 the bandit sends 90% of them by app push. In the hot high-tier cell it settles on calls, 97% in the test months. Where the channels sell about the same, as for warm high-tier leads (4.3% to 4.7%), it keeps splitting the offers, which costs little. Small cells learn slowly: hot medium-tier leads get about 45 offers a month, and in 4 of the 20 runs the bandit still sends most of them by SMS in the test months, though a call sells best there.

![What the bandit learns in each cell](img/fig-a1-bandit-learn.png)

*Figure: what the bandit learns in each cell. Left, the share of offers by channel each month; right, its estimate of each channel's bought rate going into the test months.*

Code: [06_channel_bandit_and_value](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/06_channel_bandit_and_value.ipynb) runs the 36-month simulation and shows what the bandit learns in each cell. The bandit is in [bandit/channel.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/bandit/channel.py).

## 2. Margin per offer

Two modules: a claim model estimates each customer's risk, then LP picks the package and price for each segment.

### Claim model

Hidden health makes a customer over-claim, and the bank can't see it directly. A pure premium model predicts each customer's claims per month of cover from what the bank can see, such as age, income, region, the package, and past hospital and clinic bills on their card. We fit one Tweedie GLM per benefit, inpatient and the outpatient rider. Customers are then ranked: the lowest 40% are preferred, the next 40% standard and the top 20% substandard.

Claims need a policy, so we test the claim model on policyholders over 10 out-of-time months, December 2024 to September 2025:

- Claims are hard to predict. 75% of policyholder rows have no claim over the next 3 months, and the top 1% of rows hold 66% of all claims paid.
- Tweedie ranks claims best of the seven models we tried, with a Gini of 0.379. LightGBM came last at 0.325.
- A model that knew each customer's hidden health would reach 0.54, so the bank's data gets about 70% of what can be learned.
- The risk levels separate actual claims: 366 THB per month of cover for preferred, 932 for standard and 1,917 for substandard.
- Hot leads are riskier. Of the leads the rules called in July to September 2025, 41% of the hot ones were substandard, against 18% of the cold ones. The same hospital bill that makes someone want cover also predicts their claims.

![Claim model](img/fig-a1-claims.png)

*Figure: Gini by model, the Tweedie power the data pick, and actual claims by risk level.*

Code: [03_scoring](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/03_scoring.ipynb) compares the seven claim models and sets the risk levels, and its last section has the risk mix of the called leads. The models are in [scoring/claims.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/scoring/claims.py).

### Package and price for each segment

A hot, high lead who is also substandard is still someone to sell to, at a higher price. Three steps set that price:

1. Segments. Income and age separate buyers best (information value 0.71 and 0.59). Optimal 2D bins on the two give six behaviour bins, which make 18 segments with the 3 risk levels.
2. Price test. The bank never changed its prices, so we run a simulated test from September to November 2024, before the LP starts: 15,000 SMS offers of the standard plan at random prices from 0.5 to 1.5 times list. Take-up falls about 1.4% for each 1% higher price.
3. LP. Each month, for every segment, the LP picks one of 16 packages at one of 10 prices, or no offer, for the most expected margin. Expected margin adds up, over the segment's leads, the chance each one buys at that price times what a sale earns over 3 years (premium after 25% expenses, minus expected claims), minus the cost of contact. Each segment's expected loss ratio must stay between 45% and 65%, the premium at most 5% of income, and the whole book's loss ratio under 60%.

Price follows risk. In September 2025, customers earning 33k THB a month or more and under 46 (bin B1) pay 0.8 times list if preferred, 1.1 if standard and 1.5 if substandard. 11 of the 18 segments get an offer. The other 7 either can't afford a package priced for their risk or lose money on every package.

![Risk-based pricing](img/fig-a1-pricing.png)

*Figure: the price test, and the package and price per segment in September 2025.*

In every segment and month with an offer, the LP took the highest price its constraints allowed. Buyers here are not very price sensitive, so a higher price earns more per lead even after the buyers it loses. The loss-ratio band, which moves with risk, sets how high the price can go.

![Why bin B1 pays 0.8, 1.1 and 1.5 times list](img/fig-a1-objective.png)

*Figure: the LP's objective for bin B1 by price, September 2025.*

Code: [04_segments](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/04_segments.ipynb) builds the segments, and [05_pricing_lp](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/05_pricing_lp.ipynb) runs the price test and the LP and shows where the LP's price sits. The LP is [packages/optimize.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/packages/optimize.py), with its costs and limits in [packages/assumptions.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/src/ptb/packages/assumptions.py).

## Before vs after

We add one change at a time over the same 36 simulated months of 1,500 offers, and grade the last 3 months on contact lists held out from learning. Margin is the true margin over 3 years of quarterly renewals at the offered price (premium after 25% expenses, minus true expected claims), minus the contact cost, averaged over 20 runs.

- Before: temperature rules, agent calls, and one standard plan (1M, no copay) at list price. 1.82% bought, 32 THB per offer.
- With the ML score, in grid order: 3.84%, 238 THB.
- With the channel bandit: 5.24%, 460 THB.
- With LP risk-based pricing (after): 4.35%, 647 THB.

From before to after, the bought rate more than doubles and the margin per offer goes from 32 to 647 THB. Pricing gives back part of what the bandit gained in bought rate: segments that lose money get no offer, so the list reaches further down the grid, and prices go up more often than down. Each sale then earns much more. Knowing the best channel up front would add little (4.44%, 665 THB).

![Before and after](img/fig-a1-result.png)

*Figure: bought rate and margin per offer, before, after each step, and after.*

Code: [06_channel_bandit_and_value](https://github.com/wallik3/propensity-to-buy-model/blob/main/notebooks/06_channel_bandit_and_value.ipynb) grades each step, and `python -m ptb.pipeline` runs it all. [make_figs_a1.py](https://github.com/wallik3/propensity-to-buy-model/blob/main/docs/posts/src/make_figs_a1.py) draws the figures.

## What's next

This article stops at the sale. Next, I want to add:

1. Renewals. Margin here assumes every policy stays 3 years at the price it was sold at, so nothing stops the LP from taking the highest price its limits allow. A higher price can also make more customers lapse at renewal. A lapse model would turn margin per offer into lifetime value and give the LP a real trade-off. That is the next article.

   Framework: a discrete-time survival model, a logistic regression with one row per policy at each quarterly renewal, gives the chance of lapsing from the price, its share of income, tenure and recent claims. Lifetime value adds up each quarter's margin times the chance the policy is still on the books, and the LP maximises take-up times lifetime value. A renewal price test, like the one for new sales, measures how lapses respond to price.
2. Monitoring. The models are refitted every month, so each month should also check that their inputs haven't drifted and that predicted buyers still match actual ones.

   Framework: a population stability index (PSI) for each input compares this month's customers with the training months, so drift shows up right away. Actual against expected buyers and the out-of-time AUC follow once the 3-month outcomes arrive. Each check has a threshold that raises an alert.
3. Matching leads to agents. The bandit picks a channel for each segment; the same approach could decide which telesales agent gets which lead.

   Framework: a bandit learns each agent's bought rate in each segment, as it does for channels, and an assignment LP gives leads to agents for the most expected sales, within the number of calls each agent can make a day.

## Glossary

- Hot, warm, cold: lead temperature from rules on life events seen in transactions. Hot means a recent event that lifts buying, warm one that is fading, cold none.
- High, medium, low: the ML tier. The top 10% of scores each month, the next 20%, and the rest.
- AUC: the chance that the model scores a random buyer above a random non-buyer. 0.5 is a coin flip, 1.0 is perfect.
- Out of time: tested on months after the ones the model was trained on, the way it would run for real.
- Multi-armed bandit: a test that moves offers to the option doing better while it is still learning, so less is lost on the weaker options than in a fixed A/B split.
- Thompson sampling: a bandit rule. For each option it draws a plausible bought rate from what it has seen so far and picks the highest draw.
- Oracle: a policy that knows the true answer up front, the upper bound on what testing can gain.
- Pure premium: the expected claims per month of cover, before costs and profit.
- Tweedie GLM: a regression for amounts that are often zero and sometimes large, like claims.
- Gini: how well a model ranks customers by claims. 0 is random.
- Loss ratio: claims paid divided by premium earned. Above 100% the insurer loses money before any costs.
- Information value: how well one attribute separates buyers from non-buyers. Above 0.3 counts as strong.
- LP (linear programming): picks the best choice under constraints. Here, one package and one price per segment.
