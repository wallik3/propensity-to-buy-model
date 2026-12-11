# LinkedIn Post 1: Propensity-to-Buy POC

Mirror of the Claude Docs draft (https://claude.ai/artifact/EqxajnYMtUvJ1gCrY6URd2), 11 Dec 2026.
The doc is the working copy. All data is simulated.

Post 1 draft: two topics a data scientist can build for health insurance sales, a solution on top of each, and how the bought rate and margin change. All data is simulated.

## Intro

Suppose we are health insurance agents. We would like to target customers who are likely to buy and least likely to over-claim because of a hidden health trait, and to sell more through the right insurance package for their segment and health risk. If they have a high hidden health risk, they will most likely be charged more to balance the risk. So there are 2 sequential topics that data scientists can produce here, each with its own framework and a solution on top:

1. Propensity-to-buy: rule-based + ML-based. Solution: maximise the bought rate with a multi-armed bandit
2. Risky customers: pure premium modelling. Solution: risk-based pricing per segment with LP

   With these 2 topics, you can now classify whether a customer is likely to buy and whether they have a hidden health trait. This is helpful for leading customers and for insurance dynamic pricing. For customers who are clean in health, we charge them low. For those with a hidden health risk, if we don't reject them, we can charge them a higher price to balance volume and risk.

At the end, we track how the bought rate and the margin change before and after applying the solutions.

![The two topics and the result](img/fig-p1-flow.png)

*Figure: the two topics, the solution on top of each, and the result.*

This comes from my own experience building these systems plus a lot that the data community has shared. Everything runs on a simulated bank of 20,000 customers over 24 months, with policies, claims and card transactions, so no real customer data is involved.

## 1. Propensity-to-buy model

We mix rule-based leads, which the insurance industry has traditionally always used, with an ML score. Rule-based: we classify each lead into 3 categories, hot, warm and cold. The ML score sorts them into high, medium and low.

- Rule-based: a lead turns hot or warm when a life event shows up in their transactions, such as a hospital bill, a job change, a bonus or a salary raise. It stays hot for as long as that event still lifts buying. A hospital bill keeps a customer hot for the month it shows up and the two after; a bonus or a raise keeps them hot only for the month it lands, then warm for one more.
- ML-based: a calibrated logistic regression on 44 features from the bank's own tables: profile, income and spending read from transactions, card payments at hospitals and clinics, and premiums paid to other insurers. Every month it ranks customers without a policy. The top 10% is high, the next 20% medium, the rest low.

In this post we show the results, and the next post will show in detail, with code, how we implement them.

### The 3×3 grid

The grid is based on customers without a policy, scored every month from December 2024 to September 2025 by a model trained only on earlier months: 140,310 customer-months, of which 1.2% bought within 3 months.

![3x3 grid](img/fig-p1-grid.png)

*Figure: bought rate by ML tier and temperature, with the average of each row and column.*

- The ML tier separates the most: 4.0% buy in the high tier against 0.6% in the low tier.
- Temperature adds on top: hot leads buy at 4.0% against 1.2% for cold ones, and inside the high tier at 7.3% against 3.6%.
- Hot and high buy at 7.3%, 5.9 times the average. The contact list goes tier first, then temperature (#1 to #9). In the medium tier, warm leads bought more than hot ones this time (2.9% against 1.8%), on only 452 hot customer-months.

### The ML scorecard

The model's out-of-time AUC is 0.76, and its top 10% holds 32% of next quarter's buyers. The top features, ranked by how much AUC the model loses without them:

1. Affordability, the premium as a share of income. Customers for whom the premium is under 3% of income buy at 2.9%; above 9%, at 0.1%. It ranks leads better than income alone.
2. Cover held elsewhere. Customers already paying premiums to another insurer buy at 0.4% against 1.3%. Those payments show up in transactions, so they are a cheap signal to move a lead down the list.
3. Family. Customers with dependents buy at 1.5% against 1.0%.
4. Life-event triggers. A hospital bill in the last 3 months lifts buying from 1.2% to 3.9%. Few customers have one in any month, so it barely moves the AUC. That is why it works better as a rule on top of the score (the temperature) than as one more feature.
5. Medical spending and app activity add little.

Age and occupation matter on their own, but add nothing once affordability is in, because the tariff sets the premium by age.

The score is also calibrated, so a 3% score means about 3 in 100 of those customers buy. The ridge penalty is chosen on the last 3 training months, and a seasonal factor (actual over predicted buyers in the same months a year earlier) puts the level back, since buying follows the tax season. Out of time, the predicted rate averages 1.37% against 1.24% actual, and the bottom nine tenths of scores land within 0.2 points of what they bought. The top tenth runs high: 5.2% predicted against 4.0% bought.

![Scorecard](img/fig-p1-scorecard.png)

*Figure: what drives the score, how well it is calibrated, and the scores of buyers against non-buyers on a plain scale.*

Buyers score about 2.5 times higher than non-buyers at the median (2.1% against 0.8%), but the two groups overlap: the high tier holds 32% of buyers, and 32% are still in the low tier.

Final pipeline: it runs every month, and each lead stays open for 3 months, since our leads expire after 3 months.

### Solution: a channel bandit to maximise the bought rate

The grid says who to contact first. How we reach them matters too. An agent call costs about 100 THB, an SMS 5 and an app push 1, and each channel works better on some leads than on others. We don't know by how much until we try.

A multi-armed bandit learns it from sales. For each cell of the grid, Thompson sampling keeps a guess of each channel's bought rate, draws from it, and sends each offer through the channel with the highest draw. As sales come in, the guesses sharpen and offers move to the best channel. The simulation runs 36 months of 1,500 offers a month from the ML grid, with results known 3 months after each offer. The bandit learns on the earlier monthly contact lists, and we grade the last 3 months on lists it never saw, using only what it learned before them.

The channel effects are a mock-up, set by hand, since the simulated bank never tested channels: a call lifts buying most for hot leads, app push for cold ones, and SMS sits in between. An app push only reaches customers who use the app, 88% of the leads, and sells nothing to the rest. The bandit is told neither.

- In the last 3 months the bandit sells 5.24% of offers, against 3.84% with agent calls only and 5.30% for an oracle that knows the best channel in every cell. Margin per offer goes from 238 to 460 THB, helped by cheaper channels.
- Always using app push is the rule to beat, since most leads are high-tier and cold, where app push sells best. It reaches 5.02%. The bandit is 0.22 points ahead, in all 20 runs, mostly because it calls hot high-tier leads, where a call sells 9.7% against 6.4% for an app push.
- Learning costs something. The bandit trails always app push for the first 8 months and leads from month 9. Its margin per offer ends level with app push (460 against 462 THB), since app push is the cheapest channel. An equal A/B split reaches 4.36%.
- In a real bank nobody knows these effects up front, so always using app push would be a guess. The bandit finds out from sales.

![Channel bandit](img/fig-p1-channels.png)

*Figure: bought rate by cell and channel, each policy's bought rate and margin per offer in the last 3 months, and the bandit against always app push month by month.*

## 2. Claim risk modelling: pure premium to risk level

Hidden health is what makes a customer over-claim, and the bank can't see it directly. A pure premium model predicts each customer's expected claims per month of cover from what the bank can see: age, region, the package, and past hospital and clinic payments on their card. We fit one Tweedie GLM per benefit, inpatient for every policy and outpatient for the rider. A Tweedie distribution has a spike at zero and a long right tail, which is the shape of claims: most months have none, and a few are very large. Customers are then ranked: the lowest 40% are preferred, the next 40% standard and the top 20% substandard. We assume every contract runs a quarter and renews, and the price can be reset on claims at each renewal, so the model looks 3 months ahead, one contract term.

- Claims are hard to predict. 75% of policyholder rows have no claim over the next 3 months, and the top 1% of rows hold 66% of all claims paid.
- Tweedie ranks claims best of the seven models we tried, with a Gini of 0.379 averaged over 10 out-of-time months. Frequency × severity comes close (0.372) but needs two models per benefit, and Tweedie beat it in 8 of the 10 months on both Gini and deviance. A Poisson GLM is next (0.368) and LightGBM last (0.325). Each GLM's penalty is tuned on the last 3 training months, so none gets an unfair edge.
- The Tweedie power can be read from the data. The profile likelihood peaks at 1.6 for inpatient claims, the value used to simulate them, with data up to December 2024 and up to September 2025. Outpatient peaks at 1.30 to 1.35 (simulated with 1.3).
- To be fair to the other models, the simulated claims are built as Tweedie (a Poisson number of bills a month, each gamma-sized), which suits a Tweedie model. On real data, check the power with a profile likelihood before trusting it.
- A model that knew each customer's hidden health would reach a Gini of 0.54, so the bank's own data gets about 70% of what can be learned.
- The risk levels separate actual claims: 366 THB per month of cover for preferred, 932 for standard and 1,917 for substandard, 5.2 times as much as preferred.
- Hot leads are riskier: 39% of them are substandard, against 18% of cold leads. The same hospital bill that makes someone want cover also predicts their claims.

![Pure premium](img/fig-p1-tweedie.png)

*Figure: Gini by model, the Tweedie power the data pick, and actual claims by risk level.*

Put topics 1 and 2 together and a hot, high lead who is also substandard is someone to sell to at a higher price. That is where risk-based pricing comes in.

From experience: the model accuracy can be improved significantly if we have biometric data. An insurance company that sells phones, which knows your bedtime or has sensor data, is at an advantage.

### Solution: risk-based pricing per segment with LP

We must ensure that the package for each segment does not make our company lose money overall. To prevent a loss, for high-risk customers we need to increase the price to compensate for the risk.

There are 3 sub-modules here:

1. What the segments should be: claim risk plus attributes found statistically
2. A price test, to learn how buyers react to price
3. Using LP to find the right package and price for each segment

Segments. Information value (optbinning) ranks 18 candidate attributes by how well they separate buyers. Income (0.71) and age (0.59) come out on top. A premium-to-income ratio ranks first (0.92) but is built from those two, so it is left out. Optimal 2D bins on income and age give six behaviour bins, from B1 (income of 33k THB a month or more and under 46, 6.0% buy) to B6 (55 and over with income under 33k, 0.06% buy). Crossed with the 3 risk levels, that makes 18 segments.

Price test. To set a price, the LP needs to know how buyers react to it, and the bank's history never had a price change. So before pricing we run a test (simulated): from September to November 2024, the top 5,000 leads of the grid each month get an SMS offer of the standard plan at a random price, from 0.5 to 1.5 times list. That is 15,000 offers, 593 sales and 75,000 THB of SMS. The bought rate falls from 7.9% at half price to about 2% at 1.5 times list, an elasticity of 1.36 (standard error 0.13): a 10% higher price loses about 12% of buyers. The simulation's true value is 1.6, so the test comes in about two standard errors low. The LP runs on what the test measured, as it would for real.

LP. Each month, for every segment, the bank estimates take-up, premium, expected claims from the Tweedie model and margin over 3 years of quarterly renewals for each of 16 packages at each of 10 prices. The LP picks one package and one price per segment, or none, for the most expected margin, under three rules:

- each segment's expected loss ratio stays between 45% and 65%, so the price follows the risk
- the premium is at most 5% of the segment's income
- the loss ratio of the whole book stays under 60%

What it does:

- The list tariff prices by age alone. On the 1M plan at list, the expected loss ratio runs from 27% in B6-preferred to 110% in B3-substandard, so healthy segments pay too much and risky ones too little. The LP corrects both. In September 2025, B1 pays 0.8 times list if preferred, 1.1 if standard and 1.5 if substandard; B2 pays 0.7, 0.9 and 1.0.
- In 22 of the 23 bin-months with more than one risk level on offer, the price rose with risk, and in the other it stayed level. Over the offers made, preferred paid 1.12 times list on average, standard 1.19 and substandard 1.21.
- The test found buyers not very price sensitive, so where the band allows, the LP prices above list.
- 11 of 18 segments get an offer in September 2025, all on 1M or 3M plans without a copay. The other 7 either can't afford a package priced for their risk or lose money on every one. The outpatient rider was chosen in 2 of 75 segment-months.

![Risk-based pricing](img/fig-p1-pricing.png)

*Figure: the price test, and the LP's package and price per segment in September 2025.*

## Before vs after

We track the bought rate and the margin per offer over the same 36 simulated months of 1,500 offers, adding one change at a time, and grade the last 3 months, on contact lists held out from learning. Margin is the true margin over 3 years of quarterly renewals at the offered price (premium after 25% expenses, minus true expected claims) minus the contact cost, graded on the simulation's answer key and averaged over 20 runs.

- Before: temperature rules, agent calls, and one standard plan (1M, no copay) at list price. 1.82% bought, 32 THB per offer.
- With the ML score, in grid order: 3.84%, 238 THB.
- With the channel bandit: 5.24%, 460 THB.
- With LP risk-based pricing (after): 4.35%, 647 THB.

From before to after, the bought rate goes from 1.82% to 4.35% and the margin per offer from 32 to 647 THB. Pricing gives back part of what the bandit gained in bought rate: segments that lose money get no offer, so the list reaches further down the grid, and prices go up more often than down. Each sale then earns much more. Knowing the best channel up front would add little (4.44%, 665 THB).

![Before and after](img/fig-p1-result.png)

*Figure: bought rate and margin per offer, before, after each step, and after.*

## Glossary

- Hot, warm, cold: lead temperature from rules on life events seen in transactions. Hot means a recent event that lifts buying, warm one that is fading, cold none.
- High, medium, low: the ML tier. The top 10% of scores each month, the next 20%, and the rest.
- Bought rate: the share of customers, or of offers, that turn into a policy within 3 months.
- AUC: the chance that the model scores a random buyer above a random non-buyer. 0.5 is a coin flip, 1.0 is perfect.
- Calibrated: the predicted chance matches what happens. Of customers scored at 3%, about 3% buy.
- Out of time: tested on months after the ones the model was trained on, the way it would run for real.
- Channel: how an offer reaches a lead: an agent call, an SMS or an app push.
- Multi-armed bandit: a test that moves offers to the option that is doing better while it is still learning, so less is lost on the weaker options than in a fixed A/B split.
- Thompson sampling: a bandit rule. For each option it draws a plausible bought rate from what it has seen so far and picks the one with the highest draw.
- Oracle: a policy that knows the true answer up front. It sets the upper bound on what testing can gain.
- Pure premium: the expected claims per month of cover, before costs and profit.
- Tweedie GLM: a regression for amounts that are often zero and sometimes large. Its power, between 1 and 2, sets how the spread grows with the mean.
- Gini: how well a model ranks customers by claims. 0 is random; here a model that knew everyone's hidden health would reach 0.54.
- Preferred, standard, substandard: risk levels from the pure premium. The lowest 40%, the next 40% and the top 20%.
- Loss ratio: claims paid divided by premium earned. Above 1.0 the insurer loses money before any costs.
- Information value: how well one attribute separates buyers from non-buyers. Above 0.3 counts as strong.
- Price test: offers sent at random prices to measure how take-up responds to price.
- Price elasticity: how much take-up falls for a 1% higher price. At 1.36, take-up falls about 1.4%.
- Price multiple: the price as a multiple of the list tariff. 1.2 means 20% above list.
- LP (linear programming): picks the best choice under constraints. Here, one package and one price per segment with the most expected margin, within a loss ratio band, an affordability cap and a loss ratio cap for the whole book.

*All data in this post is simulated.*
