# LinkedIn Post 1: Propensity-to-Buy POC

Mirror of the Claude Docs draft (https://claude.ai/artifact/EqxajnYMtUvJ1gCrY6URd2), 8 Dec 2026.
The doc is the working copy. All data is simulated.

## Intro

Suppose we are health insurance agents. We would like to target customers who are likely to buy and least likely to over-claim because of a hidden health trait, and to sell more through the right insurance package for their segment and health risk. If they have a high hidden health risk, they will most likely be charged more to balance the risk. So there are 3 sequential topics that data scientists can produce here, each with its own framework:

1. Propensity-to-buy: rule-based + ML-based
2. Risky customers: pure premium modelling

   With the first 2 topics, you can now classify whether a customer is likely to buy and whether they have a hidden health trait. This is helpful for leading customers and for insurance dynamic pricing.
3. Best bundle package: LP + multi-armed bandit

   For customers who are clean in health, we charge them low. For those with a hidden health risk, if we don't reject them, we can charge them a higher price to balance volume and risk.

![The three topics](img/fig-p1-flow.png)

*Figure: the three topics and the question each one answers.*

This comes from my own experience building these systems plus a lot that the data community has shared. Everything runs on a simulated bank of 20,000 customers over 24 months, with policies, claims and card transactions, so no real customer data is involved.

## 1. Propensity-to-buy model

We mix rule-based leads, which the insurance industry has traditionally always used, with an ML score. Rule-based: we classify each lead into 3 categories, hot, warm and cold. The ML score sorts them into high, medium and low.

- Rule-based: a lead turns hot or warm when a life event shows up in their transactions, such as a hospital bill, a job change, a bonus or a salary raise. It stays hot for as long as that event still lifts buying. A hospital bill keeps a customer hot for the month it shows up and the two after; a bonus or a raise keeps them hot only for the month it lands, then warm for one more.
- ML-based: a logistic regression on 44 features from the bank's own tables: profile, income and spending read from transactions, card payments at hospitals and clinics, and premiums paid to other insurers. Every month it ranks customers without a policy. The top 10% is high, the next 20% medium, the rest low.

In this post we show the results, and the next post will show in detail, with code, how we implement them.

### The 3×3 grid

The grid is based on customers without a policy, scored every month from December 2024 to September 2025 by a model trained only on earlier months: 140,573 customer-months, of which 1.3% bought within 3 months.

![3x3 grid](img/fig-p1-grid.png)

*Figure: bought rate by ML tier and temperature, with the average of each row and column.*

- The ML tier separates the most: 4.8% buy in the high tier against 0.6% in the low tier.
- Temperature adds on top: hot leads buy at 4.3% against 1.2% for cold ones, and inside the high tier at 9.8% against 4.4%.
- Hot and high buy at 9.8%, 7.7 times the average. The contact list goes tier first, then temperature (#1 to #9).

### The ML scorecard

The model's out-of-time AUC is 0.77, and its top 10% holds 38% of next quarter's buyers. The top features, ranked by how much AUC the model loses without them:

1. Affordability, the premium as a share of income. Customers for whom the premium is under 3% of income buy at 3.1%; above 9%, at 0.2%. It ranks leads better than income alone.
2. Cover held elsewhere. Customers already paying premiums to another insurer buy at 0.4% against 1.4%. Those payments show up in transactions, so they are a cheap signal to move a lead down the list.
3. Family. Customers with dependents buy at 1.6% against 1.0%.
4. Life-event triggers. A hospital bill in the last 3 months lifts buying from 1.2% to 3.9%. Few customers have one in any month, so it barely moves the AUC. That is why it works better as a rule on top of the score (the temperature) than as one more feature.
5. Medical spending and app activity add a little.

Age and occupation matter on their own, but add nothing once affordability is in, because the tariff sets the premium by age.

![Scorecard](img/fig-p1-scorecard.png)

*Figure: what drives the score, and the scores of buyers against non-buyers.*

Buyers score about 3 times higher than non-buyers at the median (2.6% against 0.9%), but the two groups overlap: the high tier holds 38% of buyers, and 32% are still in the low tier.

Final pipeline: it runs every month, and each lead stays open for 3 months, since our leads expire after 3 months.

## 2. Claim risk modelling: pure premium to risk level

Hidden health is what makes a customer over-claim, and the bank can't see it directly. A pure premium model predicts each customer's expected claims per month of cover from what the bank can see: age, region, the package, and past hospital and clinic payments on their card. It models how often someone claims (frequency) and how much each claim costs (severity), and multiplies the two. Customers are then ranked: the lowest 40% are preferred, the next 40% standard and the top 20% substandard.

- Claims are hard to predict. 75% of policyholder rows have no claim over the next 3 months, and the top 1% of rows hold 54% of all claims paid.
- Out of time, the model reaches a Gini of 0.43. A model that knew each customer's hidden health would reach about 0.52, so the bank's own data gets most of what can be learned.
- The risk levels separate actual claims: 315 THB per month of cover for preferred, 776 for standard and 1,838 for substandard, almost 6 times as much as preferred.
- Hot leads are riskier: 46% of them are substandard, against 18% of cold leads. The same hospital bill that makes someone want cover also predicts their claims.

![Risk levels](img/fig-h5-risk.png)

*Figure: actual claims by risk level, and the risk level of leads by temperature.*

Put topics 1 and 2 together and a hot, high lead who is also substandard is someone to sell to at a higher price. That is where topic 3 comes in.

From experience: the model accuracy can be improved significantly if we have biometric data. An insurance company that sells phones, which knows your bedtime or has sensor data, is at an advantage.

## 3. Best bundle package

We must ensure that the package for each segment does not make our company lose money overall. To prevent a loss, for high-risk customers we need to increase the price to compensate for the risk.

There are 3 sub-modules here:

1. What the segments should be: claim risk plus attributes found statistically
2. Using LP to find the right package, with the premium that covers the loss, for each segment. We produce a runner-up for each too, to find experimentally which package sells best.
3. Finding the best package for each segment, starting with the optimal one. If it doesn't sell well, maybe that segment is price-sensitive.

### Segments

Information value (optbinning) ranks 18 candidate attributes by how well they separate buyers. Income (0.71) and age (0.37) come out on top. A premium-to-income ratio ranks first (0.84) but is built from those two, so it is left out. Optimal 2D bins on income and age give six behaviour bins, from B1 (income above 38k THB a month, 3.9% buy) to B6 (54 and over with income under 38k, 0.1% buy). Crossed with the 3 risk levels, that makes 18 segments.

![Segments](img/fig-h6-segments.png)

*Figure: information value of each attribute, and the six bins with their buy rates.*

### LP: package and premium per segment, plus a runner-up

For every segment and each of 16 packages (limit 500k, 1M, 3M or 5M THB, with or without a deductible and an outpatient rider), the bank estimates take-up, premium, expected claims and margin over 3 years from its own models. Each package gets the lowest loading of list price, +10% or +20% that keeps its expected loss ratio within 65%; if even +20% doesn't, it is out. The LP then picks the package with the most expected margin for each segment, with the premium at most 5% of income and the loss ratio of the whole book under 60%. Solving it again without that package gives the runner-up.

- 6 of 18 segments get a package: 3M for the top income bin at every risk level, 1M for preferred and standard customers in the middle bin, and 500k for healthy lower-middle income.
- The other 12 lose money on every package even at +20%, or can't afford it. B6-preferred and B6-standard would make money on 500k, but its premium is 8.6% and 9.7% of their income.
- Loadings did their job early in the backtest. B2-standard got 1M at +10% in December 2024 and B1-substandard 5M at +20% in January 2025, one and two months before list prices alone would have let them in. From March the cost model saw them as less risky, and every package went back to list.
- The outpatient rider is never chosen: it adds nearly as much in expected claims as in premium.

![Packages](img/fig-p1-packages.png)

*Figure: package, loading and runner-up per segment in September 2025, and the loadings over the backtest.*

### Bandit: which package sells best

The LP's choice rests on the bank's own guess of how many prospects take each package. The bandit checks that guess with real offers. Per segment, Thompson sampling splits offers between the LP package and the runner-up, learns each one's take-up from sales, multiplies it by the margin per sale, and moves offers to the one that makes more. We track the bought rate alongside. The simulation runs 36 months of 1,500 offers a month, with results known 3 months after each offer.

- Base simulation: the LP was right in all four segments that have a runner-up, on margin and on bought rate. The bandit confirmed it within about a year, and the testing cost 17 THB per offer over three years.
- To see it change its mind, we mocked up segments that differ in price sensitivity. Preferred customers, who are healthy and can shop around, get a price elasticity of 4, standard 2 and substandard 0.5. In B1-preferred the cheaper 1M plan now sells 5.4% against 4.0% for 3M and brings more per offer (736 against 641 THB). The bandit moved 91% of that segment's offers to 1M by the end and kept the other segments on the LP package. It gained 9 THB per offer over always offering the LP's choice; knowing the answer up front would gain 25.
- The mock-up levels are set by hand. B1-preferred switches at an elasticity of 3; B1-standard would need about 6 and B2-preferred 8. Neighbouring packages are close in price (3M costs about 12% more than 1M), so what mostly separates them is how much each segment wants them.

![Bandit](img/fig-p1-bandit.png)

*Figure: value per offer of the LP package and the runner-up, in the base simulation and the mock-up, and how fast the bandit moves B1-preferred.*

## Glossary

- Hot, warm, cold: lead temperature from rules on life events seen in transactions. Hot means a recent event that lifts buying, warm one that is fading, cold none.
- High, medium, low: the ML tier. The top 10% of scores each month, the next 20%, and the rest.
- Bought rate: the share of customers who bought a policy within 3 months.
- AUC: the chance that the model scores a random buyer above a random non-buyer. 0.5 is a coin flip, 1.0 is perfect.
- Out of time: tested on months after the ones the model was trained on, the way it would run for real.
- Pure premium: the expected claims per month of cover, before costs and profit. Frequency (how often someone claims) times severity (how much a claim costs).
- Gini: how well a model ranks customers by claims. 0 is random; here a model that knew everyone's hidden health would reach about 0.52.
- Preferred, standard, substandard: risk levels from the pure premium. The lowest 40%, the next 40% and the top 20%.
- Loss ratio: claims paid divided by premium earned. Above 1.0 the insurer loses money before any costs.
- Risk loading: an extra charge on the list price (+10% or +20% here) for a segment whose expected claims are too high for the list price to cover.
- Information value: how well one attribute separates buyers from non-buyers. Above 0.3 counts as strong.
- LP (linear programming): picks the best choice under constraints. Here, one package per segment with the most expected margin, within an affordability cap and a loss ratio cap.
- Runner-up: the package the LP picks for a segment when its best package is taken away.
- Multi-armed bandit: a test that moves offers to the option that is doing better while it is still learning, so less is lost on the weaker option than in a fixed A/B split.
- Thompson sampling: a bandit rule. For each option it draws a plausible take-up from what it has seen so far and offers the one whose draw is worth more.
- Price elasticity: how much take-up falls for a 1% higher premium. At 4, take-up falls about 4%.
- Oracle: a policy that knows the true answer up front. It sets the upper bound on what testing can gain.

*All data in this post is simulated.*
