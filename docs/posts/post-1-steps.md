## How each step works

Here's each step at a high level: what goes in, what comes out, and how the next step uses it. How each model is built and tested is the topic of Part 2 (draft in `post-1-framework.md`).

### 1. Score Customers

At the end of every month, a trained revenue model scores every customer: how much revenue they're expected to bring in over the next 3 months, for insurance and investment separately. Customers are then ranked and grouped into three tiers, with cut-offs set by judgement to match what RMs and campaigns can handle: high (top 10%), medium (next 20%) and low (the rest).

- Output: expected revenue per customer and product, plus a tier
- Used by: Choose Actions, to decide who gets a call, an ad or nothing, and Detect Triggers, to pick the product for a hot lead
- Result: the top 10% brought in 57% of next quarter's investment revenue and 34% of insurance revenue
- In Part 2: how the revenue model is built, which features matter, and why it beat gradient boosting and a buy/no-buy model

[Image: fig-2a-scoring-ranking.png]

### 2. Detect Triggers

Simple rules watch each customer's transactions for three life events: a bonus, a salary raise and a maturing savings policy. A bonus or a policy payout makes the customer a hot lead, who goes to Choose Actions that same month, first in line for RM time, with their latest score deciding the product. A salary raise makes a warm lead, who gets ads only.

- Output: hot and warm leads, each with the event behind it and a product to offer
- Why a separate lane: the effect fades within a month or two. A bonus made a customer 4 times more likely to buy an investment product that same month, too short a window for a monthly score
- In Part 2: the rules, how well they match the true life events, and how fast each effect fades

[Image: fig-1-triggers.png]

### 3. Choose Actions

For each customer, the pipeline weighs three options: an RM call (about 100 THB), an ad (about 5 THB) or nothing, and picks whichever is expected to earn the most after its cost. Hot leads are handled first. A click on an ad raises the estimate and can move the lead to an RM. For investment leads, a bandit learns over time whether to follow up now, wait for a trigger, or leave them alone.

- Output: one action per customer each month, and an RM call list for each branch
- Result: over ten months, the pipeline earned 39,000 THB more than doing nothing, while sending an ad to every digital customer lost 79,000
- In Part 2: the cost-and-value rules, the response assumptions, and how the bandit learns

[Image: fig-3c-journey-flow.png]

### 4. Build Advice

For every insurance call, the RM gets a one-screen brief: how the customer's life cover compares with similar customers, how big their gap is, and three ready-made bundles (Essential, Balanced and Comprehensive) at 5%, 10% and 15% of income. It answers in tens of milliseconds, so it can run live during the call.

- Output: talking points and three bundles per customer
- In Part 2: how the peer groups are formed, and the linear program that builds the bundles

[Image: fig-4-advice.png]

### 5. Track the Journey

Every customer, every month, ends in exactly one journey (called, shown an ad, clicked, retargeted, or no action), with its cost and the revenue that followed. The dashboard is built on these records, and they're where the lessons show up: hot-lead calls brought in about 70% of the extra revenue.

- Output: one journey record per customer per month
- In Part 2: how journeys are counted so the totals add up, and what they revealed

[Image: fig-5-journey-money.png]
