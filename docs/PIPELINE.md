# Lead journey pipeline (`ptb.pipeline`)

Connects the other components into one monthly flow: score customers, act on
triggers as they happen, choose a product and channel for each lead, track
the journey, and route engaged leads to branch staff or ad retargeting.

```bash
python -m ptb.pipeline --data data/synthetic --out data/pipeline
```

Writes `journeys.csv.gz` (one row per customer per month per strategy),
`journey_log.csv.gz` (one row per journey event) and
`rm_worklist_latest.csv` (the RM call list with suggested bundles).

## The monthly flow

| When | What happens |
|---|---|
| During month T | A trigger is detected: the hot lead is acted on now, while the effect is strongest |
| End of month T | `ptb.scoring` scores every customer for the next 3 months |
| Month T+1 | Monthly batch: ads and RM calls for scored leads. A click can upgrade a lead to an RM call |
| Month T+2 | Retargeting ads for leads who clicked but weren't called |

**Product (decision B).** A triggered lead is offered its trigger's product
(bonus or maturity: investment; salary raise: insurance), unless the score
expects at least 2x more revenue from the other product. Then both are
offered, and the RM gets the advisory engine's bundle for the insurance side.

**Channel: routing by expected value.** For each lead the pipeline estimates
the extra revenue an ad or an RM call would bring, using only what the bank
knows:

- one month of the lead score (a third of its 3-month expected revenue);
- the response to a contact: an ad adds 0.1 to the log-odds of buying, an RM
  call 0.2 plus 0.8 times how in-market the lead is. In-market is estimated from
  the trigger's measured lift, for example ln 4.1 for a bonus and investment;
- a click doubles the estimate.

It picks the channel whose gain beats its cost (ad 5 THB, RM call 100 THB), or
no action. Salary-raise leads are **warm**: ads only, never an RM call. RM
time is capped at 12 calls per branch per month, by priority: hot leads,
then leads who clicked, then other high-value leads.

**Stages logged per lead:** scored, ad shown, clicked, RM call, over RM
capacity, retargeted.

## Assumptions

The synthetic bank has no ads, clicks or calls, so these are stated
assumptions (`ptb/pipeline/assumptions.py`):

- The chance of clicking an ad is 1% plus the customer's true chance of buying
  the offered product within 3 months, up to 30%.
- Response to contact matches the bandit's response model, so the two
  components agree.
- Revenue per purchase: for investment, the 2% fee on a typical purchase for
  that customer; for insurance, the average commission scaled by income.

Outcomes are exact expected values computed from the answer key, so strategy
comparisons carry no sampling noise apart from which leads click.

## Results (default run: 10 scoring months, 5,000 customers)

Strategies compared on the same customers and months. Extra revenue is against
doing nothing:

| Strategy | Leads acted on | RM calls | Cost | Extra revenue | Net gain | Return on cost |
|---|---|---|---|---|---|---|
| **Full pipeline (score + triggers)** | 7,539 | 1,030 | 137k | 176k | **+39k** | +28% |
| Score only | 7,089 | 89 | 45k | 56k | +11k | +24% |
| Ads to every digital customer | 40,640 | 0 | 209k | 130k | -79k | -38% |
| Do nothing | 0 | 0 | 0 | 0 | 0 | |

Value by route in the full pipeline:

| Route | Leads | Net gain | Per lead |
|---|---|---|---|
| RM call: hot lead | 966 | +29.1k | +30 |
| Ad, no click | 6,247 | +19.2k | +3 |
| Retargeted after a click | 262 | +4.5k | +17 |
| RM call: high value, no trigger | 50 | -8.9k | -178 |
| RM call: clicked an ad | 14 | -4.9k | -347 |

What this shows:

- **Triggers are where the money is.** Hot-lead calls produce three quarters
  of the pipeline's extra revenue. Without triggers, the score alone earns
  less than a third as much.
- **Ads to everyone lose money.** Targeting by expected value spends a sixth
  of the ad budget and earns more per ad.
- **Timing decides whether a call pays.** The first version called hot leads
  the month after the trigger, when its effect had halved, and lost 85 THB per
  call. Calling in the trigger month earns +30 per call.
- **The value estimate is optimistic for leads without a trigger.** The 64 RM
  calls on high-value or clicked leads lose money. Raising their bar, or
  letting the bandit decide those calls, would help.
- A first version also double-counted triggers (the score already includes
  trigger features) and called too many low-potential hot leads. Removing the
  double count turned the pipeline from a 32k loss into a 39k gain.
- RM capacity never binds at 12 calls per branch per month: branches average
  about 3 calls a month.

## The RM worklist

`rm_worklist(journeys, month, advisor)` lists the month's calls by branch and
priority. For insurance offers it attaches the advisory engine's Balanced
bundle and its first talking point, for example:

| Branch | Priority | Customer | Why | Offer | Suggested bundle |
|---|---|---|---|---|---|
| B000 | 1 | C0000563 | hot: bonus | both | Term life 4.34M + Endowment 170k + Health 1M |
| B001 | 1 | C0002750 | hot: policy maturity | investment | |
