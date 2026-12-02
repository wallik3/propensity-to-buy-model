# Follow-up strategy bandit (`ptb.bandit`)

Which follow-up should an investment lead get: contact now, wait for a
trigger, or nothing? This module simulates those choices and runs bandit
policies that learn the answer from outcomes alone.

```bash
python -m ptb.bandit --data data/synthetic --out data/bandit [--months 36 --leads 2000]
```

## Setup

**Leads.** Each month from Dec 2024 to Sep 2025, every customer gets an
investment-potential tier from the backtest scores (`ptb.scoring`): high (top
10%), medium (next 20%) and low (the rest). Customers who are already hot
investment leads are left out, because the hot-lead flow contacts them anyway.
That leaves 47,266 lead-months in the default run.

**Arms**, each followed for 3 months:

| Arm | What happens |
|---|---|
| Immediate | Contact in the first month |
| Wait for trigger | Contact in the month a bonus or maturity payout is detected (`ptb.features`); no contact if none comes. About 6% of leads get a trigger within 3 months, 9% in the high tier |
| None | No contact |

**Response model.** The synthetic bank has no marketing actions, so this is an
added assumption:

- A contact raises the log-odds of buying that month by `lift` (0.2), plus
  `timing` (0.8) times how in-market the customer is. In-market is the true
  trigger boost from the answer key: 0 normally, about 1-1.6 right after a
  bonus or maturity.
- A contact while not in market (boost below 0.3) lowers the log-odds by
  `fatigue` (0.5) for the next 2 months.
- Each contact costs 100 THB.
- Revenue is the 2% fee on a typical purchase for that customer.

The bandit sees only the lead's tier and, 3 months later, the revenue that
came in.

## Results (default run)

**Expected result per lead** (exact, not sampled):

| Tier | Immediate | Wait for trigger | None | Best |
|---|---|---|---|---|
| High | -23 THB (1.9% buy) | **95 THB** (2.5% buy) | 81 THB (2.0% buy) | wait for trigger |
| Medium | -78 | 21 | **23** | none (trigger close) |
| Low | -94 | 2 | **6** | none |

This matches the original finding: waiting for a trigger is best for
high-potential leads. Contacting everyone immediately loses money, because
the small lift does not cover the contact cost. Waiting spends the contact
only when it is likely to land.

**Policies over 36 months, 2,000 leads a month** (shortfall = expected net
revenue lost against an oracle that knows the best arm per tier):

| Policy | Net per lead | Shortfall |
|---|---|---|
| Oracle | 17.2 THB | 0% |
| **Thompson, safe start** | 15.9 | 7.5% |
| Always none | 16.1 | 6.8% |
| Always wait for trigger | 14.2 | 18% |
| Thompson sampling | 13.4 | 22% |
| UCB | 7.8 | 55% |
| Epsilon-greedy (0.1) | 5.6 | 68% |
| A/B test (equal split) | -17.9 | 204% |
| Always immediate | -84.5 | 590% |

- **The bandits find the right answer.** In the last 6 months, the safe-start
  Thompson policy sends 97% of high-tier leads to "wait for trigger" and over
  99% of the rest to "none". UCB gets there too.
- **Learning is slow, and most of the cost is the cold start.** Rewards arrive
  3 months late, so early leads are assigned blind. In the high tier the gap
  between the two good arms is 14 THB per lead, against outcomes that are
  mostly 0 and occasionally thousands. Plain Thompson sampling's shortfall
  falls from 19 THB per lead in the first 6 months to 3 THB by month 12 and
  under 0.4 THB from year two. Over 10 years its total shortfall is 8%.
- **The safe start fixes most of that.** Until every arm in a tier has 30
  results, it sends leads to "none" and explores with only 20% of them. It
  matches "always none" over 3 years and reaches a 2.3% shortfall over 10
  years, the best real policy. It is the recommended policy.
- More leads per month did not speed things up, because the cold-start cost
  grows with volume too.

## How much the finding depends on the assumptions

Best arm per tier across 72 settings: contact lift 0.2 / 0.8 / 1.5, timing
effect 0 / 0.4 / 0.8 / 1.2, fatigue 0 / 0.5, cost 20 / 100 / 200 THB.

| High | Medium | Low | Settings |
|---|---|---|---|
| trigger | none | none | 23 |
| trigger | trigger | none | 20 |
| trigger | trigger | trigger | 15 |
| none | none | none | 8 |
| immediate | trigger | trigger | 4 |
| immediate | trigger | none | 1 |
| immediate | immediate | trigger | 1 |

- **Wait for trigger** wins for high-potential leads in 58 of 72 settings.
- **No action** wins everywhere when contact has no timing effect, a small
  lift and costs 100 THB or more.
- **Immediate** wins only when contact is cheap (20 THB) and strong on its own
  (lift 0.8 or more), such as low-cost ads that work regardless of timing.

So the original finding holds when contact works better while a customer is
in market, which is the usual experience in bank marketing. It is not
something the data proves by itself: in a real deployment the bandit is what
tests it, and the safe start limits what that test costs.
