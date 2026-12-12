# Channel bandit

Code: `src/ptb/bandit/channel.py`. Notebook: `06_channel_bandit_and_value`.

The 3 x 3 grid says who to contact first. The channel bandit learns how to reach them,
to raise the bought rate. A lead on the contact list sits in one cell of the grid (buy
tier x temperature), and the bank can reach it by agent call (100 THB), SMS with a buy
link (5 THB) or an app push with a quote (1 THB). Per cell, Thompson sampling learns
which channel sells best from the sales it sees, three months after each offer, and
moves offers to it.

## The simulated response

The synthetic bank never contacted anyone by channel, so the channel effects are a
mock-up, set by hand: log-odds added to the customer's own chance of buying.

| Channel | hot | warm | cold |
|---|---|---|---|
| agent call | 1.0 | 0.5 | 0.1 |
| SMS | 0.5 | 0.6 | 0.3 |
| app push | 0.3 | 0.4 | 0.4 |

App push gets 0.3 more for high-tier leads, who can afford the plan and buy by
themselves. The answer key then decides who buys:

    P(buy within 3 months) = appeal x sigmoid(logit(p3) + channel effect - price term)

An app push only reaches customers who use the app (`digital_active`, 88% of the ML
grid's leads). To anyone else it sells nothing and still costs the push.

p3 is the customer's true chance of buying in the next 3 months without an offer, appeal
how much they want the offered package compared with their favourite, and the price
term the customer's own price sensitivity in the simulator times log(price multiple).
The bank never sees any of these. Policies see only the cell and, later, bought or not:
they are not told who uses the app.

## Policies

| Policy | How it chooses |
|---|---|
| Thompson sampling | Beta posterior on the bought rate per cell and channel (prior 2%); draws one for each channel and sends the offer through the highest |
| A/B test | Equal random split between the three channels, never adapts |
| Always agent call | The status quo |
| Always SMS, always app push | For comparison |
| Oracle | The true best channel per cell; an upper bound |

36 campaign months of 1,500 offers a month from the ML grid's monthly contact lists
(Dec 2024 to Sep 2025). The first 33 months replay the first 7 lists in a loop, so the
policies learn on them. The last 3 months use the last 3 lists (Jul to Sep 2025), which
no policy has seen, and the policies are graded there. Results arrive 3 months after
each offer, so nothing from the test months reaches a policy before the test ends.
Averaged over 20 runs. All policies face the same customers. Thompson sampling optimises the bought rate; the margin per offer is the true
margin over 3 years of quarterly renewals at the offered price (premium after 25% expenses minus true expected claims) minus
the contact cost.

## Results (ML grid leads, standard plan at list)

Bought rate by cell and channel, %:

| Cell | Leads | Agent call | SMS | App push |
|---|---|---|---|---|
| high-hot | 852 | 9.73 | 6.69 | 6.41 |
| high-warm | 1,384 | 4.49 | 4.90 | 4.74 |
| high-cold | 11,790 | 2.82 | 3.38 | 4.29 |
| medium-hot | 452 | 2.42 | 1.54 | 0.98 |
| medium-warm | 522 | 2.53 | 2.77 | 1.98 |

The last 3 months, on the held-out lists:

| Policy | Bought rate | Margin per offer (THB) | Offers on the best channel |
|---|---|---|---|
| Oracle | 5.30% | 467 | 100% |
| Thompson sampling | 5.24% | 460 | 91% |
| Always app push | 5.02% | 462 | 81% |
| A/B test | 4.36% | 361 | 33% |
| Always SMS | 4.20% | 382 | 10% |
| Always agent call | 3.84% | 238 | 9% |

Most leads on the list are high-tier and cold, where app push sells best, so always using
app push is the rule to beat. Thompson sampling is 0.22 points ahead of it (standard error
0.006), in all 20 runs. Most of that, 0.18 points, comes from calling hot high-tier
leads: in the test months it calls 97% of them and sends 98% of high-cold leads an app
push. Its margin per offer is level with app push (460 against 462 THB, ahead in 6 of
20 runs), since app push is the cheapest channel.

Learning costs the early months. Thompson sampling puts 33% of offers on the best channel
in the first month, 48% by month 4, 82% by month 12 and 91% in the test months. It trails
always app push for the first 8 months (by 0.57 points in month 1) and leads from month
9. Over all 36 months, learning included, it sells 4.13% against 4.05% for app push, at
a lower margin per offer (342 against 355 THB).

On the pipeline's own lists (LP packages and prices), the bandit sells 4.35% against
4.25% for app push in the test months, at 647 against 638 THB per offer.

With real channel effects, which nobody knows up front, always using one channel is a
guess. The bandit learns whichever channel wins in each cell, at the cost of the early
months.

# Extra: the LP's package against its runner-up

Code: `src/ptb/bandit/env.py`, `simulate.py`.

The LP gives each segment its best offer and a runner-up (the same program solved with
the chosen offer taken out). A second bandit can test the two per segment, on expected
margin: Thompson sampling learns each package's take-up per segment and multiplies it by
the margin the bank books per sale.

On the pipeline's leads (every lead called, 10 months), true margin per offer:

| Segment | LP offer | Runner-up | True margin per offer (THB) |
|---|---|---|---|
| B1-preferred | 3M | 1M | 379 vs 299 |
| B1-standard | 3M | 1M | 407 vs 379 |
| B1-substandard | 3M | 1M | 509 vs 237 |
| B2-preferred | 1M | 3M | 353 vs 394 |
| B2-standard | 3M | 1M | 222 vs 192 |
| B2-substandard | 1M | 3M | 132 vs 115 |
| B3-preferred | 1M | 500k | 332 vs 115 |
| B3-standard | 1M | 500k | 245 vs 155 |
| B4-preferred | 1M | 500k | 425 vs 105 |

B4-standard has no runner-up that makes money. 36 months, 20 runs:

| Policy | True margin per offer | vs always LP | Bought rate | Offers on the best package |
|---|---|---|---|---|
| Oracle | 329 | +1.5 | 2.4% | 100% |
| Always LP offer | 327 | 0 | 2.4% | 97% |
| Thompson sampling | 311 | -16 | 2.3% | 70% |
| A/B test | 292 | -36 | 2.2% | 51% |
| Always runner-up | 257 | -71 | 2.0% | 6% |

The LP's offer is the better one in every segment but B2-preferred, where the 3M
runner-up brings more. That segment has few leads, so always offering the LP's choice
comes within 2 THB per offer of the oracle, and Thompson sampling's testing costs 16 THB
per offer. The package bandit is kept as an extra: worth running when the bank doubts its
take-up estimates, not here.
