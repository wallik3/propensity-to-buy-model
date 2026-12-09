# Channel bandit

Code: `src/ptb/bandit/channel.py`. Notebook: `06_pricing_and_value`.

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

p3 is the customer's true chance of buying in the next 3 months without an offer, appeal
how much they want the offered package compared with their favourite, and the price
term the customer's own price sensitivity in the simulator times log(price multiple).
The bank never sees any of these. Policies see only the cell and, later, bought or not.

## Policies

| Policy | How it chooses |
|---|---|
| Thompson sampling | Beta posterior on the bought rate per cell and channel (prior 2%); draws one for each channel and sends the offer through the highest |
| A/B test | Equal random split between the three channels, never adapts |
| Always agent call | The status quo |
| Always SMS, always app push | For comparison |
| Oracle | The true best channel per cell; an upper bound |

36 months of 1,500 offers a month (the contact lists of the ML grid, cycled), results
known 3 months after each offer, averaged over 20 runs. All policies face the same
customers. Thompson sampling optimises the bought rate; the margin per offer is the true
margin over 3 policy years (premium after 25% expenses minus true expected claims) minus
the contact cost.

## Results (ML grid leads, standard plan at list)

Bought rate by cell and channel, %:

| Cell | Leads | Agent call | SMS | App push |
|---|---|---|---|---|
| high-hot | 852 | 9.73 | 6.69 | 7.23 |
| high-warm | 1,384 | 4.49 | 4.90 | 5.34 |
| high-cold | 11,790 | 2.82 | 3.38 | 4.82 |
| medium-hot | 452 | 2.42 | 1.54 | 1.28 |
| medium-warm | 522 | 2.53 | 2.77 | 2.31 |

| Policy | Bought rate | Margin per offer (THB) | Offers on the best channel |
|---|---|---|---|
| Oracle | 4.95% | 429 | 100% |
| Always app push | 4.75% | 425 | 88% |
| Thompson sampling | 4.73% | 407 | 83% |
| A/B test | 3.88% | 305 | 33% |
| Always SMS | 3.59% | 310 | 3% |
| Always agent call | 3.31% | 182 | 9% |

Thompson sampling puts 33% of offers on the best channel in the first month, 59% by
month 4 and about 91% from month 14. In the last 6 months it calls 89% of high-hot leads
and sends all high-cold leads an app push.

Most leads on the list are high-tier and cold, and in this mock-up app push suits them,
so always using app push does as well as the bandit. The bandit found that by itself, and
it still calls hot leads in the high tier, where a call sells best. With real channel
effects, which nobody knows up front, the bandit is the safe choice: it learns whichever
channel wins in each cell, at the cost of the early months.

# Extra: the LP's package against its runner-up

Code: `src/ptb/bandit/env.py`, `simulate.py`.

The LP gives each segment its best offer and a runner-up (the same program solved with
the chosen offer taken out). A second bandit can test the two per segment, on expected
margin: Thompson sampling learns each package's take-up per segment and multiplies it by
the margin the bank books per sale.

PACKAGE_BANDIT_RESULTS
