# Pricing bandit

Code: `src/ptb/bandit/`. Notebook: `06_pricing_and_value`.

The LP picks each segment's package at list price. The bandit then tests four prices
per segment: 10% below list, list, 10% above and 20% above. It sets one price per
segment and learns from results; it never looks at a customer's own features.

In a real market price changes go through the insurer's filed rates. The arms stand for
whatever the bank can actually vary, such as a discount or cashback.

## The simulated response

The synthetic bank never ran price tests, so the response to an offer comes from the
simulator's own rule (the answer key):

    P(buy within 3 months) = appeal x sigmoid(logit(p3) + 0.4 - 1.5 x s x log(price multiple))

p3 is the customer's true chance of buying in the next 3 months without an offer, s
their hidden price sensitivity, appeal how much they want the offered package compared
with their favourite. The 1.5 is the same price coefficient that shapes buying in the
generated data. Price-sensitive customers are healthier on average, so a higher price
also changes who buys.

The bank sees whether each customer bought, three months later, and the margin it
books with its own cost model. Policies are graded on the true margin, with each
customer's true expected claims.

## Value per offer by segment and price (true, THB)

| Segment | -10% | list | +10% | +20% |
|---|---|---|---|---|
| B1-preferred | 620 | 635 | 644 | 650 |
| B1-standard | 487 | 536 | 576 | 607 |
| B1-substandard | -62 | 49 | 140 | 216 |
| B2-preferred | 409 | 431 | 446 | 457 |
| B2-standard | 175 | 245 | 300 | 344 |
| B3-preferred | 77 | 103 | 122 | 136 |

Customers here are not very price sensitive, so +20% is best everywhere. The gain is
small for preferred segments and large for substandard ones, where a low price sells
policies that lose money. In B1-substandard the true cost per sale rises from 13,700 to
14,100 THB as the price goes up (the healthier buyers drop out first), while the cost
model's estimate stays at 11,560: the booked margin looks better than the true one.

## Policies

| Policy | How it chooses |
|---|---|
| Thompson, shared price curve | Bayesian logistic regression with a level per segment and one price slope for all, refitted each month; draws from the posterior, multiplies take-up by the segment's booked margin at each price |
| Thompson, each price alone | Beta posterior on take-up per segment and price, times booked margin |
| A/B test | Equal random split across the four prices, never adapts |
| Always list price | The status quo |
| Oracle | The true best price per segment; an upper bound |

## Results

36 months of 1,500 offers a month (the pipeline's contact lists, cycled), results known
3 months after each offer, averaged over 20 runs. All policies face the same customers
making the same decisions.

| Policy | True value per offer | Gain over list | Offers at the best price |
|---|---|---|---|
| Oracle | 514 | 54 | 100% |
| Thompson, shared price curve | 508 | 48 | 84% |
| Thompson, each price alone | 489 | 29 | 41% |
| A/B test | 471 | 11 | 25% |
| Always list price | 460 | 0 | 0% |

Most offers do not sell and a sale is worth tens of thousands of baht, so results are
noisy against differences of a few percent. Learning each segment's four prices
separately is slow: after 36 months it still makes most offers at the wrong price. The
shared curve learns the effect of price from every offer in every segment and lets each
segment's own margins choose its price. Its prior puts the price effect at zero, so it
starts out leaning to the highest price, which happens to be right in this market.

## If customers were more price sensitive

Best price per segment by the true price coefficient (the simulator uses 1.5):

| Coefficient | B1-pref | B1-std | B1-sub | B2-pref | B2-std | B3-pref |
|---|---|---|---|---|---|---|
| 1.0 to 1.5 | +20% | +20% | +20% | +20% | +20% | +20% |
| 2.0 | -10% | +20% | +20% | -10% | +20% | +20% |
| 3.0 | -10% | -10% | +20% | -10% | +10% | -10% |

At 3.0, preferred segments want a discount and B1-substandard still wants +20%. The
bank's booked margins would point B1-standard and B2-standard to higher prices than
their true best, because the cost model misses part of the adverse selection. Run at
3.0, the shared curve gains 26 THB per offer over list (the oracle gains 61) and makes
57% of its offers at the best price; learning each price alone gains 2.
