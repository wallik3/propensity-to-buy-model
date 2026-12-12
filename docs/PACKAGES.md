# Packages and prices

Code: `src/ptb/packages/`, `src/ptb/pipeline/pricing.py`. Notebook: `05_pricing_lp`.

Risk-based pricing per segment: each month a linear program picks one package and one
price for each of the 18 segments (behaviour bin x risk level), or no offer. The price is
a multiple of the list tariff, which depends on age and package only.

## The price test (simulated)

To set a price, the LP needs to know how take-up responds to it, and the bank's history
has no price changes. So before pricing, the bank runs a test: from September to
November 2024, the top 5,000 leads of the ML grid each month get an SMS offer of the
standard plan (1M, no copay) at a random price, one of 0.5, 0.6, ..., 1.3 or 1.5 times
list. The answer key decides who buys.

15,000 offers, 593 sales, 75,000 THB of SMS. Bought or not is fitted with a logistic
regression on log(price), with the lead's own buy chance as an offset:

| Price x list | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 | 1.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bought % | 7.9 | 6.3 | 4.7 | 3.3 | 4.4 | 2.9 | 3.4 | 2.4 | 2.0 | 2.2 |
| Fitted % | 7.7 | 6.1 | 4.9 | 4.2 | 3.7 | 3.3 | 2.9 | 2.6 | 2.3 | 1.8 |

Price response 1.36 (standard error 0.13) on the log-odds per log of price: a 10% higher
price loses about 12% of buyers. The simulator's own value over these leads is 1.60, so
the test comes in about two standard errors low. The LP runs on what the test measured,
as it would for real. A first, smaller test was too noisy: the LP then put most
segments at the top of the price grid. SMS at 5,000 leads a month is cheap enough to
measure the response to about a tenth.

## Inputs per segment, package and price

For each of the 18 segments, 16 packages and 10 prices the bank estimates, from its own
models, what offering that package at that price to every prospect in the segment would
bring:

- cost: expected claims a year on that package, from the Tweedie pure premium model.
- premium: list price at the prospect's age, times the price multiple.
- take-up: `appeal x sigmoid(logit(p_buy) + 0.4 - 1.36 x log(price multiple))`. The
  offer raises the odds of buying by about 1.5 (an assumption, see below), the price
  term comes from the test, and appeal says how much the bin wants this package compared
  with its favourite.
- margin: take-up x (premium x 0.75 - cost) x 3 years, minus 100 THB per offer.

Appeal comes from what similar customers bought: in each behaviour bin, the share of
past buyers choosing each limit, copay and OPD option (smoothed toward the overall shares
with 20 pseudo-buyers), multiplied and scaled so the favourite package scores 1.

| Assumption | Value |
|---|---|
| expense ratio | 25% of premium |
| policy years | 3 |
| cost of an offer | 100 THB |
| offer lift | 0.4 on the log-odds (odds x1.5) |
| prices | 0.5 to 1.5 times list, 10 steps |
| price response | 1.36 on the log-odds per log of price, from the test |
| loss ratio band per segment | 45% to 65% |
| portfolio loss ratio | 60% |
| max premium | 5% of the segment's median annual income |

## The program

    maximise    sum over s, j, l of margin[s, j, l] * x[s, j, l]
    subject to  sum over j, l of x[s, j, l] <= 1           one package and price per segment, or none
                x[s, j, l] = 0 unless 0.45 <= cost / premium <= 0.65    the price follows the risk
                x[s, j, l] = 0 if premium > 5% of 12 x median monthly income
                sum (expected claims - 0.60 x expected premium) x[s, j, l] <= 0
                x binary

Solved with HiGHS through `scipy.optimize.milp`, in well under a second. With no band,
the best price would be about e / (e - 1) x cost / 0.75 for a response e; the band sets
the range each segment's price may fall in, chosen before the test, 25% either side of
the target loss ratio and capped at 65%.

The runner-up is the same program solved again with each segment's chosen offer taken
out (`docs/BANDIT.md`, extra).

## The list tariff does not follow risk

At list price, the 1M plan's expected loss ratio in September 2025 runs from 27% in
B6-preferred to 110% in B3-substandard: healthy segments pay too much for their risk and
risky ones too little. The band corrects both.

## The answer (Sep 2025)

| Segment | Package | Price x list | Premium (THB a year) | Loss ratio | Expected sales |
|---|---|---|---|---|---|
| B1-preferred | 3M, no copay | 0.8 | 9,241 | 0.47 | 76 |
| B1-standard | 3M, no copay | 1.1 | 15,394 | 0.49 | 29 |
| B1-substandard | 3M, no copay | 1.5 | 21,088 | 0.62 | 1 |
| B2-preferred | 1M, no copay | 0.7 | 11,331 | 0.48 | 5 |
| B2-standard | 3M, no copay | 0.9 | 18,703 | 0.46 | 36 |
| B2-substandard | 3M, no copay | 1.0 | 25,563 | 0.61 | 16 |
| B3-preferred | 1M, no copay | 0.9 | 8,557 | 0.49 | 69 |
| B3-standard | 1M, no copay | 1.1 | 13,297 | 0.58 | 26 |
| B4-preferred | 1M, no copay | 0.7 | 11,412 | 0.47 | 3 |
| B4-standard | 1M, no copay | 0.8 | 13,853 | 0.61 | 21 |
| B6-preferred | 1M, no copay | 0.6 | 12,875 | 0.46 | 0 |
| other 7 | none | | | | |

Of the 7 segments with no offer, five (B5 at every risk level, B3-substandard and
B6-substandard) lose money on every package and price. B4-substandard and B6-standard
would make money at a price inside the band, but that premium is above 5% of their
income.

Across the 10 months:

- The price rose with risk in 22 of the 23 bin-months with more than one risk level on
  offer, and stayed level in the other (B4, August 2025: preferred and standard both at
  0.8).
- Over the offers made, preferred paid 1.12 times list on average, standard 1.19 and
  substandard 1.21. The test found buyers not very price sensitive, so where the band
  allows, the LP prices above list.
- Segment-months by package: 1M no copay 39, 3M no copay 34, 3M with the OPD rider 2,
  none 105. The copay plans are never chosen.
- The number of segments with an offer grows from 6 in December 2024 to 11 in September
  2025.

## The contact list

Each month: prospects in segments with an offer, sorted by grid order (tier, then
temperature), keeping only those with positive expected margin, up to 1,500 offers. Over
the 10 scoring months that is 15,000 offers, all high and medium tier (70% high), and
mostly B1 (56%) and B2 (29%). 26% of offers go to medium-tier cold leads.
