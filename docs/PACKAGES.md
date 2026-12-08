# Packages

Code: `src/ptb/packages/`. Notebook: `05_packages`.

## Inputs per segment and package

For each of the 18 segments and 16 packages the bank estimates, from its own models,
what offering that package to every prospect in the segment would bring:

- take-up: `sigmoid(logit(p_buy) + 0.4) x appeal`. The offer raises the odds of buying
  by about 1.5 (an assumption, see below); appeal says how much the bin wants this
  package compared with its favourite.
- premium: list price at the prospect's age.
- cost: expected claims a year on that package, from the pure premium model.
- value: take-up x (premium x 0.75 - cost) x 3 years, minus 100 THB per offer.

Appeal comes from what similar customers bought: in each behaviour bin, the share of
past buyers choosing each limit, deductible and OPD option (smoothed toward the overall
shares with 20 pseudo-buyers), multiplied and scaled so the favourite package scores 1.
B1 favours 3M and 1M, B2 1M, B3 to B6 500k.

| Assumption | Value |
|---|---|
| expense ratio | 25% of premium |
| policy years | 3 |
| cost of an offer | 100 THB |
| offer lift | 0.4 on the log-odds (odds x1.5) |
| max loss ratio per segment | 65% |
| portfolio loss ratio | 60% |
| max premium | 5% of the segment's median income |

## The program

    maximise    sum over s, j of value[s, j] * x[s, j]
    subject to  sum over j of x[s, j] <= 1                      one package per segment, or none
                x[s, j] = 0 if cost / premium > 0.65
                x[s, j] = 0 if premium > 0.05 x 12 x median monthly income
                sum (expected claims - 0.60 x expected premium) x[s, j] <= 0
                x binary

Solved with HiGHS through `scipy.optimize.milp`, in well under a second.

## The answer (Sep 2025)

| Segment | Package | Loss ratio | Expected sales |
|---|---|---|---|
| B1-preferred | 3M, no deductible | 0.29 | 42 |
| B1-standard | 3M, no deductible | 0.40 | 51 |
| B1-substandard | 3M, no deductible | 0.53 | 19 |
| B2-preferred | 1M, no deductible | 0.36 | 55 |
| B2-standard | 1M, no deductible | 0.51 | 50 |
| B3-preferred | 500k, no deductible | 0.44 | 24 |
| other 12 | none | | |

Ten of the 12 segments left out lose money on every package. B6-preferred and
B6-standard (older, lower income) would make money on the 500k plan, but its premium is
8.6% and 9.7% of their income, above the 5% cap. The portfolio constraint is slack:
the chosen packages already run well below 60%. The OPD rider is never chosen: in
every segment and month, adding it lowers a package's value, because it adds nearly as
much in expected claims as in premium and fewer customers want it.

The plan is stable from month to month. B2-standard joins in January 2025 and
B1-substandard in March. B3-preferred is marginal and comes and goes (February, then
July onward).

## The contact list

Each month: prospects in segments with a package, sorted by grid order (tier, then
temperature), keeping only those with positive expected value, up to 1,500 offers.
Over the 10 scoring months that is 15,000 offers, all high and medium tier, mostly to
B1 and B2.
