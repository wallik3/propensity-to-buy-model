# Packages

Code: `src/ptb/packages/`. Notebook: `05_packages`.

## Inputs per segment and package

For each of the 18 segments and 16 packages the bank estimates, from its own models,
what offering that package to every prospect in the segment would bring:

- cost: expected claims a year on that package, from the pure premium model.
- loading: the lowest of list, +10% or +20% that brings the segment's expected loss
  ratio on the package within 65%. If even +20% does not, the package is out for that
  segment. This is how a risky segment is charged more instead of being dropped.
- premium: list price at the prospect's age, times the loading.
- take-up: `sigmoid(logit(p_buy) + 0.4 - 1.0 x log(loading)) x appeal`. The offer
  raises the odds of buying by about 1.5 (an assumption, see below), a loading lowers
  them (another assumption: the bank has never tested its prices), and appeal says how
  much the bin wants this package compared with its favourite.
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
| risk loadings | list, +10%, +20% |
| price response to a loading | 1.0 on the log-odds per log of price |
| max loss ratio per segment | 65% |
| portfolio loss ratio | 60% |
| max premium | 5% of the segment's median income |

## The program

    maximise    sum over s, j of value[s, j] * x[s, j]
    subject to  sum over j of x[s, j] <= 1                      one package per segment, or none
                x[s, j] = 0 if cost / (list premium x 1.2) > 0.65     no loading covers the risk
                x[s, j] = 0 if premium > 0.05 x 12 x median monthly income   loading included
                sum (expected claims - 0.60 x expected premium) x[s, j] <= 0
                x binary

Solved with HiGHS through `scipy.optimize.milp`, in well under a second.

The runner-up is the same program solved again with each segment's chosen package
taken out. It is what the bandit tests against the LP's choice (`docs/BANDIT.md`).

## The answer (Sep 2025)

| Segment | Package | Loading | Loss ratio | Expected sales | Runner-up |
|---|---|---|---|---|---|
| B1-preferred | 3M, no deductible | list | 0.29 | 42 | 1M |
| B1-standard | 3M, no deductible | list | 0.40 | 51 | 1M |
| B1-substandard | 3M, no deductible | list | 0.53 | 19 | 5M |
| B2-preferred | 1M, no deductible | list | 0.36 | 55 | 500k |
| B2-standard | 1M, no deductible | list | 0.51 | 50 | none |
| B3-preferred | 500k, no deductible | list | 0.44 | 24 | none |
| other 12 | none | | | | |

All runner-ups have no deductible and no OPD. B2-standard and B3-preferred have no
runner-up because every other package loses money there.

Ten of the 12 segments left out lose money on every package, even with a loading.
B6-preferred and B6-standard (older, lower income) would make money on the 500k plan,
but its premium is 8.6% and 9.7% of their income, above the 5% cap. A loading can also
push a package past that cap: B2-substandard would make money on 1M at +20%, but that
premium is 5.6% of its income. The portfolio constraint is slack:
the chosen packages already run well below 60%. The OPD rider is never chosen: in
every segment and month, adding it lowers a package's value, because it adds nearly as
much in expected claims as in premium and fewer customers want it.

The plan is stable from month to month, and loadings are rare: of the segment-package
pairs that make money, 94% need none. The loadings come in early in the backtest, when
the cost model sees these segments as riskier: B1-substandard's expected loss ratio on
3M at list falls from 0.89 in December 2024 to 0.53 in September 2025. B2-standard gets 1M at +10% in December
2024 and B1-substandard 5M at +20% in January 2025 and 3M at +10% in February; from
March every chosen package is at list. Without loadings B2-standard would only join in
January and B1-substandard in March. B3-preferred is marginal and comes and goes
(February, then July onward).

## The contact list

Each month: prospects in segments with a package, sorted by grid order (tier, then
temperature), keeping only those with positive expected value, up to 1,500 offers.
Over the 10 scoring months that is 15,000 offers, all high and medium tier, mostly to
B1 and B2.
