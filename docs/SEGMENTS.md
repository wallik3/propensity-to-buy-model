# Segments

Code: `src/ptb/segment/`. Notebook: `04_segments`.

The package and the price are set per segment, so segments have to group customers
who buy differently. They come from statistics, with risk level added as the second
axis because it decides what a policy costs.

## Choosing two attributes

On buy rows known at the end of Dec 2024, optbinning's `BinningProcess` bins each of 18
candidate attributes against "bought in the next 3 months" and reports information
value (IV). A chi-square test on the same bins checks each one.

| Attribute | IV | p-value |
|---|---|---|
| premium_to_income | 0.840 | < 1e-150 |
| income_est | 0.711 | < 1e-119 |
| age | 0.366 | < 1e-46 |
| income_cv_6m | 0.222 | < 1e-43 |
| deposit_start | 0.210 | < 1e-32 |
| occupation | 0.158 | < 1e-36 |

premium_to_income ranks first but is built from age (which sets the premium) and
income, so it is listed and not chosen. The rule keeps the top two raw attributes whose
Spearman correlation stays below 0.5: income and age. With this many rows every
p-value is tiny, so IV does the ranking.

## Behaviour bins

`OptimalBinning2D` cuts the income x age plane into at most 6 rectangles with clearly
different buy rates, each holding at least 8% of rows. Bins are numbered by buy rate:

| Bin | Income (THB a month) | Age | Buy rate |
|---|---|---|---|
| B1 | 38,400 and up | any | 3.9% |
| B2 | 21,400 to 38,400 | under 54 | 2.1% |
| B3 | 15,200 to 21,400 | under 54 | 1.1% |
| B4 | under 15,200 | 28 to 54 | 0.5% |
| B5 | under 15,200 | under 28 | 0.2% |
| B6 | under 38,400 | 54 and up | 0.1% |

Total IV of the 2D bins is 0.90. Each bin crossed with preferred, standard and
substandard gives 18 segments. The bins are fitted once, at the first scoring month,
and kept, so a segment means the same thing all year; the risk level is rescored each
month.

## Why not more attributes

Two attributes keep the segments readable and large enough to price: the smallest
offered segment still gets about 15 offers a month and the largest about 490.
Behaviour inside a segment still varies (trigger, tier), and the contact order uses
that; the package and price do not.
