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
| premium_to_income | 0.920 | < 1e-180 |
| income_est | 0.714 | < 1e-150 |
| age | 0.594 | < 1e-55 |
| deposit_start | 0.183 | < 1e-38 |
| income_cv_6m | 0.177 | < 1e-35 |
| occupation | 0.150 | < 1e-38 |

premium_to_income ranks first but is built from age (which sets the premium) and
income, so it is listed and not chosen. The rule keeps the top two raw attributes whose
Spearman correlation stays below 0.5: income and age. With this many rows every
p-value is tiny, so IV does the ranking.

## Behaviour bins

`OptimalBinning2D` cuts the income x age plane into at most 6 rectangles with clearly
different buy rates, each holding at least 8% of rows. Bins are numbered by buy rate:

| Bin | Income (THB a month) | Age | Buy rate |
|---|---|---|---|
| B1 | 33,100 and up | under 46 | 6.0% |
| B2 | 33,100 and up | 46 and up | 2.0% |
| B3 | 17,900 to 33,100 | under 46 | 1.9% |
| B4 | 17,900 to 33,100 | 46 to 55 | 0.8% |
| B5 | under 17,900 | under 55 | 0.6% |
| B6 | under 33,100 | 55 and up | 0.06% |

Total IV of the 2D bins is 1.06. Each bin crossed with preferred, standard and
substandard gives 18 segments. The bins are fitted once, at the first scoring month,
and kept, so a segment means the same thing all year; the risk level is rescored each
month.

## Why not more attributes

Two attributes keep the segments readable and large enough to price: the smallest
offered segments get from about 7 offers a month (B4-preferred) to about 475
(B1-preferred).
Behaviour inside a segment still varies (trigger, tier), and the contact order uses
that; the package and price do not.
