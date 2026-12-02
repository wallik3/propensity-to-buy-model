# RM advisory engine (`ptb.advisory`)

Gives a relationship manager, in one call, everything needed for a
conversation about life insurance: how the customer's cover compares with
similar customers, how much cover they need, and three bundles that fit their
budget.

```bash
python -m ptb.advisory --data data/synthetic --month 2025-06 --customer C0004880 [--budget 20000]
uvicorn ptb.advisory.api:app      # GET /advice/{customer_id}?budget=..., /peer-groups, /health
```

## How it works

**Peer groups.** K-means on life stage and finances: age, income,
dependents, marital status, mortgage, deposits and occupation. Each group gets
a readable name from its centre, such as "Mid-career family, middle income,
mortgage". A customer's life cover (in-house plus cover detected at other
insurers) is compared with the group as a multiple of annual income. The
silhouette score is flat from 6 to 12 groups (about 0.25); 8 scores best.

**Coverage need.** Income replacement: annual income x (5 + 2 per dependent),
plus the mortgage. The gap is the need minus current cover.

**Bundles.** A small mixed-integer linear program per bundle (HiGHS via
`scipy.optimize.milp`):

- **Variables:** sum assured for term life, whole life and endowment; an on/off
  switch per product so a policy is either zero or at least 100,000 THB; one
  health tier; and the part of the gap closed.
- **Objective:** close the coverage gap first, then add a health plan if
  none is held (the tier that suits the income), savings for customers who
  save, and legacy cover from age 45. Cheaper wins a tie.
- **Constraints:** premium within budget, underwriting limits (term and
  endowment to age 60, whole life to 70, term up to 20x income, whole life up
  to 2x), at most one health plan.

| Bundle | Budget | Adds |
|---|---|---|
| Essential | 5% of annual income | Life cover for the gap, and health if affordable |
| Balanced | 10% | Health, and savings weighted by how much the customer saves |
| Comprehensive | 15% | More savings, and whole-life legacy cover from age 45 |
| Custom | any | Balanced priorities at a budget the RM enters |

Bundles are nested: each keeps at least the life cover of the one before it,
so a bigger budget never buys less protection. Policies are rounded to
10,000 THB without breaking the budget or a product limit.

The response also has plain-language talking points for the RM, for example:
"Holds 2.5x annual income in life cover. People in the group 'Mid-career
couple, modest income' hold a median 0.8x; this customer is at the 66th
percentile."

## Results (default run, advice as of Jun 2025)

| Check | Result |
|---|---|
| Response time for full advice (peer group, gap, 3 bundles) | 21 ms typical, 32 ms at the 95th percentile |
| Setup at month-end (clustering 5,000 customers) | 0.24 s |
| Bundles over budget | 0 of 3,000 |
| Median share of the gap closed | 100% in all three bundles |
| Peer percentile vs true coverage gap (answer key) | Spearman -0.85 |
| Recommended vs actual term cover, for the 107 customers who bought term in the next 6 months | Spearman 0.90 |
| Balanced bundle includes the product the customer later bought | 73%, vs 73% for a fixed term + endowment bundle |

- **Peer benchmarking works:** customers who look under-covered against their
  peers really are under-insured. Part of this is by construction, since both
  measures compare cover with income.
- **The coverage amounts track real behaviour:** customers who bought term
  chose amounts close to what the engine would have recommended. This is also
  partly by construction: the simulator sizes term purchases by the need gap,
  using a similar rule.
- **Product choice is no better than popularity.** The Balanced bundle
  contains the product a buyer later picks 73% of the time, the same as
  always offering term and endowment. The simulator's product choice is mostly
  random beyond a few traits, so there is little for the engine to find. With
  real data, this is the number to watch.

## Peer groups (Jun 2025)

| Group | Customers | Median cover (x income) | Top quarter holds |
|---|---|---|---|
| Young single, modest income | 819 | 0.0 | 2.5 |
| Mid-career couple, modest income | 735 | 0.9 | 3.9 |
| Mid-career family, middle income, mortgage | 765 | 2.8 | 7.6 |
| Pre-retirement couple, middle income | 665 | 1.7 | 5.7 |
| Mid-career single, middle income | 647 | 1.0 | 3.9 |
| Mid-career family, modest income | 470 | 1.8 | 6.2 |
| Mid-career single, middle income, mortgage | 457 | 1.2 | 5.3 |
| Retired couple, modest income | 442 | 0.2 | 2.9 |

At least a quarter of every group holds no life cover the bank can see.
