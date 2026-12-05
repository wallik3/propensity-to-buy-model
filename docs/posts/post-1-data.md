## The data

There's no real bank behind this. I wrote a simulator: 5,000 customers over two years, with salaries, savings, mortgages, insurance policies and about 1.9 million transactions. Things happen in their lives (bonuses, raises, weddings, babies, savings policies that mature), and those events change what they're likely to buy, and when.

The simulator writes two kinds of tables:

- What the bank can see: a customer table, a policy and fund table, the transaction stream and past purchases
- The answer key: the true life events, each customer's hidden traits, and their true chance of buying every month

The models only ever see the first kind. The answer key is used afterwards, to grade them.

[Image: fig-0-tables — the simulated bank's tables, split into "what the bank can see" and "the answer key"]

### One row per customer per month

The four sources are combined into one row per customer per month, 52 features in all, built only from what the bank knew at the time. Next to it sits the target: the revenue that customer brought in over the following three months.

[Image: fig-0a-feature-example.png — three customers as of June 2025, feature by feature, with their source and target]

A few of these come straight from a table, like age or the life cover held with the bank. Most are read from transactions: income is the median payroll credit over six months, and premiums paid to other insurers are a hint of cover the bank doesn't hold. The derived ones combine sources. Coverage need is five years of income, plus two more for each dependent, plus the mortgage. It's my estimate, not the simulator's: the answer key uses a different formula, so the model has to get close to the truth rather than copy it. The coverage gap is the share of that need nobody covers yet, counting the estimate of cover held elsewhere.

The first customer has a 100% gap: 9.4 million THB of need, a mortgage, two dependents and no life cover anywhere. They bought insurance worth 8,970 THB in commission over the next three months.

### Which features carry the signal

The coverage gap was the feature I expected to lead insurance. It does carry signal: ranking customers by the gap alone gets 54% of the full model's Gini. But coverage need alone gets 94%, and when I dropped the gap and refitted, the model lost nothing, because the gap is built from income, family and current cover, which the model already has. It's still the most useful number for the RM to say out loud, which is why the advisor is built around it.

For investment, deposits alone get 97% of the full model's ranking power, and money sent to brokers 80%. The "investing elsewhere" signal is real; it just overlaps with being wealthy.

[Image: fig-0b-feature-power.png — ranking power of each feature alone, as a share of the full model's Gini]

I used single-feature power rather than the usual permutation importance because the features overlap heavily. Shuffle income and the model leans on deposits instead, so a strong feature can look useless.

Triggers don't show up in this chart at all: shuffling every trigger feature together moved the insurance Gini from 0.47 to 0.45. As I said above, their value isn't in the monthly score. It's in acting the same month.
