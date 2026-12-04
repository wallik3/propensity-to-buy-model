# I built a bank's propensity-to-buy system from scratch, then checked every lesson against the truth

There's no shortage of advice on how banks should sell insurance and investments to their customers. Score everyone. Call the hot leads first. Run ads at the rest. Use a bandit to time your follow-ups. Most of us in the field have heard it, repeated it, and probably believed it.

I've spent a good part of my career building these systems, and I've learned a lot from what others in the data community share. But there's one thing I could never do on the job: check whether the advice was actually right. So I built the whole system again, end to end, on a bank where I know the answers.

Everything below runs on simulated data. No real customers, no real bank, no employer data.

## Why you can't grade marketing models on real data

When a customer buys a policy after an RM calls them, you never find out whether they'd have bought anyway. When a model says a customer is "hot", you never learn what was really going on in their life. Real data shows you what happened, never what would have happened.

That makes it very hard to tell a good strategy from a lucky one.

So I started by building a simulated bank. It has 5,000 customers over two years, with salaries, savings, mortgages, insurance policies and about 1.9 million transactions. Things happen in their lives: bonuses, raises, weddings, babies, savings policies that mature. Those events change what they're likely to buy, and when.

The important part is that the simulator keeps an answer key. For every customer, every month, it records what really happened and their true chance of buying. The models never see it. I only use it afterwards, to grade them.

[Image: the simulated bank's tables, split into "what the bank can see" and "the answer key"]

## The system in one picture

On top of that bank, I built the pieces a real propensity-to-buy stack needs:

[Image: architecture diagram, from data to dashboard]

- **Triggers.** Spot life events in the transaction stream, like a payroll credit several times the usual salary (a bonus) or a large transfer from an insurer (a policy paying out).
- **Revenue score.** Predict how much each customer will bring in over the next three months, not just whether they'll buy.
- **Follow-up timing.** A bandit that learns whether to contact a lead now, wait for a trigger, or leave them alone.
- **RM advisor.** For any customer, compare their life cover with similar customers and build three insurance bundles that fit their budget.
- **Lead journey.** Each month, decide who gets an ad, who gets a call, and who gets nothing, and track what happens next.
- **Dashboard.** One view for managers, one for campaign staff, and a call list for RMs.

## One customer's story

Here's customer C0004880. Twenty-nine years old, married, earning 16,500 THB a month, no children, no life insurance.

In January 2024, they have a baby. The bank has no idea. Nothing in the account says "new parent".

That month, their true chance of buying insurance jumps to 6.9%, about ten times the average customer's. Nine days after the birth, they buy a 500,000 THB whole-life policy. The bank earns about 2,600 THB in commission.

Then their chance of buying drops back down, because people who just bought rarely buy again for a while.

[Image: C0004880's monthly chance of buying insurance, with the spike in January]

Two things stuck with me. First, the window was a few weeks, not a quarter. Second, a monthly model scored at the end of January would have been too late. That one customer turned out to be the whole project in miniature.

## What held up, and what didn't

I took the lessons I'd learned and the ones the community shares, and tested each against the answer key.

- **Score customers by expected revenue. It holds.** The top 10% of leads brought in 57% of next quarter's investment revenue, and 34% of insurance revenue.
- **Life events drive purchases. It holds, but briefly.** After a bonus, customers were 4 times more likely to buy an investment product that same month. Two months later, the effect was mostly gone.
- **Contact hot leads immediately. It depends.** My first version called hot leads the month after their trigger and lost about 85 THB per call. Calling in the trigger month, and only calling hot leads with real potential, turned those calls into a gain of about 30 THB each.
- **Adjusting for market trends improves accuracy. Only a little.** It cut the error on predicted totals from 41% to 34%. A perfect model would still miss by about 15%, because people are random. With two years of history, there's only so much a trend model can learn.
- **Waiting for a trigger beats calling now. It holds, under one condition.** For high-potential leads, waiting earned 95 THB per lead against 81 for doing nothing and a loss for calling straight away. That's only true if a call works better when the customer is "in market". The data can't prove that on its own; in real life, the bandit is what tests it.
- **Real-time advice for RMs. It holds easily.** Peer comparison plus three optimized bundles takes about 20 milliseconds per customer.

## The surprise

Over ten months, the full system earned 39,000 THB more than doing nothing, after paying for every ad and call. Sending an ad to every digital customer instead lost 79,000.

But when I split that by month, all of the gain came from December to February, the bonus season, when hot leads are everywhere. The rest of the year was slightly negative.

[Image: net gain by month, green in bonus season and red from May]

On a summary slide, that's a solid result. Month by month, it says the system should spend less outside the season. I'd never have seen it without breaking the number down.

## What I took away

Timing mattered more than scoring. The best model in the world doesn't help if you call a month after the moment has passed.

A simulator with an answer key is the most honest test bench I've found. It caught mistakes I'd have shipped: a value estimate that counted the trigger twice, and a salary-raise detector that raised a false alarm for every real raise.

And some popular advice holds up only partly. That's worth knowing before you promise anyone a number.

In the next post, I'll open each box: how the triggers are found, why a simple model beat gradient boosting, how the bandit learns, how a linear program builds insurance bundles, and the two mistakes that turned a loss into a profit.

*All data, customers and numbers in this post are simulated.*
