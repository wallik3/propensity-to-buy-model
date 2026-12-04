# Lead pipeline dashboard (`ptb.dashboard`)

One Streamlit app for three audiences, reading a DuckDB file the pipeline fills.

```bash
pip install -e ".[dashboard]"
python -m ptb.dashboard --data data/synthetic --db data/dashboard.duckdb   # ~30 s: pipeline + advice
streamlit run src/ptb/dashboard/app.py
```

Settings: `PTB_DASHBOARD_DB` (default `data/dashboard.duckdb`) and `PTB_DATA`
(default `data/synthetic`, used by the RM page's live advice).

## Stack

| Layer | Here | At a bank |
|---|---|---|
| Data | DuckDB file (`ptb/dashboard/store.py`) | The warehouse: Snowflake, BigQuery or Postgres. Same tables, different connection |
| Manager and campaign views | Streamlit pages | Power BI, Tableau or Looker, with row-level security |
| RM worklist | Streamlit page with write-back to `rm_actions` | Tasks in the CRM (Salesforce or Dynamics) |
| Live advice | `ptb.advisory`, imported directly | The FastAPI service (`ptb.advisory.api`) called from the CRM |
| Schedule | Run `python -m ptb.dashboard` | Airflow or Dagster, monthly; triggers event-driven |

## Tables in the store

`meta`, `strategy_summary`, `route_value`, `monthly`, `branch_month`,
`journeys` (the full pipeline, with extra revenue against doing nothing),
`journey_log`, `worklist` (RM calls with suggested bundle and talking point),
`customers`, and `rm_actions`. Rebuilding replaces everything except
`rm_actions`, which keeps what RMs recorded.

## Pages

**Overview (managers).** Month-range filter. Headline numbers: net gain, extra
revenue, contact cost, return on cost, hot leads. Funnel, net gain by route,
net gain month by month, strategies compared, and RM calls per branch against
capacity. The assumptions behind the numbers are one click away.

![Overview](img/dashboard-overview.png)

**Customer journey (managers).** A journey-first version of the Overview, in
five steps, so readers see who is targeted and what happens before the money:

1. *Customer base:* 5,000 customers, reconsidered every month, so 50,000
   customer-months.
2. *Targeting and segmentation:* hot leads (bonus or maturity), warm leads
   (salary raise), and scored leads in three bands (top 10%, 10-30%, rest), with
   how many in each were acted on.
3. *Action strategy:* the decision rules, the first action per segment, and a
   flow diagram from segment to first action (RM call or ad) to response
   (clicked or not) to follow-up (RM call after a click, or retargeting).
4. *Retargeting:* what happens after a click, and to leads that missed an RM
   slot.
5. *Cost and outcomes:* cost by action type, revenue, cost and net for each
   journey (per customer-month or total), a waterfall from revenue to net gain,
   and a table of every journey.

Every customer-month ends in exactly one journey (`ptb/dashboard/journey_view.py`),
so journeys add up to the whole customer base and to the pipeline's net gain.
The page makes two things visible that the Overview hid: 65% of hot-lead
months get no action, because the offered product scores too low for a call
or an ad to pay; and the funnel's RM calls are mostly direct calls to hot
leads, not calls after a click (14 of 1,030).

![Customer journey](img/dashboard-journey.png)

**Campaigns (campaign staff).** Month and product filters. Ad audience,
clicks, click rate, retargeting and net gain; a breakdown by lead type and
product; click rate by score decile; the audience trend; and a CSV export of
the month's ad audience for upload to the ad platforms.

![Campaigns](img/dashboard-campaigns.png)

**RM worklist (branch RMs).** Pick the month and branch (busiest first). The
call list shows priority, reason, offer, expected revenue, suggested bundle
and status. Opening a customer shows their profile and talking point, a form
to record the call outcome, and live advice: bundles for any budget the RM
sets, computed on the spot by the advisory engine.

![RM worklist](img/dashboard-rm.png)

## What the dashboard shows that the reports didn't

The month-by-month view splits the 39k THB gain. The pipeline earns about
15k a month during the bonus season (Dec to Feb), when hot leads are
plentiful. From May 2025, with a third as many hot leads, ads and calls break
even or lose a little. In a real deployment that would be the cue to cut ad
spend outside trigger season, or to raise the bar for calls on leads without
a trigger.

## Tests

`tests/test_dashboard.py` builds a store from a small synthetic bank and
checks that every table exists, that monthly totals match the journeys and
the strategy summary, that RM outcomes survive a rebuild, and that each page
renders without errors (Streamlit's `AppTest`).
