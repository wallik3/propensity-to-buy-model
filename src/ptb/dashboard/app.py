"""Lead pipeline dashboard: Overview and Customer journey (managers), Campaigns (campaign staff), RM worklist (branch RMs).

Build the data first:  python -m ptb.dashboard
Then run:              streamlit run src/ptb/dashboard/app.py

Environment: PTB_DASHBOARD_DB (default data/dashboard.duckdb), PTB_DATA (default data/synthetic).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

from ptb.dashboard.store import DEFAULT_DB, RM_ACTIONS_DDL, record_action

DB = Path(os.environ.get("PTB_DASHBOARD_DB", DEFAULT_DB))
DATA = Path(os.environ.get("PTB_DATA", "data/synthetic"))
GOOD, BAD, ACCENT, MUTED = "#0b7a24", "#c2410c", "#1b64be", "#9aa4b2"
OUTCOMES = ["Called: interested", "Called: not interested", "No answer", "Bought", "Do not contact"]
ROUTE_ORDER = ["RM call: hot lead", "Ad, no click", "Retargeted after a click", "Ad, clicked",
               "RM call: high value", "RM call: clicked an ad"]

st.set_page_config(page_title="Lead pipeline", page_icon=":bar_chart:", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load(table: str, _mtime: float) -> pd.DataFrame:
    with duckdb.connect(str(DB), read_only=True) as con:
        return con.execute(f"SELECT * FROM {table}").df()


def table(name: str) -> pd.DataFrame:
    return load(name, DB.stat().st_mtime)


def actions() -> pd.DataFrame:
    with duckdb.connect(str(DB)) as con:   # not cached: RMs need to see their own updates
        con.execute(RM_ACTIONS_DDL)
        return con.execute("SELECT * FROM rm_actions ORDER BY recorded_at").df()


@st.cache_resource(show_spinner="Loading the advisory engine...")
def advisor_for(month: str):
    from ptb.advisory import Advisor
    from ptb.data import SyntheticBank
    from ptb.features import build_features_from_bank

    bank = SyntheticBank.load(DATA)
    return Advisor(build_features_from_bank(bank), month=pd.Timestamp(month))


def thb(v: float) -> str:
    a = abs(v)
    return f"{v / 1e6:,.2f}M THB" if a >= 1e6 else f"{v / 1e3:,.1f}k THB" if a >= 1e4 else f"{v:,.0f} THB"


def month_label(m) -> str:
    return pd.Timestamp(m).strftime("%b %Y")


def short_month(m) -> str:
    return pd.Timestamp(m).strftime("%b %y")


def need_store() -> bool:
    if DB.exists():
        return True
    st.error(f"No dashboard data at {DB}. Build it with `python -m ptb.dashboard`, then reload this page.")
    return False


def month_filter(key: str, multi: bool = True):
    months = sorted(table("monthly").month.unique())
    labels = [month_label(m) for m in months]
    if multi:
        lo, hi = st.sidebar.select_slider("Months", options=labels, value=(labels[0], labels[-1]), key=key)
        return [m for m, l in zip(months, labels) if labels.index(lo) <= labels.index(l) <= labels.index(hi)]
    pick = st.sidebar.selectbox("Month", labels, index=len(labels) - 1, key=key)
    return months[labels.index(pick)]


# ------------------------------------------------------------------ overview (managers)
def overview():
    st.title("Lead pipeline overview")
    meta = table("meta").iloc[0]
    st.caption(f"Synthetic bank, {meta.customers:,} customers. Scoring months {month_label(meta.first_month)} to "
               f"{month_label(meta.last_month)}. All money figures are expected values against doing nothing.")
    months = month_filter("ov_months")
    j = table("journeys")
    j = j[j.month.isin(months)]
    mo = table("monthly")
    mo = mo[mo.month.isin(months)]

    c = st.columns(5)
    net, extra, cost = mo.net.sum(), mo.extra_revenue.sum(), mo.cost.sum()
    c[0].metric("Net gain", thb(net), help="Extra revenue minus contact cost, against doing nothing")
    c[1].metric("Extra revenue", thb(extra))
    c[2].metric("Contact cost", thb(cost))
    c[3].metric("Return on cost", f"{net / cost:+.0%}" if cost else "n/a")
    c[4].metric("Hot leads", f"{int(mo.hot_leads.sum()):,}", help="Customers flagged by a bonus or maturity trigger")

    left, right = st.columns(2)
    with left:
        st.subheader("Funnel")
        stages = pd.DataFrame({
            "stage": ["Targeted", "Ad shown", "Clicked", "RM call", "Retargeted"],
            "leads": [j.targeted.sum(), j.ad_shown.sum(), j.clicked.sum(), j.rm_call.sum(), j.retargeted.sum()],
        })
        stages["share"] = stages.leads / max(stages.leads.iloc[0], 1)
        ch = alt.Chart(stages).mark_bar(color=ACCENT, cornerRadiusEnd=4).encode(
            x=alt.X("leads:Q", title="Leads"), y=alt.Y("stage:N", sort=None, title=None),
            tooltip=["stage", alt.Tooltip("leads:Q", format=","), alt.Tooltip("share:Q", format=".1%", title="of targeted")])
        st.altair_chart(ch + ch.mark_text(align="left", dx=4).encode(text=alt.Text("leads:Q", format=",")), width="stretch")
        st.caption(f"Expected extra buyers: {j.extra_buyers.sum():,.1f}")
    with right:
        st.subheader("Net gain by route")
        r = j.assign(route=route_of(j)).groupby("route").agg(leads=("customer_id", "size"), net=("net", "sum")).reset_index()
        r = r[r.route != "No action"]
        r["per_lead"] = r.net / r.leads
        ch = alt.Chart(r).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("net:Q", title="Net gain, THB"), y=alt.Y("route:N", sort=ROUTE_ORDER, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.condition("datum.net >= 0", alt.value(GOOD), alt.value(BAD)),
            tooltip=["route", alt.Tooltip("leads:Q", format=","), alt.Tooltip("net:Q", format=",.0f"),
                     alt.Tooltip("per_lead:Q", format=",.0f", title="per lead")])
        st.altair_chart(ch, width="stretch")
        st.caption("RM calls on leads without a trigger lose money: the value estimate is too optimistic for them.")

    st.subheader("Month by month")
    m = mo.assign(label=mo.month.map(short_month))
    base = alt.Chart(m).encode(x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("net:Q", title="Net gain, THB"), color=alt.condition("datum.net >= 0", alt.value(GOOD), alt.value(BAD)),
        tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("net:Q", format=",.0f"),
                 alt.Tooltip("extra_revenue:Q", format=",.0f", title="extra revenue"), alt.Tooltip("cost:Q", format=",.0f"),
                 alt.Tooltip("hot_leads:Q", title="hot leads"), alt.Tooltip("rm_calls:Q", title="RM calls")])
    st.altair_chart(bars.properties(height=240), width="stretch")
    st.caption("The pipeline pays during the bonus season (Dec to Feb), when hot leads are plentiful. From May, with "
               "fewer triggers, ads and calls roughly break even.")

    left, right = st.columns(2)
    with left:
        st.subheader("Strategies compared")
        s = table("strategy_summary")
        s = s[s.strategy != "none"].replace({"strategy": {"full": "Full pipeline", "score_only": "Score only",
                                                          "mass_ads": "Ads to everyone"}})
        ch = alt.Chart(s).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("net_gain:Q", title="Net gain, THB (all months)"), y=alt.Y("strategy:N", sort="-x", title=None),
            color=alt.condition("datum.net_gain >= 0", alt.value(GOOD), alt.value(BAD)),
            tooltip=["strategy", alt.Tooltip("cost:Q", format=",.0f"), alt.Tooltip("extra_revenue:Q", format=",.0f"),
                     alt.Tooltip("net_gain:Q", format=",.0f"), alt.Tooltip("roi:Q", format="+.0%", title="return")])
        st.altair_chart(ch, width="stretch")
    with right:
        st.subheader("RM calls by branch")
        last = max(months)
        b = table("branch_month")
        b = b[b.month == last].sort_values("rm_calls", ascending=False)
        cap = int(table("branch_month").capacity.iloc[0]) if len(table("branch_month")) else 0
        ch = alt.Chart(b).mark_bar(color=ACCENT, cornerRadiusEnd=3).encode(
            x=alt.X("branch_id:N", sort="-y", title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("rm_calls:Q", title=f"Calls in {month_label(last)}", scale=alt.Scale(domain=[0, cap + 1])),
            tooltip=["branch_id", "rm_calls"])
        rule = alt.Chart(pd.DataFrame({"cap": [cap]})).mark_rule(color=BAD, strokeDash=[4, 3]).encode(y="cap:Q")
        st.altair_chart(ch + rule, width="stretch")
        st.caption(f"Dashed line: capacity of {cap} calls per branch per month. No branch comes close.")

    with st.expander("Assumptions behind these numbers"):
        a = json.loads(meta.assumptions)
        st.write("The synthetic bank has no ads, clicks or calls, so responses are assumed (see docs/PIPELINE.md).")
        st.json(a)


def route_of(j: pd.DataFrame) -> pd.Series:
    import numpy as np
    return pd.Series(np.select(
        [j.rm_call & (j.rm_reason == "hot"), j.rm_call & (j.rm_reason == "clicked"), j.rm_call & (j.rm_reason == "high value"),
         j.retargeted, j.ad_shown & j.clicked, j.ad_shown],
        ["RM call: hot lead", "RM call: clicked an ad", "RM call: high value", "Retargeted after a click",
         "Ad, clicked", "Ad, no click"], "No action"), index=j.index)



# ------------------------------------------------------------------ customer journey (journey-first overview)
SEG_COLORS = {"Hot lead": "#c2410c", "Warm lead": "#d28e05", "Scored: top 10%": "#1b64be",
              "Scored: 10-30%": "#6aabf1", "Scored: rest": "#9aa4b2"}
ACTION_COLORS = {"RM call": "#5b3fd0", "Ad": "#1b64be", "No action": "#c3cad2"}


def journey_page():
    import plotly.graph_objects as go

    from ptb.dashboard import journey_view as jv

    st.title("Customer journey")
    st.caption("Who we target, why, what we do, what happens next, and what each journey is worth. "
               "Money figures are expected values against doing nothing for the same customers.")
    months = month_filter("jr_months")
    meta = table("meta").iloc[0]
    a = json.loads(meta.assumptions)
    j = table("journeys")
    j = jv.annotate(j[j.month.isin(months)], a)
    n = len(j)

    # 1 -------------------------------------------------------------
    st.header("1. Customer base")
    c = st.columns(4)
    c[0].metric("Customers", f"{j.customer_id.nunique():,}")
    c[1].metric("Months", len(months))
    c[2].metric("Customer-months", f"{n:,}", help="Every customer is reconsidered every month, so each month is a separate lead")
    c[3].metric("Digitally active", f"{j.drop_duplicates('customer_id').digital.mean():.0%}", help="Reachable by online ads")
    st.write("Every customer is eligible every month. At each month-end they get a lead score: expected revenue over "
             "the next 3 months. Triggers (bonus, policy maturity, salary raise) are detected from transactions as they happen.")

    # 2 -------------------------------------------------------------
    st.header("2. Targeting and segmentation")
    seg = jv.segment_table(j)
    hot = seg.set_index("segment").loc["Hot lead"]
    st.write(f"Customers are split by **why** they might buy now. A trigger makes a customer a hot or warm lead; everyone else "
             f"is ranked by their lead score. **{int(hot.acted_on):,} of {int(hot.lead_months):,} hot-lead months "
             f"({hot.acted_share:.0%})** were acted on. For the rest, the offered product scored too low for a call or an ad to pay.")
    seg_view = seg.assign(who=seg.segment.map(jv.SEGMENT_HELP), not_acted=seg.lead_months - seg.acted_on)
    if True:
        st.dataframe(seg_view[["segment", "who", "lead_months", "acted_on", "acted_share", "exp_revenue_score"]],
                     hide_index=True, width="stretch", column_config={
                         "segment": "Segment", "who": "Who", "lead_months": st.column_config.NumberColumn("Customer-months", format="%,d"),
                         "acted_on": st.column_config.NumberColumn("Acted on", format="%,d"),
                         "acted_share": st.column_config.NumberColumn("Share acted on", format="percent"),
                         "exp_revenue_score": st.column_config.NumberColumn("Avg lead score, THB", format="%,.0f")})
    if True:
        long = seg_view.melt(id_vars="segment", value_vars=["acted_on", "not_acted"], var_name="status", value_name="leads")
        long["status"] = long.status.map({"acted_on": "Acted on", "not_acted": "Not acted on"})
        ch = alt.Chart(long).mark_bar().encode(
            y=alt.Y("segment:N", sort=jv.SEGMENTS, title=None, axis=alt.Axis(labelLimit=160, labelOverlap=False)),
            x=alt.X("leads:Q", title="Customer-months"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["Acted on", "Not acted on"], range=[ACCENT, "#d9dee4"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["segment", "status", alt.Tooltip("leads:Q", format=",")])
        st.altair_chart(ch.properties(height=alt.Step(30)), width="stretch")

    # 3 -------------------------------------------------------------
    st.header("3. Action strategy by segment")
    st.markdown(
        f"Each lead gets the action whose **estimated extra revenue beats its cost**, judged from the lead score, the trigger, and later the click:\n"
        f"- **RM call ({a['rm_cost']:.0f} THB):** if a call is worth more than it costs and more than an ad. Hot leads are called in the "
        f"trigger month, first in line; other leads in the monthly batch. Each branch takes at most {a['rm_capacity_per_branch']} calls a month.\n"
        f"- **Ad ({a['ad_cost']:.0f} THB):** if the customer is digitally active and an ad is worth more than it costs. Warm leads get ads only.\n"
        f"- **Ad, then click:** a click doubles the estimate. If a call is now worth it, the lead goes to an RM; otherwise it is retargeted.\n"
        f"- **Otherwise, no action.**")
    left, right = st.columns([2, 3])
    with left:
        st.subheader("First action, by segment")
        mix = jv.action_mix(j)
        ch = alt.Chart(mix).mark_bar().encode(
            y=alt.Y("segment:N", sort=jv.SEGMENTS, title=None, axis=alt.Axis(labelLimit=160, labelOverlap=False)),
            x=alt.X("share:Q", stack="normalize", title="Share of customer-months", axis=alt.Axis(format="%")),
            color=alt.Color("first_action:N", scale=alt.Scale(domain=jv.FIRST_ACTIONS, range=list(ACTION_COLORS.values())),
                            legend=alt.Legend(orient="bottom", title=None)),
            order=alt.Order("first_action:N", sort="ascending"),
            tooltip=["segment", "first_action", alt.Tooltip("leads:Q", format=","), alt.Tooltip("share:Q", format=".0%")])
        st.altair_chart(ch.properties(height=alt.Step(34)), width="stretch")
    with right:
        st.subheader("Where acted-on leads go")
        nodes, links = jv.sankey_links(j)
        idx = {name: i for i, name in enumerate(nodes)}
        color = [SEG_COLORS.get(nm, "#8a94a3") for nm in nodes]
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=[f"{nm}" for nm in nodes], color=color, pad=14, thickness=14,
                      hovertemplate="%{label}: %{value:,} customer-months<extra></extra>"),
            link=dict(source=[idx[s] for s in links.source], target=[idx[t] for t in links.target], value=links.value,
                      color="rgba(138,148,163,0.28)", hovertemplate="%{source.label} → %{target.label}: %{value:,}<extra></extra>")))
        fig.update_layout(height=320, margin=dict(l=4, r=4, t=8, b=8), font=dict(size=12))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Leads with no action ({int((j.first_action == 'No action').sum()):,} customer-months) are left out so the flows are readable.")

    # 4 -------------------------------------------------------------
    st.header("4. Retargeting strategy")
    rt = jv.retarget_table(j).set_index("trigger")
    pt = jv.path_table(j)
    rpaths = pt[pt.path == "Ad, clicked, retargeted"]
    clicks = int(rt.loc["Clicked an ad", "leads"])
    c = st.columns(4)
    c[0].metric("Clicked an ad", f"{clicks:,}", help=f"{clicks / max(1, int(j.ad_shown.sum())):.1%} of ads shown")
    c[1].metric("Upgraded to an RM call", f"{int(rt.loc['Clicked an ad', 'rm_call']):,}")
    c[2].metric("Retargeted", f"{int(j.retargeted.sum()):,}", help="A second ad the month after the click")
    c[3].metric("Net from retargeted journeys", thb(rpaths.net.sum()))
    st.write(f"Customers who click but aren't worth a call get a second ad the following month "
             f"({a['retarget_cost']:.0f} THB). Customers who were due an RM call but missed it because the branch was full would "
             f"be retargeted too: this happened {int(rt.loc['RM call wanted, over capacity', 'leads'])} times, as no branch reached capacity. "
             f"Customers who don't click get no follow-up: the first ad is their whole journey.")

    # 5 -------------------------------------------------------------
    st.header("5. Cost and financial outcomes")
    costs = {"RM calls": j.cost_rm.sum(), "Ads": j.cost_ads.sum(), "Retargeting ads": j.cost_retarget.sum()}
    extra, net = j.extra_revenue.sum(), j.net.sum()
    c = st.columns(5)
    c[0].metric("Extra revenue", thb(extra))
    for col, (k, v) in zip(c[1:4], costs.items()):
        col.metric(f"Cost: {k}", thb(v))
    c[4].metric("Net gain", thb(net))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Each journey: revenue, cost and net")
        view = st.radio("Show", ["Per customer-month", "Total"], horizontal=True, key="jr_view",
                        help="Per customer-month compares journeys fairly; totals show where the money is")
        acted = pt[pt.path != "No action"].copy()
        acted["journey"] = acted.segment.astype(str) + " · " + acted.path.astype(str)
        if view == "Per customer-month":
            acted["extra_revenue"], acted["cost"], acted["net"] = (acted.extra_revenue / acted.leads,
                                                                    acted.cost / acted.leads, acted.net / acted.leads)
        order = acted.journey.tolist()
        # a badly timed call can lower revenue (fatigue): show that as revenue lost, not as revenue
        long = pd.concat([acted.assign(kind=np.where(acted.extra_revenue >= 0, "Extra revenue", "Revenue lost"),
                                       value=acted.extra_revenue),
                          acted.assign(kind="Cost", value=-acted.cost)])
        bars = alt.Chart(long).mark_bar(opacity=0.85).encode(
            y=alt.Y("journey:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            x=alt.X("value:Q", title=("THB per customer-month" if view == "Per customer-month" else "THB") + " (cost below zero)"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Extra revenue", "Cost", "Revenue lost"], range=[GOOD, BAD, "#7f1d1d"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["journey", "kind", alt.Tooltip("value:Q", format=",.1f")])
        ticks = alt.Chart(acted).mark_tick(color="#17202b", thickness=3, size=18).encode(
            y=alt.Y("journey:N", sort=order), x="net:Q",
            tooltip=["journey", alt.Tooltip("leads:Q", format=",", title="customer-months"),
                     alt.Tooltip("net:Q", format=",.1f", title="net")])
        st.altair_chart((bars + ticks).properties(height=alt.Step(30)), width="stretch")
        st.caption("Journeys in order: segment, then path. Black tick: net gain. Hot-lead calls earn about 30 THB each after their "
                   "100 THB cost; calls on leads without a trigger lose 180 to 350 THB each.")
    with right:
        st.subheader("From revenue to net gain")
        short_names = {"RM calls": "Calls", "Ads": "Ads", "Retargeting ads": "Retarget"}
        steps = [("Revenue", extra)] + [(f"− {short_names[k]}", -v) for k, v in costs.items()]
        wf = pd.DataFrame(steps, columns=["step", "amount"])
        wf["end"] = wf.amount.cumsum()
        wf["start"] = wf.end - wf.amount
        wf = pd.concat([wf, pd.DataFrame([{"step": "Net", "amount": net, "start": 0, "end": net}])], ignore_index=True)
        wf["kind"] = ["revenue"] + ["cost"] * len(costs) + ["net"]
        ch = alt.Chart(wf).mark_bar().encode(
            x=alt.X("step:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelLimit=120, labelOverlap=False)),
            y=alt.Y("start:Q", title="THB"), y2="end:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["revenue", "cost", "net"], range=[GOOD, BAD, ACCENT]), legend=None),
            tooltip=["step", alt.Tooltip("amount:Q", format=",.0f")])
        st.altair_chart(ch.properties(height=300), width="stretch")

    st.subheader("Journey details")
    detail = pt.assign(steps=pt.path.map(lambda p: " → ".join(jv.PATH_STEPS[p])))
    st.dataframe(detail[["segment", "steps", "leads", "cost_per_lead", "cost", "extra_revenue", "extra_buyers", "net", "net_per_lead"]],
                 hide_index=True, width="stretch", height=35 * (len(detail) + 1) + 3, column_config={
                     "segment": "Segment", "steps": "Journey", "leads": st.column_config.NumberColumn("Customer-months", format="%,d"),
                     "cost_per_lead": st.column_config.NumberColumn("Cost per lead", format="%,.0f"),
                     "cost": st.column_config.NumberColumn("Cost", format="%,.0f"),
                     "extra_revenue": st.column_config.NumberColumn("Extra revenue", format="%,.0f"),
                     "extra_buyers": st.column_config.NumberColumn("Extra buyers", format="%.1f"),
                     "net": st.column_config.NumberColumn("Net gain", format="%,.0f"),
                     "net_per_lead": st.column_config.NumberColumn("Net per lead", format="%,.1f")})

# ------------------------------------------------------------------ campaigns
def campaigns():
    st.title("Campaigns")
    month = month_filter("cp_month", multi=False)
    product = st.sidebar.selectbox("Product", ["All", "investment", "insurance", "both"], key="cp_product")
    j = table("journeys")
    j = j[j.month == month]
    if product != "All":
        j = j[j["product"] == product]
    ads = j[j.ad_shown]
    st.caption(f"Ads go out in the month after scoring; hot leads are acted on in the trigger month. "
               f"Showing leads scored in {month_label(month)}.")

    c = st.columns(5)
    c[0].metric("Ad audience", f"{len(ads):,}")
    c[1].metric("Clicks", f"{int(ads.clicked.sum()):,}")
    c[2].metric("Click rate", f"{ads.clicked.mean():.1%}" if len(ads) else "n/a")
    c[3].metric("Retargeted", f"{int(j.retargeted.sum()):,}")
    ad_net = ads.net.sum()
    c[4].metric("Net from ad leads", thb(ad_net))

    st.subheader("By lead type and product")
    t = j[j.targeted].groupby(["lead_type", "product"]).agg(
        leads=("customer_id", "size"), ads=("ad_shown", "sum"), clicks=("clicked", "sum"), rm_calls=("rm_call", "sum"),
        retargeted=("retargeted", "sum"), cost=("cost", "sum"), extra_revenue=("extra_revenue", "sum"), net=("net", "sum")).reset_index()
    t["click_rate"] = (t.clicks / t.ads.where(t.ads > 0)).fillna(0)
    t["lead_type"] = t.lead_type.map({"hot": "Hot (bonus or maturity)", "warm": "Warm (salary raise)", "scored": "Scored"})
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "lead_type": "Lead type", "product": "Offer", "leads": "Leads", "ads": "Ads", "clicks": "Clicks",
        "rm_calls": "RM calls", "retargeted": "Retargeted",
        "click_rate": st.column_config.NumberColumn("Click rate", format="percent"),
        "cost": st.column_config.NumberColumn("Cost", format="%,.0f"),
        "extra_revenue": st.column_config.NumberColumn("Extra revenue", format="%,.0f"),
        "net": st.column_config.NumberColumn("Net gain", format="%,.0f")})

    left, right = st.columns(2)
    with left:
        st.subheader("Click rate by score decile")
        d = ads.groupby("decile").agg(ads=("ad_shown", "size"), clicks=("clicked", "sum")).reset_index()
        d["click_rate"] = d.clicks / d.ads
        ch = alt.Chart(d).mark_bar(color=ACCENT, cornerRadiusEnd=3).encode(
            x=alt.X("decile:O", title="Score decile (1 = top 10%)", axis=alt.Axis(labelAngle=0)), y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format="%")),
            tooltip=["decile", "ads", "clicks", alt.Tooltip("click_rate:Q", format=".1%")])
        st.altair_chart(ch, width="stretch")
    with right:
        st.subheader("Audience trend")
        mo = table("journeys").groupby("month").agg(ads=("ad_shown", "sum"), clicks=("clicked", "sum")).reset_index()
        mo["label"] = mo.month.map(short_month)
        ch = alt.Chart(mo).mark_line(point=True, color=ACCENT).encode(
            x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("ads:Q", title="Ads shown"),
            tooltip=["label", "ads", "clicks"])
        st.altair_chart(ch, width="stretch")

    st.subheader("Audience export")
    audience = ads[["customer_id", "product", "lead_type", "hot_trigger", "decile", "exp_total"]].sort_values("exp_total", ascending=False)
    st.write(f"{len(audience):,} customers to upload to the ad platform as a customer list.")
    st.download_button("Download audience (CSV)", audience.to_csv(index=False).encode(),
                       file_name=f"audience_{pd.Timestamp(month):%Y_%m}_{product}.csv", mime="text/csv")
    st.dataframe(audience.head(200), hide_index=True, width="stretch")


# ------------------------------------------------------------------ RM worklist
def rm_page():
    st.title("RM worklist")
    month = month_filter("rm_month", multi=False)
    wl = table("worklist")
    wl = wl[wl.month == month]
    counts = wl.branch_id.value_counts()
    if counts.empty:
        st.info(f"No RM calls planned for {month_label(month)}.")
        return
    branches = sorted(counts.index, key=lambda b: (-counts[b], b))   # busiest first
    branch = st.sidebar.selectbox("Branch", branches, key="rm_branch",
                                  format_func=lambda b: f"{b} ({counts[b]} call{'s' if counts[b] > 1 else ''})")
    who = st.sidebar.text_input("Your name", key="rm_name", placeholder="For the call log")
    mine = wl[wl.branch_id == branch].copy()

    acts = actions()
    if len(acts):
        acts["month"] = pd.to_datetime(acts.month)
        latest = acts.sort_values("recorded_at").groupby(["customer_id", "month"]).tail(1)
        mine = mine.merge(latest[["customer_id", "month", "outcome"]], on=["customer_id", "month"], how="left")
    else:
        mine["outcome"] = None
    mine["status"] = mine.outcome.fillna("To call")

    c = st.columns(3)
    c[0].metric("Calls this month", len(mine))
    c[1].metric("Hot leads", int((mine.rm_reason == "hot").sum()))
    c[2].metric("Done", int((mine.status != "To call").sum()))

    reasons = {"hot": "Hot lead", "clicked": "Clicked an ad", "high value": "High value"}
    view = mine.assign(why=mine.rm_reason.map(reasons) + mine.hot_trigger.fillna("").map(
        lambda t: f": {t.replace('_', ' ')}" if t else ""))
    st.dataframe(view[["priority", "customer_id", "why", "product", "exp_insurance", "exp_investment", "suggested_bundle", "status"]],
                 hide_index=True, width="stretch", column_config={
                     "priority": "Priority", "customer_id": "Customer", "why": "Why", "product": "Offer",
                     "exp_insurance": st.column_config.NumberColumn("Insurance, THB", format="%,.0f"),
                     "exp_investment": st.column_config.NumberColumn("Investment, THB", format="%,.0f"),
                     "suggested_bundle": "Suggested bundle", "status": "Status"})

    st.subheader("Customer")
    cid = st.selectbox("Open a customer", mine.customer_id.tolist(), key="rm_customer")
    row = mine[mine.customer_id == cid].iloc[0]
    prof = table("customers").set_index("customer_id").loc[cid]
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"**{cid}** · {prof.age:.0f}, {prof.occupation.replace('_', ' ')}, {prof.income_monthly:,.0f} THB a month, "
                    f"{prof.marital_status}, {int(prof.n_dependents)} dependent(s)")
        st.markdown(f"**Why now:** {view.loc[view.customer_id == cid, 'why'].iloc[0]}  \n**Offer:** {row['product']}  \n"
                    f"**Expected revenue, next 3 months:** insurance {row.exp_insurance:,.0f} THB, investment {row.exp_investment:,.0f} THB")
        if isinstance(row.talking_point, str) and row.talking_point:
            st.info(row.talking_point)
    with right:
        with st.form("outcome", clear_on_submit=True):
            outcome = st.selectbox("Outcome", OUTCOMES)
            note = st.text_input("Note")
            if st.form_submit_button("Save outcome"):
                record_action(DB, cid, month, outcome, note, who)
                st.success(f"Saved: {cid}, {outcome}")
                st.rerun()

    if row["product"] in ("insurance", "both"):
        with st.expander("Live advice: bundles for a budget you choose", expanded=False):
            adv = advisor_for(str(pd.Timestamp(month).date()))
            income = float(adv.rows.loc[cid, "income_est"]) * 12
            budget = st.slider("Annual budget, THB", 1_000, int(max(income * 0.3, 5_000)), int(income * 0.1), step=500)
            a = adv.advise(cid, budget=budget)
            cols = st.columns(len(a["bundles"]))
            for col, b in zip(cols, a["bundles"]):
                col.markdown(f"**{b['name']}**  \n{b['annual_premium']:,.0f} THB a year  \ncloses {b['gap_closed']:.0%} of the gap")
                for it in b["items"]:
                    col.write(f"{it['label']}: {it['sum_assured'] / 1e3:,.0f}k ({it['premium']:,.0f})")
            for p in a["talking_points"]:
                st.write("• " + p)


# ------------------------------------------------------------------ navigation
if __name__ == "__main__" and need_store():
    nav = st.navigation([
        st.Page(overview, title="Overview", icon=":material/insights:", default=True),
        st.Page(journey_page, title="Customer journey", icon=":material/route:"),
        st.Page(campaigns, title="Campaigns", icon=":material/campaign:"),
        st.Page(rm_page, title="RM worklist", icon=":material/call:"),
    ])
    nav.run()
