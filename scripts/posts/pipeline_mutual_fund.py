"""Post 2 figures: the lead pipeline on mutual funds alone (insurance scores, chances and revenue zeroed).

Run from the repo root: python scripts/posts/pipeline_mutual_fund.py
"""
import sys, warnings, pickle; sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import build_inputs, compare, funnel, run_strategies, stages
from ptb.scoring import BacktestConfig, run_backtest
bank = generate(GeneratorConfig(n_customers=5000, n_months=24, seed=42))
fs = build_features_from_bank(bank)
bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("seasonal",)))
preds = bt.predictions[["customer_id", "month", "line", "pred"]]
def summarize(j, label):
    c = compare(j); print(f"\n=== {label}\n", c[["strategy","ads","rm_calls","cost","extra_revenue","net_gain"]].round(0).to_string(index=False))
    f = funnel(j); print(f[["route","leads","cost","extra_revenue","net"]].round(0).to_string(index=False))
    full = j[j.strategy == "full"]; base = j[j.strategy == "none"].set_index(["customer_id","month"]).exp_revenue
    extra = full.set_index(["customer_id","month"]).exp_revenue - base
    hotcall = (full.rm_call & (full.rm_reason == "hot")).to_numpy()
    print("hot-call share of extra revenue", round(extra[hotcall].sum() / extra.sum(), 3))
    hot = full.lead_type == "hot"
    print("hot leads", int(hot.sum()), "no action share", round((hot & ~full.targeted).sum() / hot.sum(), 3))
    seg = np.where(full.lead_type != "scored", full.lead_type, np.where(full.decile == 1, "top10", np.where(full.decile <= 3, "10-30", "rest")))
    act = np.where(full.rm_call & (full.contact_month == 0) | (full.rm_call & full.rm_reason.isin(["hot","high value"])), "rm", np.where(full.ad_shown, "ad", "none"))
    print(pd.crosstab(seg, act, normalize="index").round(3)); print(pd.Series(seg).value_counts())
    print("customer-months", len(full))
    return c
j_orig = run_strategies(build_inputs(fs, bank, preds)); summarize(j_orig, "both lines (original)")
inp = build_inputs(fs, bank, preds)
inp["scores"]["insurance"] = -1.0
inp["p"]["insurance"] = np.full_like(inp["p"]["insurance"], 1e-12)
inp["revenue"]["insurance"] = np.zeros_like(inp["revenue"]["insurance"])
h = inp["hot"].copy(); h.loc[h.hot_lead_product.fillna("") != "", "hot_lead_product"] = "investment"; inp["hot"] = h
j = run_strategies(inp); summarize(j, "mutual fund only")
if len(sys.argv) > 1: pickle.dump(j, open(f"{sys.argv[1]}/journeys_mf.pkl", "wb"))
