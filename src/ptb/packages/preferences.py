"""Which packages each behaviour bin wants, from what similar customers bought.

For each behaviour bin, the share of past buyers who chose each coverage limit,
each deductible and the OPD rider (smoothed toward the overall shares, so thin
bins borrow from the rest). A package's appeal is the product of its three shares,
scaled so the bin's favourite package scores 1. The LP reads appeal as: offering a
prospect their bin's favourite package converts at the full rate, a less wanted
package proportionally less.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.data.products import CATALOG, DEDUCTIBLES, LIMITS, OPD_OPTIONS

SMOOTHING = 20  # pseudo-buyers at the overall shares


def package_appeal(purchases: pd.DataFrame, panel: pd.DataFrame, segmenter, upto: pd.Timestamp) -> pd.DataFrame:
    """Appeal per (bin, package) from purchases made up to `upto`. Rows: bins; columns: package codes."""
    pu = purchases[purchases.purchase_date < upto + pd.offsets.MonthBegin(1)].copy()
    pu["month"] = pu.purchase_date.dt.to_period("M").dt.to_timestamp()
    x = pu.merge(panel[["customer_id", "month", segmenter.x, segmenter.y]], on=["customer_id", "month"])
    x["bin"] = segmenter.behaviour_bin(x)
    shares = {}
    for col, levels in (("coverage_limit", LIMITS), ("deductible", DEDUCTIBLES), ("opd_rider", OPD_OPTIONS)):
        overall = x[col].value_counts(normalize=True).reindex(levels, fill_value=0)
        counts = pd.crosstab(x.bin, x[col]).reindex(index=segmenter.bin_names, columns=list(levels), fill_value=0)
        shares[col] = (counts + SMOOTHING * overall.to_numpy()).div(counts.sum(axis=1) + SMOOTHING, axis=0)
    out = pd.DataFrame(index=segmenter.bin_names)
    for pk in CATALOG:
        out[pk.code] = (shares["coverage_limit"][pk.limit] * shares["deductible"][pk.deductible]
                        * shares["opd_rider"][pk.opd])
    return out.div(out.max(axis=1), axis=0)
