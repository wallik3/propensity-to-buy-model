"""Hot leads: customers to contact now because a trigger was just reported.

The monthly lead score ranks customers by expected revenue over the next three
months. Triggers act faster than that: the chance of buying peaks in the month
the trigger appears and fades within one or two months. So triggers bypass the
monthly score and flag the customer as a hot lead for immediate follow-up.

Measured lift on buying (default run), by months after the trigger is reported:

    bonus -> investment       4.1x, 2.7x, then ~1.3x
    maturity -> investment    8.2x, 2.4x, then ~2.5x
    raise -> insurance        1.9x, then below 1x

Hence the windows and products below.
"""

from __future__ import annotations

import numpy as np

HOT_RULES = {
    # trigger:         (months hot, counting the report month; product to offer)
    "policy_maturity": (2, "investment"),
    "bonus": (2, "investment"),
    "salary_raise": (1, "insurance"),
}
# When several triggers are live, the strongest one sets the reason and product.
PRIORITY = ("policy_maturity", "bonus", "salary_raise")


def hot_lead_columns(months_since: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build hot-lead columns from (n x m) months-since-trigger matrices.

    Returns hot_lead (bool), hot_lead_trigger and hot_lead_product ("" when not hot),
    and hot_lead_new (True only in the first hot month of a trigger, to count leads once).
    """
    shape = next(iter(months_since.values())).shape
    trigger = np.full(shape, "", dtype=object)
    product = np.full(shape, "", dtype=object)
    new = np.zeros(shape, dtype=bool)
    for typ in reversed(PRIORITY):  # strongest last, so it wins
        window, offer = HOT_RULES[typ]
        live = months_since[typ] < window
        trigger[live] = typ
        product[live] = offer
        new |= months_since[typ] == 0
    hot = trigger != ""
    return {
        "hot_lead": hot,
        "hot_lead_trigger": trigger,
        "hot_lead_product": product,
        "hot_lead_new": new & hot,
    }
