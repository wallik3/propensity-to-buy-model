"""Lead temperature: hot, warm or cold, from which trigger was reported and how recently.

The buy score ranks customers by their chance of buying in the next three
months. Triggers move faster than that: the chance peaks right after a trigger
and fades within a few months. Temperature captures that timing.

Measured lift on buying in the next three months, by months since the trigger
was reported (default run, customers without a policy, June 2024 to September 2025):

                  0      1      2      3
    medical_bill  4.6x   2.6x   2.3x   1.4x
    job_change    3.2x   1.9x   1.6x   1.2x
    salary_raise  1.6x   1.2x   0.9x   0.9x
    bonus         1.7x   1.1x   1.2x   1.0x

A lead is hot where the lift is about 2x or more, warm where it is about
1.3x to 2x, and cold otherwise. Hence the windows below. They were set on an
earlier run of the generator: on this data a medical bill stays above 2x one
month longer (hot for months 0 to 2, warm in month 3), so its window is short
by a month.
"""

from __future__ import annotations

import numpy as np

TEMPERATURES = ("hot", "warm", "cold")
TEMPERATURE_RULES = {
    # trigger:      (months hot, months hot or warm), counting the report month
    "medical_bill": (2, 3),
    "job_change": (1, 3),
    "salary_raise": (0, 1),
    "bonus": (0, 1),
}
# When several triggers are live, the strongest one sets the reason.
PRIORITY = ("medical_bill", "job_change", "salary_raise", "bonus")


def temperature_columns(months_since: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build temperature columns from (n x m) months-since-trigger matrices.

    Returns temperature ("hot" / "warm" / "cold") and temperature_trigger, the trigger
    behind a hot or warm lead ("" when cold).
    """
    shape = next(iter(months_since.values())).shape
    level = np.zeros(shape, dtype=int)            # 2 hot, 1 warm, 0 cold
    trigger = np.full(shape, "", dtype=object)
    for typ in reversed(PRIORITY):                # strongest last, so it wins ties
        hot_m, warm_m = TEMPERATURE_RULES[typ]
        lv = np.where(months_since[typ] < hot_m, 2, np.where(months_since[typ] < warm_m, 1, 0))
        take = lv >= np.maximum(level, 1)
        trigger[take] = typ
        level = np.maximum(level, lv)
    temp = np.array(["cold", "warm", "hot"], dtype=object)[level]
    return {"temperature": temp, "temperature_trigger": trigger}
