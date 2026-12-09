"""The health insurance product: package catalog and the current tariff.

A package is an annual coverage limit, a copayment (the share of each hospital
bill the customer pays) and an optional outpatient (OPD) rider. A higher limit
also comes with a better room and more covered items, so its bills run higher. The tariff is the price list the bank sells
at today. It is rated on age and package only, the way a simple retail plan is,
so risk that comes from anything else (hidden health, region, claim history)
is not priced. Finding that unpriced risk is the job of the pure premium model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

LIMITS = (500_000, 1_000_000, 3_000_000, 5_000_000)  # annual inpatient limit, THB
COPAYS = (0.0, 0.3)                                  # share of each hospital bill
OPD_OPTIONS = (False, True)

# Tariff: annual premium = IPD part + OPD rider part.
IPD_BASE = 8_000.0            # age 30, 1M limit, no copay
IPD_AGE_SLOPE = 0.040         # +4.1% per year of age
LIMIT_FACTOR = {500_000: 0.85, 1_000_000: 1.00, 3_000_000: 1.12, 5_000_000: 1.20}
COPAY_FACTOR = {0.0: 1.00, 0.3: 0.70}
OPD_BASE = 6_000.0
OPD_AGE_SLOPE = 0.015
REFERENCE_PACKAGE = (1_000_000, 0.0, False)  # used to compare customers on one footing
PLAN_ELASTICITY = 0.1         # hospital bills scale with (limit / 1M) ** 0.1: room and benefits


def plan_factor(limit) -> np.ndarray:
    """How much larger a hospital bill runs on a plan than on the 1M plan."""
    return (np.asarray(limit, dtype=float) / 1_000_000) ** PLAN_ELASTICITY


@dataclass(frozen=True)
class Package:
    limit: int
    copay: float
    opd: bool

    @property
    def code(self) -> str:
        lim = f"{self.limit // 1_000_000}M" if self.limit >= 1_000_000 else f"{self.limit // 1_000}k"
        return f"{lim}-C{round(self.copay * 100)}{'-OPD' if self.opd else ''}"


CATALOG = tuple(Package(lim, cp, opd) for lim, cp, opd in product(LIMITS, COPAYS, OPD_OPTIONS))


def tariff(age, limit, copay, opd) -> np.ndarray:
    """Annual list premium in THB for each row (all inputs broadcast)."""
    age = np.asarray(age, dtype=float)
    lim_f = pd.Series(np.broadcast_to(limit, age.shape).ravel()).map(LIMIT_FACTOR).to_numpy().reshape(age.shape)
    cp = np.round(np.broadcast_to(np.asarray(copay, dtype=float), age.shape).ravel(), 2)
    ded_f = pd.Series(cp).map(COPAY_FACTOR).to_numpy().reshape(age.shape)
    ipd = IPD_BASE * np.exp(IPD_AGE_SLOPE * (age - 30)) * lim_f * ded_f
    opd_part = OPD_BASE * np.exp(OPD_AGE_SLOPE * (age - 30)) * np.asarray(opd, dtype=float)
    return np.round(ipd + opd_part, 0)


def catalog_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"package": p.code, "limit": p.limit, "copay": p.copay, "opd": p.opd} for p in CATALOG
    ])
