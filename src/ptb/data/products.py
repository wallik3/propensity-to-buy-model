"""The health insurance product: package catalog and the current tariff.

A package is an annual coverage limit, a deductible per admission and an
optional outpatient (OPD) rider. The tariff is the price list the bank sells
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
DEDUCTIBLES = (0, 20_000)                            # per admission, THB
OPD_OPTIONS = (False, True)

# Tariff: annual premium = IPD part + OPD rider part.
IPD_BASE = 8_000.0            # age 30, 1M limit, no deductible
IPD_AGE_SLOPE = 0.040         # +4.1% per year of age
LIMIT_FACTOR = {500_000: 0.85, 1_000_000: 1.00, 3_000_000: 1.12, 5_000_000: 1.20}
DEDUCTIBLE_FACTOR = {0: 1.00, 20_000: 0.70}
OPD_BASE = 6_000.0
OPD_AGE_SLOPE = 0.015
REFERENCE_PACKAGE = (1_000_000, 0, False)  # used to compare customers on one footing


@dataclass(frozen=True)
class Package:
    limit: int
    deductible: int
    opd: bool

    @property
    def code(self) -> str:
        lim = f"{self.limit // 1_000_000}M" if self.limit >= 1_000_000 else f"{self.limit // 1_000}k"
        ded = "D0" if self.deductible == 0 else f"D{self.deductible // 1_000}k"
        return f"{lim}-{ded}{'-OPD' if self.opd else ''}"


CATALOG = tuple(Package(lim, ded, opd) for lim, ded, opd in product(LIMITS, DEDUCTIBLES, OPD_OPTIONS))


def tariff(age, limit, deductible, opd) -> np.ndarray:
    """Annual list premium in THB for each row (all inputs broadcast)."""
    age = np.asarray(age, dtype=float)
    lim_f = pd.Series(np.broadcast_to(limit, age.shape).ravel()).map(LIMIT_FACTOR).to_numpy().reshape(age.shape)
    ded_f = pd.Series(np.broadcast_to(deductible, age.shape).ravel()).map(DEDUCTIBLE_FACTOR).to_numpy().reshape(age.shape)
    ipd = IPD_BASE * np.exp(IPD_AGE_SLOPE * (age - 30)) * lim_f * ded_f
    opd_part = OPD_BASE * np.exp(OPD_AGE_SLOPE * (age - 30)) * np.asarray(opd, dtype=float)
    return np.round(ipd + opd_part, 0)


def catalog_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"package": p.code, "limit": p.limit, "deductible": p.deductible, "opd": p.opd} for p in CATALOG
    ])
