"""Save the models behind a month's contact list as .pkl files, and load them back.

python -m ptb.pipeline writes the last month's set to <out>/models:

  buy_model.pkl     BuyModel: chance of buying in the next 3 months, before the seasonal factor
  claim_model.pkl   PurePremiumModel: expected claims per month, inpatient and outpatient
  segmenter.pkl     Segmenter: the behaviour bins (crossed with risk level into segments)
  manifest.json     the month, the feature columns, the seasonal factor, the risk cut points
                    and the library versions the pickles were written with

Pickles load only with the same code and close library versions, so the manifest
records them. To score a month the way score_month does:

  m = load_models("data/pipeline/models")
  p_buy = m["buy"].predict(X[m["manifest"]["buy_features"]]) * m["manifest"]["seasonal_factor"]
  pp_ref = m["claims"].predict(with_package(X[m["manifest"]["claim_features"]], *REFERENCE_PACKAGE))
"""

from __future__ import annotations

import json
import pickle
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ptb.data.products import REFERENCE_PACKAGE
from ptb.pipeline.run import MonthResult
from ptb.scoring.tiers import BUY_TIER_CUTS, RISK_CUTS, risk_cut_points
from ptb.segment import Segmenter

FILES = {"buy": "buy_model.pkl", "claims": "claim_model.pkl", "segmenter": "segmenter.pkl"}
LIBRARIES = ("numpy", "pandas", "scikit-learn", "lightgbm", "optbinning")


def _version(lib: str) -> str | None:
    try:
        return version(lib)
    except PackageNotFoundError:
        return None


def save_models(path: str | Path, result: MonthResult, segmenter: Segmenter) -> Path:
    """Write the month's buy model, claim model and segmenter as pickles, plus a manifest."""
    if result.models is None:
        raise ValueError("this MonthResult carries no models")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    buy, claims = result.models
    for key, obj in (("buy", buy), ("claims", claims), ("segmenter", segmenter)):
        with open(path / FILES[key], "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    s = result.scores
    manifest = {
        "month": f"{result.month:%Y-%m}",
        "trained_on": "customer-months whose 3-month outcome was known by the end of this month",
        "files": FILES,
        "buy_kind": buy.kind,
        "claim_kind": claims.kind,
        "buy_features": list(buy.columns_),
        "claim_features": list(claims.columns_),
        "seasonal_factor": float(s.seasonal_factor.iloc[0]),
        "buy_tier_cuts": list(BUY_TIER_CUTS),
        "risk_cuts": list(RISK_CUTS),
        "risk_cut_points": list(risk_cut_points(s.pp_ref.to_numpy())),
        "reference_package": {"limit": REFERENCE_PACKAGE[0], "copay": REFERENCE_PACKAGE[1],
                              "opd_rider": REFERENCE_PACKAGE[2]},
        "segment_attributes": [segmenter.x, segmenter.y],
        "python": platform.python_version(),
        "libraries": {lib: _version(lib) for lib in LIBRARIES},
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def load_models(path: str | Path) -> dict:
    """The saved models: {"buy", "claims", "segmenter", "manifest"}."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    out = {"manifest": manifest}
    for key, name in manifest["files"].items():
        with open(path / name, "rb") as f:
            out[key] = pickle.load(f)
    return out
