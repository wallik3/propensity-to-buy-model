"""Policies that pick, per segment, which package to offer: the LP's optimal or the runner-up.

Every policy sees the same thing per offer: the segment, and, three months
later, whether the customer bought and the margin the bank booked. No policy
looks at a customer's own features, so the choice is made per segment.

Most offers do not sell and a sale is worth tens of thousands of baht, so raw
rewards are noisy. The Thompson policy learns only the take-up of each arm and
multiplies it by the margin per sale, which the bank already knows from its own
price and cost estimate.
"""

from __future__ import annotations

import numpy as np


class Policy:
    name = "policy"

    def __init__(self, n_segments: int, n_arms: int, valid: np.ndarray | None = None, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.n_arms = n_arms
        shape = (n_segments, n_arms)
        self.valid = np.ones(shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
        self.n = np.zeros(shape)
        self.sales = np.zeros(shape)
        self.sum = np.zeros(shape)
        self.margin_sum = np.zeros(shape)   # booked margin per sale at each arm, summed over leads seen
        self.leads_seen = np.zeros(n_segments)

    def see(self, seg: np.ndarray, margin: np.ndarray) -> None:
        """Margins per sale for every arm are known before the offer (price and cost model)."""
        np.add.at(self.margin_sum, seg, np.nan_to_num(margin))
        np.add.at(self.leads_seen, seg, 1)

    def update(self, seg: np.ndarray, arm: np.ndarray, bought: np.ndarray, reward: np.ndarray) -> None:
        np.add.at(self.n, (seg, arm), 1)
        np.add.at(self.sales, (seg, arm), bought)
        np.add.at(self.sum, (seg, arm), reward)

    @property
    def mean_margin(self) -> np.ndarray:
        return self.margin_sum / np.maximum(self.leads_seen, 1)[:, None]

    def _best(self, score: np.ndarray, seg: np.ndarray) -> np.ndarray:
        return np.where(self.valid[seg], score, -np.inf).argmax(axis=1)

    def choose(self, seg: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Fixed(Policy):
    def __init__(self, n_segments, n_arms, arm: int, label: str, valid=None, seed: int = 0):
        super().__init__(n_segments, n_arms, valid, seed)
        self.arm = arm
        self.name = f"always {label}"

    def choose(self, seg):
        return np.where(self.valid[seg, self.arm], self.arm, 0)


class Uniform(Policy):
    """A plain A/B test: equal random split across a segment's arms, never adapts."""
    name = "A/B test (equal split)"

    def choose(self, seg):
        return self._best(self.rng.random((len(seg), self.n_arms)), seg)


class TakeUpThompson(Policy):
    """Thompson sampling on take-up.

    Each arm's take-up in a segment has a beta posterior (prior mean `prior_rate`,
    worth `prior_weight` offers). For every lead the policy draws a take-up per arm,
    multiplies it by the segment's average booked margin per sale on that arm, and
    offers the best. The margin is not learned: the bank knows its own price and
    cost estimate. With no results yet both arms look equally likely to sell.
    """
    name = "Thompson sampling"

    def __init__(self, n_segments, n_arms, valid=None, prior_rate: float = 0.05, prior_weight: float = 10.0,
                 seed: int = 0):
        super().__init__(n_segments, n_arms, valid, seed)
        self.a0, self.b0 = prior_rate * prior_weight, (1 - prior_rate) * prior_weight

    def choose(self, seg):
        a = self.a0 + self.sales[seg]
        b = self.b0 + self.n[seg] - self.sales[seg]
        return self._best(self.rng.beta(a, b) * self.mean_margin[seg], seg)


class Oracle(Policy):
    """Knows the best arm per segment from the simulator's answer key. An upper bound,
    not a real policy."""
    name = "oracle (knows the best package)"

    def __init__(self, n_segments, n_arms, best: np.ndarray, valid=None, seed: int = 0):
        super().__init__(n_segments, n_arms, valid, seed)
        self.best = np.asarray(best)

    def choose(self, seg):
        return self.best[seg]
