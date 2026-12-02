"""Bandit policies that pick an arm per lead from the lead's segment.

Rewards are net revenue in THB: mostly -cost or 0, sometimes thousands. All
policies keep the same per (segment, arm) running statistics.
"""

from __future__ import annotations

import numpy as np

from ptb.bandit.env import ARMS, SEGMENTS


class Policy:
    name = "policy"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        shape = (len(SEGMENTS), len(ARMS))
        self.n = np.zeros(shape)
        self.sum = np.zeros(shape)
        self.sumsq = np.zeros(shape)

    def update(self, seg: np.ndarray, arm: np.ndarray, reward: np.ndarray) -> None:
        np.add.at(self.n, (seg, arm), 1)
        np.add.at(self.sum, (seg, arm), reward)
        np.add.at(self.sumsq, (seg, arm), reward ** 2)

    @property
    def mean(self) -> np.ndarray:
        return np.divide(self.sum, self.n, out=np.zeros_like(self.sum), where=self.n > 0)

    @property
    def var(self) -> np.ndarray:
        v = np.divide(self.sumsq, self.n, out=np.zeros_like(self.sum), where=self.n > 0) - self.mean ** 2
        return np.maximum(v, 1.0)

    def choose(self, seg: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Fixed(Policy):
    def __init__(self, arm: str, seed: int = 0):
        super().__init__(seed)
        self.arm = ARMS.index(arm)
        self.name = f"always {arm}"

    def choose(self, seg):
        return np.full(len(seg), self.arm)


class Uniform(Policy):
    """A plain A/B/C test: equal random split, never adapts."""
    name = "A/B test (equal split)"

    def choose(self, seg):
        return self.rng.integers(0, len(ARMS), len(seg))


class EpsilonGreedy(Policy):
    def __init__(self, epsilon: float = 0.1, seed: int = 0):
        super().__init__(seed)
        self.epsilon = epsilon
        self.name = f"epsilon-greedy ({epsilon:g})"

    def choose(self, seg):
        untried = self.n[seg] == 0
        greedy = np.where(untried.any(axis=1), untried.argmax(axis=1), self.mean[seg].argmax(axis=1))
        explore = self.rng.random(len(seg)) < self.epsilon
        return np.where(explore, self.rng.integers(0, len(ARMS), len(seg)), greedy)


class UCB(Policy):
    """Upper confidence bound on the mean reward, scaled by its standard error."""

    def __init__(self, c: float = 2.0, seed: int = 0):
        super().__init__(seed)
        self.c = c
        self.name = "UCB"

    def choose(self, seg):
        n = self.n[seg]
        bound = self.mean[seg] + self.c * np.sqrt(self.var[seg] / np.maximum(n, 1))
        bound = np.where(n == 0, np.inf, bound)
        return bound.argmax(axis=1)


class Thompson(Policy):
    """Gaussian Thompson sampling: draw each arm's mean from N(mean, var / n) and pick the best."""
    name = "Thompson sampling"

    def __init__(self, prior_sd: float = 500.0, seed: int = 0):
        super().__init__(seed)
        self.prior_sd = prior_sd

    def choose(self, seg):
        n = self.n[seg]
        sd = np.where(n > 1, np.sqrt(self.var[seg] / np.maximum(n, 1)), self.prior_sd)
        draw = self.rng.normal(self.mean[seg], sd)
        return draw.argmax(axis=1)


class SafeThompson(Thompson):
    """Thompson sampling with a safe cold start.

    Rewards arrive months late, so plain Thompson sampling assigns its first batches
    blind and pays for expensive arms. Until every arm in a segment has `min_results`
    outcomes, this version sends leads to the safe default ("none") and explores with
    only an `explore` share of them. After that it is plain Thompson sampling.
    """
    name = "Thompson, safe start"

    def __init__(self, explore: float = 0.2, min_results: int = 30, default: str = "none",
                 prior_sd: float = 500.0, seed: int = 0):
        super().__init__(prior_sd=prior_sd, seed=seed)
        self.explore, self.min_results = explore, min_results
        self.default = ARMS.index(default)

    def choose(self, seg):
        arm = super().choose(seg)
        cold = (self.n[seg] < self.min_results).any(axis=1)
        explore = self.rng.random(len(seg)) < self.explore
        return np.where(cold & ~explore, self.default, arm)


class Oracle(Policy):
    """Knows the best arm per segment from the simulator. An upper bound, not a real policy."""
    name = "oracle (knows the best arm)"

    def __init__(self, best: dict[str, str], seed: int = 0):
        super().__init__(seed)
        self.best = np.array([ARMS.index(best[s]) for s in SEGMENTS])

    def choose(self, seg):
        return self.best[seg]
