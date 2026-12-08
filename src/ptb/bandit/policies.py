"""Pricing policies: pick a price arm for each offer from the lead's segment only.

Every policy sees the same thing per offer: the segment, and, three months
later, whether the customer bought and the margin the bank booked. No policy
looks at a customer's own features, so the price is set per segment.

Most offers do not sell, and a sale is worth tens of thousands of baht, so the
results are very noisy against differences of a few percent between prices.
Learning each segment's prices one by one needs more offers than a campaign
makes. The shared-curve policy learns one price response from every offer in
every segment and lets each segment's own margins pick its price, so it gets
there much sooner.
"""

from __future__ import annotations

import numpy as np


class Policy:
    name = "policy"

    def __init__(self, n_segments: int, n_arms: int, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.n_arms = n_arms
        shape = (n_segments, n_arms)
        self.n = np.zeros(shape)
        self.sales = np.zeros(shape)
        self.sum = np.zeros(shape)
        self.sumsq = np.zeros(shape)
        self.margin_sum = np.zeros(shape)   # booked margin per sale at each arm, summed over leads seen
        self.leads_seen = np.zeros(n_segments)

    def see(self, seg: np.ndarray, margin: np.ndarray) -> None:
        """Margins per sale at every arm are known before the offer (price and cost model)."""
        np.add.at(self.margin_sum, seg, margin)
        np.add.at(self.leads_seen, seg, 1)

    def update(self, seg: np.ndarray, arm: np.ndarray, bought: np.ndarray, reward: np.ndarray) -> None:
        np.add.at(self.n, (seg, arm), 1)
        np.add.at(self.sales, (seg, arm), bought)
        np.add.at(self.sum, (seg, arm), reward)
        np.add.at(self.sumsq, (seg, arm), reward ** 2)

    @property
    def mean(self) -> np.ndarray:
        return np.divide(self.sum, self.n, out=np.zeros_like(self.sum), where=self.n > 0)

    @property
    def var(self) -> np.ndarray:
        v = np.divide(self.sumsq, self.n, out=np.zeros_like(self.sum), where=self.n > 0) - self.mean ** 2
        return np.maximum(v, 1.0)

    @property
    def mean_margin(self) -> np.ndarray:
        return self.margin_sum / np.maximum(self.leads_seen, 1)[:, None]

    def choose(self, seg: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Fixed(Policy):
    def __init__(self, n_segments, n_arms, arm: int, label: str, seed: int = 0):
        super().__init__(n_segments, n_arms, seed)
        self.arm = arm
        self.name = f"always {label}"

    def choose(self, seg):
        return np.full(len(seg), self.arm)


class Uniform(Policy):
    """A plain A/B test: equal random split across prices, never adapts."""
    name = "A/B test (equal split)"

    def choose(self, seg):
        return self.rng.integers(0, self.n_arms, len(seg))


class TakeUpThompson(Policy):
    """Thompson sampling with each (segment, price) learned on its own.

    Each price's take-up in a segment has a beta posterior (prior mean `prior_rate`,
    worth `prior_weight` offers). The policy draws a take-up per price, multiplies
    by the segment's average booked margin per sale at that price, and offers the
    best. The margin is not learned: the bank knows its own price and cost estimate.
    With no results yet every price looks equally likely to sell, so the policy
    leans to the highest margin.
    """
    name = "Thompson, each price alone"

    def __init__(self, n_segments, n_arms, prior_rate: float = 0.05, prior_weight: float = 10.0, seed: int = 0):
        super().__init__(n_segments, n_arms, seed)
        self.a0, self.b0 = prior_rate * prior_weight, (1 - prior_rate) * prior_weight

    def choose(self, seg):
        a = self.a0 + self.sales[seg]
        b = self.b0 + self.n[seg] - self.sales[seg]
        return (self.rng.beta(a, b) * self.mean_margin[seg]).argmax(axis=1)


class Oracle(Policy):
    """Knows the best price per segment from the simulator's answer key. An upper
    bound, not a real policy."""
    name = "oracle (knows the best price)"

    def __init__(self, n_segments, n_arms, best: np.ndarray, seed: int = 0):
        super().__init__(n_segments, n_arms, seed)
        self.best = np.asarray(best)

    def choose(self, seg):
        return self.best[seg]


class SharedCurveThompson(Policy):
    """Thompson sampling with one price response shared by all segments.

    Take-up is modelled as logit(take-up) = a[segment] + b * log(price multiple):
    each segment has its own level, the effect of price is learned from every
    offer in every segment. The policy draws (a, b) from the posterior (a Laplace
    approximation of a Bayesian logistic regression on the sales so far), turns
    them into a take-up per price, multiplies by the segment's booked margin per
    sale at that price and offers the best. The prior puts the price effect at zero,
    so with no results yet the policy also leans to the highest margin.
    """
    name = "Thompson, shared price curve"

    def __init__(self, n_segments, n_arms, log_prices, prior_rate: float = 0.05,
                 level_sd: float = 2.0, slope_sd: float = 3.0, seed: int = 0):
        super().__init__(n_segments, n_arms, seed)
        self.log_prices = np.asarray(log_prices, dtype=float)
        k = n_segments + 1
        self.prior_mean = np.r_[np.full(n_segments, np.log(prior_rate / (1 - prior_rate))), 0.0]
        self.prior_prec = np.diag(np.r_[np.full(n_segments, level_sd ** -2.0), slope_sd ** -2.0])
        self.theta = self.prior_mean.copy()
        self.chol = np.linalg.cholesky(np.linalg.inv(self.prior_prec))
        # design: one row per (segment, arm) cell
        s, a = np.indices((n_segments, n_arms)).reshape(2, -1)
        self.X = np.zeros((s.size, k))
        self.X[np.arange(s.size), s] = 1.0
        self.X[:, -1] = self.log_prices[a]

    def update(self, seg, arm, bought, reward):
        super().update(seg, arm, bought, reward)
        n, y = self.n.ravel(), self.sales.ravel()
        theta = self.theta
        for _ in range(25):  # Newton steps on the log posterior
            p = 1 / (1 + np.exp(-self.X @ theta))
            grad = self.X.T @ (y - n * p) - self.prior_prec @ (theta - self.prior_mean)
            hess = (self.X * (n * p * (1 - p))[:, None]).T @ self.X + self.prior_prec
            step = np.linalg.solve(hess, grad)
            theta = theta + step
            if np.abs(step).max() < 1e-8:
                break
        self.theta = theta
        self.chol = np.linalg.cholesky(np.linalg.inv(hess))

    def choose(self, seg):
        draw = self.theta + self.rng.standard_normal((len(seg), self.theta.size)) @ self.chol.T
        logit = draw[np.arange(len(seg)), seg][:, None] + draw[:, -1:] * self.log_prices[None, :]
        return (self.mean_margin[seg] / (1 + np.exp(-logit))).argmax(axis=1)
