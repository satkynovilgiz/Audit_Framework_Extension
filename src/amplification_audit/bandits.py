"""
bandits.py
==========

Three bandit policies used in the papers:

  - EpsilonGreedyBandit               (companion paper, Section 3.2)
  - UCB1Bandit                        (technical extension, Section 5.2)
  - QualityAwareThompsonSampling      (technical extension, Section 5.2, Eq. 3)

All policies expose the same minimal interface:

    policy = SomeBandit(n_items, ...)
    for t in range(n_rounds):
        a = policy.select_action()
        reward = environment.pull(a)
        policy.update(a, reward)

`run_bandit_simulation` below wraps this loop and records the extremity of
whichever item was shown at each round, which is the quantity plotted in
Figures 2 (companion paper) and 5 (technical extension).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .content_pool import ContentPool


class EpsilonGreedyBandit:
    """Epsilon-greedy bandit with incremental sample-average value estimation.

    Used in the companion paper's Section 3.2 simulation to show that even
    the simplest possible reinforcement-learning algorithm, with no notion
    of "extremity" anywhere in its update rule, converges toward
    high-engagement (and therefore, under the content model in
    content_pool.py, high-extremity) arms.
    """

    def __init__(self, n_items: int, epsilon: float = 0.08, rng: np.random.Generator | None = None):
        self.n_items = n_items
        self.epsilon = epsilon
        self.rng = rng or np.random.default_rng()
        self.counts = np.zeros(n_items)
        self.estimates = np.zeros(n_items)

    def select_action(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_items))
        return int(np.argmax(self.estimates))

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.estimates[action] += (reward - self.estimates[action]) / self.counts[action]


class UCB1Bandit:
    """Standard UCB1 (Auer, Cesa-Bianchi & Fischer, 2002).

    Explores each arm at a rate that depends only on its visit count and the
    round number -- it has no mechanism for favoring exploration of arms
    that are informative about quality or outrage specifically. This is the
    "content-blind exploration schedule" discussed in Section 5.2 of the
    technical extension.
    """

    def __init__(self, n_items: int, c: float = 1.4, rng: np.random.Generator | None = None):
        self.n_items = n_items
        self.c = c
        self.rng = rng or np.random.default_rng()
        self.counts = np.zeros(n_items)
        self.sums = np.zeros(n_items)
        self._t = 0

    def select_action(self) -> int:
        self._t += 1
        unseen = np.where(self.counts == 0)[0]
        if len(unseen) > 0:
            return int(unseen[0])
        means = self.sums / self.counts
        ucb = means + self.c * np.sqrt(2 * np.log(self._t) / self.counts)
        return int(np.argmax(ucb))

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.sums[action] += reward


class QualityAwareThompsonSampling:
    """Quality-aware Thompson Sampling with an outrage penalty and a forced
    exploration floor (technical extension, Section 5.2, Eq. 3):

        theta_a ~ Beta(alpha_a, beta_a)
        R_tilde_a = theta_a - lam_q*(1 - Q_a) - lam_o*O_a + kappa / sqrt(n_a + 1)
        a_t = argmax_a R_tilde_a

    with probability rho_min, the action is instead drawn uniformly at
    random regardless of R_tilde -- a hard floor that guarantees continued
    information-gathering and is the mechanism that prevents the
    feedback-loop lock-in analyzed in Section 5.1 / Jiang et al. (2019).

    Parameters
    ----------
    quality, outrage : np.ndarray, shape (n_items,)
        Per-item quality and outrage scores from a ContentPool.
    lam_q, lam_o : float
        Penalty weights on (1 - quality) and outrage respectively.
    kappa : float
        Visit-count exploration bonus weight.
    rho_min : float
        Forced-exploration floor: minimum probability of a uniformly
        random action at every round, independent of the posterior.
    """

    def __init__(
        self,
        n_items: int,
        quality: np.ndarray,
        outrage: np.ndarray,
        lam_q: float = 0.32,
        lam_o: float = 0.55,
        kappa: float = 0.3,
        rho_min: float = 0.05,
        rng: np.random.Generator | None = None,
    ):
        self.n_items = n_items
        self.quality = quality
        self.outrage = outrage
        self.lam_q = lam_q
        self.lam_o = lam_o
        self.kappa = kappa
        self.rho_min = rho_min
        self.rng = rng or np.random.default_rng()
        self.alpha = np.ones(n_items)
        self.beta = np.ones(n_items)
        self.counts = np.zeros(n_items)

    def select_action(self) -> int:
        if self.rng.random() < self.rho_min:
            return int(self.rng.integers(0, self.n_items))
        theta = self.rng.beta(self.alpha, self.beta)
        score = (
            theta
            - self.lam_q * (1 - self.quality)
            - self.lam_o * self.outrage
            + self.kappa / np.sqrt(self.counts + 1)
        )
        return int(np.argmax(score))

    def update(self, action: int, reward: float) -> None:
        self.alpha[action] += reward
        self.beta[action] += 1 - reward
        self.counts[action] += 1


@dataclass
class SimulationResult:
    shown_extremity: np.ndarray
    shown_action: np.ndarray
    rewards: np.ndarray
    pool: ContentPool = field(repr=False)


def run_bandit_simulation(policy, pool: ContentPool, n_rounds: int, reward_rng: np.random.Generator) -> SimulationResult:
    """Run `policy` against `pool` for `n_rounds` and record what was shown.

    `policy` must expose `.select_action() -> int` and `.update(action, reward)`.
    Rewards are simulated as Bernoulli(pool.engagement_prob[action]) draws,
    using `reward_rng` (kept separate from any RNG the policy uses
    internally for exploration, so that policy stochasticity and reward
    stochasticity can be seeded independently).
    """
    shown_extremity = np.empty(n_rounds)
    shown_action = np.empty(n_rounds, dtype=int)
    rewards = np.empty(n_rounds)

    for t in range(n_rounds):
        a = policy.select_action()
        r = 1.0 if reward_rng.random() < pool.engagement_prob[a] else 0.0
        policy.update(a, r)
        shown_extremity[t] = pool.extremity[a]
        shown_action[t] = a
        rewards[t] = r

    return SimulationResult(shown_extremity=shown_extremity, shown_action=shown_action, rewards=rewards, pool=pool)
