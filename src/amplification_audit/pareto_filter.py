"""
pareto_filter.py
=================

The slate-level extremity-concentration filter from the technical
extension, Section 4.2.

Given a candidate slate ranked by predicted engagement, the filter walks
down the ranking and accepts the first candidate whose admission would not
push the running (rolling-window) fraction of high-outrage impressions
above `eps_max`. If no candidate in the slate satisfies this condition, it
falls back to the highest-engagement candidate regardless of outrage
status, since serving nothing is not an available action for a live feed.

This is deliberately a greedy, myopic filter rather than a globally optimal
constrained-ranking solution (contrast with Singh & Joachims, 2018, or
Celis, Kapoor, Salehi, & Vishnoi, 2019, for optimal offline / regret-bounded
online formulations). It is presented here because its behavior is easy to
reason about and easy to audit: an external party with only logged
impressions, not source code, can recompute the running high-outrage rate
and check it against a platform's disclosed eps_max directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rank_with_extremity_filter(
    slate: np.ndarray,
    predicted_engagement: np.ndarray,
    outrage_score: np.ndarray,
    tau: float,
    eps_max: float,
    running_high: int,
    running_total: int,
) -> tuple[int, bool]:
    """Select one item from `slate` under an extremity-concentration constraint.

    Parameters
    ----------
    slate : np.ndarray of int
        Candidate item indices for this impression.
    predicted_engagement, outrage_score : np.ndarray, shape (n_items,)
        Per-item scores indexed by item id (i.e. index into the full pool,
        not into `slate`).
    tau : float
        Outrage threshold above which an item counts as "high-outrage".
    eps_max : float
        Maximum allowed rolling fraction of high-outrage impressions.
    running_high, running_total : int
        Rolling counters maintained by the caller across impressions.

    Returns
    -------
    (chosen_item, was_high) : tuple[int, bool]
    """
    ranked = slate[np.argsort(-predicted_engagement[slate])]
    for item in ranked:
        is_high = outrage_score[item] > tau
        projected_rate = (running_high + int(is_high)) / (running_total + 1)
        if (not is_high) or (projected_rate <= eps_max):
            return int(item), bool(is_high)
    # No compliant candidate in this slate -- fall back to best-engagement item.
    fallback = ranked[0]
    return int(fallback), bool(outrage_score[fallback] > tau)


@dataclass
class ExtremityFilterPolicy:
    """Stateful wrapper around `rank_with_extremity_filter` for simulation use.

    Tracks running_high / running_total across calls so callers don't have
    to manage the rolling counters themselves.
    """

    predicted_engagement: np.ndarray
    outrage_score: np.ndarray
    tau: float
    eps_max: float
    running_high: int = field(default=0)
    running_total: int = field(default=0)

    def select(self, slate: np.ndarray) -> int:
        chosen, was_high = rank_with_extremity_filter(
            slate,
            self.predicted_engagement,
            self.outrage_score,
            self.tau,
            self.eps_max,
            self.running_high,
            self.running_total,
        )
        self.running_high += int(was_high)
        self.running_total += 1
        return chosen

    @property
    def realized_high_outrage_rate(self) -> float:
        return self.running_high / self.running_total if self.running_total else float("nan")


def sweep_pareto_frontier(
    pool,
    eps_grid: np.ndarray,
    tau: float,
    n_draws: int = 8000,
    slate_size: int = 12,
    rng: np.random.Generator | None = None,
) -> dict:
    """Reproduce Figure 3 (technical extension): sweep eps_max and measure
    the resulting mean engagement and realized high-outrage share.

    Returns a dict with keys 'eps_grid', 'mean_engagement', 'realized_outrage'.
    """
    rng = rng or np.random.default_rng(0)
    mean_engagement = np.empty(len(eps_grid))
    realized_outrage = np.empty(len(eps_grid))

    for j, eps in enumerate(eps_grid):
        policy = ExtremityFilterPolicy(
            predicted_engagement=pool.engagement_prob,
            outrage_score=pool.outrage,
            tau=tau,
            eps_max=eps,
        )
        engagements = []
        for _ in range(n_draws):
            slate = rng.choice(pool.n_items, size=slate_size, replace=False)
            chosen = policy.select(slate)
            engagements.append(pool.engagement_prob[chosen])
        mean_engagement[j] = np.mean(engagements)
        realized_outrage[j] = policy.realized_high_outrage_rate

    return {"eps_grid": eps_grid, "mean_engagement": mean_engagement, "realized_outrage": realized_outrage}
