"""
content_pool.py
================

Generates the synthetic content pools used throughout both papers.

Every item in the pool has:
  - extremity      x   ~ Uniform(0, 1)   -- latent emotional-arousal score
  - engagement     P_E(x)                -- true click/reply/watch probability,
                                             a logistic, increasing function of x
  - quality        Q(x)                  -- expected accuracy/civility,
                                             a roughly decreasing function of x
  - outrage        O(x)                  -- moral-emotional outrage score,
                                             a roughly increasing function of x

The engagement curve is a logistic function chosen to reflect a threshold-like
rise in reaction once emotional intensity crosses a certain point, consistent
with the empirical pattern in Brady, Wills, Jost, Tucker, & Van Bavel (2017)
and Rathje, Van Bavel, & Van der Linden (2021). The quality and outrage curves
are linear-in-expectation with added noise, consistent with the correlation
Meta's internal research found between angry-reaction-heavy content and
misinformation/low-quality civic content (Merrill & Oremus, 2021).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ContentPool:
    """A synthetic pool of ranked content items.

    Attributes
    ----------
    extremity : np.ndarray, shape (n_items,)
        Latent emotional-arousal / extremity score in [0, 1] for each item.
    engagement_prob : np.ndarray, shape (n_items,)
        True probability a user engages (clicks/replies/watches) with the
        item if shown. Monotonically non-decreasing in extremity.
    quality : np.ndarray, shape (n_items,)
        Expected content quality/accuracy/civility in [0, 1].
        Monotonically non-increasing in extremity (in expectation).
    outrage : np.ndarray, shape (n_items,)
        Moral-emotional outrage score in [0, 1].
        Monotonically non-decreasing in extremity (in expectation).
    """

    extremity: np.ndarray
    engagement_prob: np.ndarray
    quality: np.ndarray
    outrage: np.ndarray

    @property
    def n_items(self) -> int:
        return len(self.extremity)

    def summary(self) -> dict:
        return {
            "n_items": self.n_items,
            "mean_extremity": float(self.extremity.mean()),
            "mean_engagement_prob": float(self.engagement_prob.mean()),
            "mean_quality": float(self.quality.mean()),
            "mean_outrage": float(self.outrage.mean()),
        }


def make_pool(
    n_items: int = 60,
    seed: int | np.random.Generator = 0,
    engagement_baseline: float = 0.08,
    engagement_scale: float = 0.55,
    engagement_steepness: float = 8.0,
    engagement_midpoint: float = 0.55,
    quality_intercept: float = 1.0,
    quality_slope: float = -0.75,
    quality_noise_sd: float = 0.05,
    outrage_intercept: float = 0.15,
    outrage_slope: float = 0.80,
    outrage_noise_sd: float = 0.05,
) -> ContentPool:
    """Generate a synthetic content pool.

    Parameters
    ----------
    n_items : int
        Number of distinct content items in the pool.
    seed : int or np.random.Generator
        Seed (or generator) for reproducibility.
    engagement_baseline, engagement_scale, engagement_steepness,
    engagement_midpoint : float
        Parameters of the logistic engagement curve:
            P_E(x) = baseline + scale / (1 + exp(-steepness * (x - midpoint)))
    quality_intercept, quality_slope, quality_noise_sd : float
        Parameters of the (noisy, clipped) linear quality curve:
            Q(x) = clip(intercept + slope * x + N(0, noise_sd), 0, 1)
    outrage_intercept, outrage_slope, outrage_noise_sd : float
        Parameters of the (noisy, clipped) linear outrage curve:
            O(x) = clip(intercept + slope * x + N(0, noise_sd), 0, 1)

    Returns
    -------
    ContentPool
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    extremity = rng.uniform(0, 1, n_items)

    engagement_prob = engagement_baseline + engagement_scale / (
        1 + np.exp(-engagement_steepness * (extremity - engagement_midpoint))
    )

    quality = np.clip(
        quality_intercept + quality_slope * extremity + rng.normal(0, quality_noise_sd, n_items),
        0,
        1,
    )

    outrage = np.clip(
        outrage_intercept + outrage_slope * extremity + rng.normal(0, outrage_noise_sd, n_items),
        0,
        1,
    )

    return ContentPool(extremity=extremity, engagement_prob=engagement_prob, quality=quality, outrage=outrage)
