"""
amplification_audit
====================

Reference implementation accompanying:

  1. Satkynov, I., Abdyrasulova, B., & Kruchenko, I. (2026).
     "Engagement as Objective: How the Mathematics of Recommendation
     Algorithms Systematically Favor Extremity."

  2. Satkynov, I., Abdyrasulova, B., & Kruchenko, I. (2026).
     "Auditing the Objective: A Multi-Objective Bandit Framework and
     Reproducible Audit Protocol for Engagement-Based Recommendation
     Systems." (Technical extension to paper 1.)

This package provides:
  - a synthetic content-pool generator with a configurable
    engagement/quality/outrage correlation structure (content_pool.py)
  - bandit algorithms: epsilon-greedy, UCB1, and a quality-aware
    Thompson Sampling variant with a forced-exploration floor (bandits.py)
  - a Pareto-optimal, slate-level extremity-concentration filter
    (pareto_filter.py)
  - calibration / expected calibration error (ECE) utilities for
    subgroup-disaggregated audits (calibration.py)
  - shared, colorblind-safe plotting style helpers (plotting.py)

Every figure in both papers can be reproduced by running the scripts in
`scripts/`. See the top-level README for details.
"""

from .content_pool import ContentPool, make_pool
from .bandits import EpsilonGreedyBandit, UCB1Bandit, QualityAwareThompsonSampling
from .pareto_filter import rank_with_extremity_filter, ExtremityFilterPolicy
from .calibration import expected_calibration_error, reliability_curve

__all__ = [
    "ContentPool",
    "make_pool",
    "EpsilonGreedyBandit",
    "UCB1Bandit",
    "QualityAwareThompsonSampling",
    "rank_with_extremity_filter",
    "ExtremityFilterPolicy",
    "expected_calibration_error",
    "reliability_curve",
]

__version__ = "1.0.0"
