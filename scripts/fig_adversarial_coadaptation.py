"""
fig_adversarial_coadaptation.py
================================

Simulates Section 7.3 of the technical extension:
Adversarial co-adaptation where content producers iteratively shift outrage features
to route under a fixed threshold (tau) versus a randomized threshold regime.
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt
from amplification_audit import make_pool
from amplification_audit.pareto_filter import ExtremityFilterPolicy
from amplification_audit.plotting import apply_paper_style, COLOR_BLUE, COLOR_ORANGE


def simulate_producer_adaptation(
    n_epochs: int = 50,
    n_impressions_per_epoch: int = 200,
    fixed_tau: float = 0.65,
    random_tau_sd: float = 0.10,
    learning_rate: float = 0.03,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    pool_fixed = make_pool(n_items=60, seed=rng)
    pool_random = make_pool(n_items=60, seed=rng)

    producer_outrage_fixed = np.copy(pool_fixed.outrage)
    producer_outrage_random = np.copy(pool_random.outrage)

    history_fixed = []
    history_random = []

    for epoch in range(n_epochs):
        # 1. Fixed threshold regime
        policy_fixed = ExtremityFilterPolicy(
            predicted_engagement=pool_fixed.engagement_prob,
            outrage_score=producer_outrage_fixed,
            tau=fixed_tau,
            eps_max=0.20,
        )
        for _ in range(n_impressions_per_epoch):
            slate = rng.choice(pool_fixed.n_items, size=10, replace=False)
            policy_fixed.select(slate)
        
        # Producers adapt: adjust outrage based on penalty/reward
        gradient_fixed = np.where(producer_outrage_fixed > fixed_tau, -learning_rate, learning_rate * 0.5)
        producer_outrage_fixed = np.clip(producer_outrage_fixed + gradient_fixed, 0.0, 1.0)
        history_fixed.append(float(np.mean(producer_outrage_fixed)))

        # 2. Randomized threshold regime
        sampled_tau = float(np.clip(rng.normal(fixed_tau, random_tau_sd), 0.3, 0.9))
        policy_random = ExtremityFilterPolicy(
            predicted_engagement=pool_random.engagement_prob,
            outrage_score=producer_outrage_random,
            tau=sampled_tau,
            eps_max=0.20,
        )
        for _ in range(n_impressions_per_epoch):
            slate = rng.choice(pool_random.n_items, size=10, replace=False)
            policy_random.select(slate)

        gradient_random = np.where(producer_outrage_random > sampled_tau, -learning_rate, learning_rate * 0.2)
        producer_outrage_random = np.clip(producer_outrage_random + gradient_random, 0.0, 1.0)
        history_random.append(float(np.mean(producer_outrage_random)))

    return {
        "epochs": np.arange(1, n_epochs + 1),
        "history_fixed": np.array(history_fixed),
        "history_random": np.array(history_random),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", type=str, default="figures/fig_adversarial_adaptation.png")
    args = parser.parse_args()

    apply_paper_style()
    results = simulate_producer_adaptation(n_epochs=args.epochs)

    plt.figure(figsize=(8, 4.5))
    plt.plot(results["epochs"], results["history_fixed"], label=r"Fixed Threshold (Deterministic $\tau$)", color=COLOR_BLUE, linewidth=2)
    plt.plot(results["epochs"], results["history_random"], label=r"Randomized Threshold $\tau \sim \mathcal{N}(\mu, \sigma^2)$", color=COLOR_ORANGE, linewidth=2)
    plt.axhline(0.65, color="black", linestyle="--", alpha=0.7, label=r"Target Bound $\tau=0.65$")
    plt.xlabel("Producer Adaptation Epochs")
    plt.ylabel("Mean Producer Outrage Score")
    plt.title("Adversarial Content Co-Adaptation Under Fixed vs. Randomized Filtering")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"Saved adversarial adaptation figure to {args.out}")


if __name__ == "__main__":
    main()
