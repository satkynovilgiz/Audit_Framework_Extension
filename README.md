# Auditing Algorithmic Amplification

Reference implementation and reproduction code for two companion papers on
why engagement-maximizing recommendation systems amplify extreme content,
and how to formally bound and audit that behavior:

1. **"Engagement as Objective: How the Mathematics of Recommendation
   Algorithms Systematically Favor Extremity"**
2. **"Auditing the Objective: A Multi-Objective Bandit Framework and
   Reproducible Audit Protocol for Engagement-Based Recommendation
   Systems"** (technical extension to paper 1)

Ilgiz Satkynov, Bayan Abdyrasulova, Ivan Kruchenko — 2026

---

## What's in here

- **A synthetic content-pool model** (`content_pool.py`) with a configurable
  engagement / quality / outrage correlation structure, used throughout
  both papers.
- **Three bandit algorithms** (`bandits.py`): epsilon-greedy, standard
  UCB1, and a quality-aware Thompson Sampling variant with an explicit
  forced-exploration floor.
- **A Pareto-optimal, slate-level ranking filter** (`pareto_filter.py`)
  that bounds extremity-concentration by construction, auditable purely
  from logged impressions.
- **Calibration / ECE utilities** (`calibration.py`) for subgroup-
  disaggregated audits (checklist item D1).
- **Six scripts** that reproduce every simulation figure in both papers,
  each runnable standalone with `--help` for parameters.
- **The 22-item, 5-domain audit checklist** as structured, machine-readable
  YAML (`audit/checklist.yaml`), plus a scorer (`scripts/score_checklist.py`)
  that turns one or more filled-in checklists into the domain-level
  scorecard visualization from the paper.
- **16 unit tests** covering the content model, all three bandits, the
  filter, and the calibration utilities.

## Installation

```bash
git clone https://github.com/<your-username>/recsys-amplification-audit.git
cd recsys-amplification-audit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # installs the amplification_audit package for import
```

Requires Python 3.10+. Only dependencies are `numpy` and `matplotlib`
(`pyyaml` is additionally needed for `score_checklist.py`).

## Quickstart

Reproduce every figure in both papers with one command:

```bash
python scripts/run_all.py
```

Outputs land in `figures/`. Each script also prints the underlying summary
statistics reported in the papers' text (e.g. mean extremity, ECE, relative
regret increase) so you can sanity-check numbers without opening the images.

Run any individual figure with custom parameters, e.g. more seeds for
tighter confidence bands:

```bash
python scripts/fig_pareto_frontier.py --n-items 200 --n-seeds 16
python scripts/fig_exploration_comparison.py --n-rounds 10000 --n-seeds 10
```

## Using the package directly

```python
from amplification_audit import make_pool, UCB1Bandit, QualityAwareThompsonSampling
from amplification_audit.bandits import run_bandit_simulation

pool = make_pool(n_items=60, seed=0)

policy = QualityAwareThompsonSampling(
    n_items=60, quality=pool.quality, outrage=pool.outrage,
    lam_q=0.32, lam_o=0.55, rho_min=0.05,
)
result = run_bandit_simulation(policy, pool, n_rounds=6000, reward_rng=None)

print("Mean extremity shown:", result.shown_extremity.mean())
print("Pool mean extremity:", pool.extremity.mean())
```

## Running the audit checklist on a real platform

1. Copy `audit/checklist.yaml` to e.g. `audit/my_platform_audit.yaml`.
2. For each of the 22 items, fill in `status` with one of
   `verified_satisfied`, `verified_unsatisfied`, or `unable_to_verify`,
   based on what you were able to confirm from public disclosure, requested
   data, or logged impressions (see the paper's Section 6.3 for what each
   item requires).
3. Score it:

```bash
python scripts/score_checklist.py audit/my_platform_audit.yaml --labels "My Platform" \
    --out figures/my_platform_scorecard.png
```

To compare multiple platforms side-by-side, pass multiple filled-in YAML
files in one call — this reproduces the Figure 9 scorecard format exactly,
but computed from real audit data instead of the paper's illustrative
placeholder scores.

## Reproducing the papers' reported numbers

Every simulation that compares two algorithms is run across multiple
random seeds and reported as mean ± 1 SD, following the robustness checks
described in the technical extension, Section 5.6. Default seed counts
match the paper (8 seeds for the Pareto frontier, 6 each for the
exploration/regret comparisons); increase `--n-seeds` for tighter bands at
the cost of runtime. Expect the following approximate results with default
parameters:

| Quantity | Reported in paper |
|---|---|
| Fraction of impressions to top-extremity-quartile content (unconstrained bandit) | ~87% (pool share: 25%) |
| UCB1 final mean extremity / pool mean | ~1.36–1.55x |
| Quality-aware TS relative engagement-regret increase vs. UCB1 | ~54–68% |
| Quality-aware TS relative outrage-exposure decrease vs. UCB1 | ~19–21% |
| Minority-subgroup ECE / majority-subgroup ECE (calibration audit example) | ~7.7x |

Exact figures vary slightly run-to-run and with seed count; see each
script's printed output for the numbers behind any given run.

## Repository structure

```
.
├── src/amplification_audit/
│   ├── content_pool.py      # synthetic content pool generator
│   ├── bandits.py            # epsilon-greedy, UCB1, quality-aware Thompson Sampling
│   ├── pareto_filter.py      # slate-level extremity-concentration filter
│   ├── calibration.py        # ECE / reliability-curve utilities
│   └── plotting.py           # shared, colorblind-safe matplotlib style
├── scripts/
│   ├── fig_engagement_quality_curve.py
│   ├── fig_bandit_convergence.py
│   ├── fig_pareto_frontier.py
│   ├── fig_exploration_comparison.py
│   ├── fig_regret_decomposition.py
│   ├── fig_calibration_audit.py
│   ├── score_checklist.py
│   └── run_all.py
├── audit/
│   └── checklist.yaml        # the 22-item, 5-domain audit checklist
├── tests/                    # pytest suite (16 tests)
└── figures/                  # generated output (gitignored)
```

## Citation

If you use this code, please cite both papers (see `CITATION.cff`).

## License

MIT — see `LICENSE`.

## Limitations (read before citing numbers as evidence about any real platform)

This is a **simulation-based methodology paper**, not an empirical audit of
any named platform. The content pool in `content_pool.py` is synthetic; the
engagement/quality/outrage correlation structure is *motivated* by the
empirical literature cited in both papers (Brady et al. 2017; Rathje et al.
2021; Merrill & Oremus 2021; Huszár et al. 2021) but is not fit to any
platform's real data. The audit checklist and scorer are tools for
conducting a real audit, not a substitute for one — running
`score_checklist.py` on a template with all items `unable_to_verify` will
correctly report 0% everywhere, which is the expected behavior for an
unaudited platform, not a claim about that platform's actual practices.
