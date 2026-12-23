# Spectral Regularization Beyond Ridge Regression

Kathryn Vasilaky and Walter Vasilaky (2026)

## Overview

This repository contains the Python replication code and supplementary material for *Spectral Regularization Beyond Ridge Regression*.

**Paper:** https://arxiv.org/abs/2611.30440

Inclusive Ridge (IR) generalizes classical ridge regression to a continuous two-parameter family of spectral regularization estimators, separating the regularization scale from the filter-shape order.

The paper develops exact finite-sample risk comparisons, a geometric characterization of the exceptional set for first-order risk improvement, critical scaling theory, and feasible data-dependent tuning procedures.

## Supplementary Material

[Supplementary Material (PDF)](Supplementary_Material.pdf)

The supplement provides expanded mathematical proofs, technical derivations, experimental specifications, tuning procedures, and simulation designs accompanying the revised manuscript.

## Replication Files

| File | Description |
|---|---|
| `ir_solver.py` | Inclusive Ridge computational routines |
| `sdid_common.py` | Shared SDID estimation routines |
| `table1_phillips.py` | Phillips inverse problem |
| `table2_tomography.py` | Tomographic reconstruction |
| `tables3_4_ames.py` | Ames housing and semi-synthetic experiments |
| `table5_sdid_mc.py` | SDID Monte Carlo experiments |
| `table6_exterior.py` | Extrapolation beyond the donor convex hull |

## Requirements

Python 3.9 or later.

Install the required packages using:

```bash
pip install -r requirements.txt
```

## Data

- **Ames Housing:** `train.csv`, available from the Kaggle House Prices competition.
- **California Proposition 99:** `california_prop99.csv`, available from the `synthdid` replication resources.

The Phillips and tomography experiments use computationally generated test problems.

## Running the Experiments

### Table 1: Phillips inverse problem

```bash
python table1_phillips.py
```

### Table 2: Tomographic reconstruction

```bash
python table2_tomography.py
```

### Tables 3 and 4: Ames housing

```bash
python tables3_4_ames.py --data train.csv --table 3
python tables3_4_ames.py --data train.csv --table 4 --draws 200
```

### Table 5: Synthetic difference-in-differences

```bash
python table5_sdid_mc.py --reps 500 --workers 4 --prop99 california_prop99.csv
```

### Table 6: Exterior convex-hull designs

```bash
python table6_exterior.py --reps 300
```

## Reproducibility

The numerical experiments examine both oracle-tuned and feasibly tuned spectral regularization. Detailed simulation settings, comparator tuning procedures, noise estimation methods, and experimental designs are documented in the manuscript and supplementary material.

## Citation

```bibtex
@article{vasilaky2026spectral,
  title={Spectral Regularization Beyond Ridge Regression},
  author={Vasilaky, Kathryn and Vasilaky, Walter},
  journal={arXiv preprint arXiv:2611.30440},
  year={2026}
}
```
