"""
Table 7 -- California Proposition 99: treatment-effect estimates and
donor-bootstrap standard errors for Ridge, IR, C-Ridge and C-IR donor weights.

Data: per-capita cigarette sales, 39 states, 1970-2000 (california_prop99.csv
from the synthdid repository, https://github.com/synth-inference/synthdid).
38 donors, 19 pre-treatment years (1970-1988), 12 post-treatment years.

Weights: IR / ridge donor weights (eq. 26) shrunk toward uniform weights, no
intercept (synthetic-control style), with (zeta, eta) chosen by five-fold
expanding rolling CV on California's pre-period; C- variants are projected
onto the simplex. tau_hat is the average post-treatment gap
(California - synthetic). Standard errors: B donor-bootstrap replications
(donors resampled with replacement, tuning repeated). Placebo: each donor in
turn treated as if it were California, using the other 37 donors.

Constrained weights: --constrained projection (default) projects the
unconstrained IR weights onto the simplex, as written in Sec. 5.4.1;
--constrained proximal instead takes eta simplex-constrained ridge steps
(much slower; a 20-point zeta grid is used and --boot should be small).

Usage:  python table7_prop99.py --data california_prop99.csv [--boot 500]
                                [--constrained projection|proximal]
"""
import argparse

import numpy as np

from sdid_common import unit_weights
from table5_sdid_mc import load_prop99

METHODS = ("Ridge", "IR", "C-Ridge", "C-IR")


MODE = "projection"
ZETAS_C = None


def fit_gap(method, y, D, T_pre):
    """Returns (zeta, eta, pre-RMSPE, tau_hat)."""
    w, zeta, eta = unit_weights(method, D[:, :T_pre].T, y[:T_pre], intercept=False,
                                mode=MODE, zetas_c=ZETAS_C)
    gap = y - w @ D
    return zeta, eta, np.sqrt(np.mean(gap[:T_pre] ** 2)), gap[T_pre:].mean()


def main(path, boot=500, seed=0):
    ca, D, states, years, T_pre = load_prop99(path)
    print(f"{D.shape[0]} donors, {T_pre} pre-treatment years, "
          f"{len(years) - T_pre} post-treatment years")
    rng = np.random.default_rng(seed)
    rows = {}
    for m in METHODS:
        zeta, eta, rmspe, tau = fit_gap(m, ca, D, T_pre)
        bs = [fit_gap(m, ca, D[rng.integers(0, D.shape[0], D.shape[0])], T_pre)[3]
              for _ in range(boot)]
        placebo = []
        for j in range(D.shape[0]):
            others = np.delete(D, j, axis=0)
            placebo.append(fit_gap(m, D[j], others, T_pre)[3])
        rank = 1 + np.sum(np.abs(placebo) > abs(tau))
        rows[m] = (zeta, eta, rmspe, tau, np.std(bs, ddof=1), rank, len(placebo) + 1)

    print(f"\nTable 7: Proposition 99, {boot} donor-bootstrap replications")
    print(f"{'Method':<9}{'zeta':>10}{'eta':>5}{'Pre-RMSPE':>11}{'tau':>9}{'SE':>7}"
          f"{'Placebo rank':>14}{'Perm p':>8}")
    for m, (zeta, eta, rmspe, tau, se, rank, n) in rows.items():
        print(f"{m:<9}{zeta:>10.4g}{eta:>5d}{rmspe:>11.2f}{tau:>9.2f}{se:>7.2f}"
              f"{f'{rank}/{n}':>14}{rank / n:>8.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--constrained", choices=["projection", "proximal"], default="projection")
    a = ap.parse_args()
    MODE = a.constrained
    if MODE == "proximal":
        ZETAS_C = np.logspace(-3, 6, 20)
    main(a.data, a.boot, a.seed)
