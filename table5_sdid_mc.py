"""
Table 5 -- SDID treatment-effect RMSE: Monte Carlo comparison of donor-weight
estimators (Ridge, IR, simplex-constrained Ridge/IR, LASSO, Elastic Net), all
tuned by five-fold expanding rolling cross-validation on the treated unit's
pre-treatment series.

Designs (N0, T_pre, sigma_eps, rho_donor), each with tau0 = 5:
    Baseline (30, 40, 1.5, 0.7), High noise (15, 30, 2.5, 0.85),
    Many donors (50, 20, 1.5, 0.9);
plus a design calibrated to the Proposition 99 donor panel (tau0 = 15).

DGP: Y_it = delta_i + gamma_t + mu_i' f_t + tau D_it + eps_it with K = 3 AR(1)
factors, T_post = 10, donor loadings AR(1) across donors with correlation
rho_donor, and treated loadings outside the donors' convex hull. The paper
specifies the design only at this level; remaining constants are ours (see
`stylized_panel`), so expect the same qualitative pattern rather than the
paper's exact RMSEs.

Usage:  python table5_sdid_mc.py [--reps 500] [--workers 8] [--prop99 california_prop99.csv]
                                 [--constrained projection|proximal]
"""
import argparse
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from sdid_common import METHODS, unit_weights, time_weights, sdid_tau

T_POST, K = 10, 3
DESIGNS = {"Baseline": (30, 40, 1.5, 0.7),
           "High noise": (15, 30, 2.5, 0.85),
           "Many donors": (50, 20, 1.5, 0.9)}


def ar1(n, phi, sd, rng, x0=None):
    x = np.empty(n)
    x[0] = rng.normal(0, sd / np.sqrt(1 - phi**2)) if x0 is None else x0
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return x


def stylized_panel(N0, T_pre, sigma, rho, tau0, rng):
    """Returns (Y, T_pre): Y is (N0+1) x T, row 0 is the treated unit."""
    T = T_pre + T_POST
    f = np.column_stack([ar1(T, 0.8, 1.0, rng) for _ in range(K)])           # T x K
    mu = np.column_stack([ar1(N0, rho, np.sqrt(1 - rho**2), rng) for _ in range(K)])
    # treated loadings: convex combination of five donors plus a component
    # that the donors cannot reproduce exactly (partially outside their span)
    pick = rng.choice(N0, 5, replace=False)
    mu_tr = rng.dirichlet(np.ones(5)) @ mu[pick] + 0.3 * rng.standard_normal(K)
    delta = rng.normal(0, 2, N0 + 1)
    gamma = np.cumsum(rng.normal(0, 1, T))
    L = np.vstack([mu_tr, mu])
    Y = delta[:, None] + gamma[None, :] + L @ f.T + sigma * rng.standard_normal((N0 + 1, T))
    Y[0, T_pre:] += tau0
    return Y, T_pre


def load_prop99(path):
    import pandas as pd
    d = pd.read_csv(path, sep=None, engine="python")
    W = d.pivot(index="State", columns="Year", values="PacksPerCapita")
    years = W.columns.to_numpy()
    T_pre = int(np.sum(years <= 1988))
    ca = W.loc["California"].to_numpy(float)
    don = W.drop(index="California")
    return ca, don.to_numpy(float), list(don.index), years, T_pre


def calibrate_prop99(path):
    """Fit a K=3 interactive fixed-effects model to the donor panel."""
    ca, Yd, _, years, T_pre = load_prop99(path)
    N0, T = Yd.shape
    grand = Yd.mean()
    delta = Yd.mean(1) - grand
    gamma = Yd.mean(0) - grand
    E = Yd - grand - delta[:, None] - gamma[None, :]
    U, s, Vt = np.linalg.svd(E, full_matrices=False)
    mu = U[:, :K] * s[:K] / np.sqrt(T)
    f = Vt[:K].T * np.sqrt(T)
    sigma = np.std(E - mu @ f.T, ddof=0) * np.sqrt(N0 * T / ((N0 - K) * (T - K)))
    phi, sd = [], []
    for k in range(K):
        x0, x1 = f[:-1, k], f[1:, k]
        p = float(x0 @ x1 / (x0 @ x0))
        phi.append(p)
        sd.append(np.std(x1 - p * x0))
    # California: delta and loadings from its pre-period residual
    rca = ca[:T_pre] - grand - gamma[:T_pre]
    dca = rca.mean()
    mu_ca = np.linalg.lstsq(f[:T_pre] - f[:T_pre].mean(0), rca - dca, rcond=None)[0]
    return dict(N0=N0, T_pre=T_pre, T_post=T - T_pre, mu=mu, mu_ca=mu_ca, delta=delta,
                d_ca=dca, grand=grand, g_sd=np.std(np.diff(gamma)), phi=phi, f_sd=sd,
                sigma=sigma)


def calibrated_panel(c, tau0, rng):
    T = c["T_pre"] + c["T_post"]
    f = np.column_stack([ar1(T, c["phi"][k], c["f_sd"][k], rng) for k in range(K)])
    gamma = np.cumsum(rng.normal(0, c["g_sd"], T))
    L = np.vstack([c["mu_ca"], c["mu"]])
    delta = np.r_[c["d_ca"], c["delta"]]
    Y = c["grand"] + delta[:, None] + gamma[None, :] + L @ f.T
    Y += c["sigma"] * rng.standard_normal(Y.shape)
    Y[0, c["T_pre"]:] += tau0
    return Y, c["T_pre"]


MODE = "projection"


def estimate_all(Y, T_pre):
    y_pre, y_post = Y[0, :T_pre], Y[0, T_pre:]
    D_pre, D_post = Y[1:, :T_pre], Y[1:, T_pre:]
    lam = time_weights(D_pre, D_post)
    out = {}
    for m in METHODS:
        w, _, eta = unit_weights(m, D_pre.T, y_pre, mode=MODE,
                                 zetas_c=None if MODE == "projection" else np.logspace(-3, 6, 20))
        out[m] = (sdid_tau(w, lam, y_pre, y_post, D_pre, D_post), eta)
    return out


def one_rep(args):
    global MODE
    design, seed, calib, MODE = args
    rng = np.random.default_rng(seed)
    if design == "Prop. 99":
        Y, T_pre = calibrated_panel(calib, 15.0, rng)
        tau0 = 15.0
    else:
        N0, T_pre, sig, rho = DESIGNS[design]
        Y, T_pre = stylized_panel(N0, T_pre, sig, rho, 5.0, rng)
        tau0 = 5.0
    est = estimate_all(Y, T_pre)
    return {m: (tau - tau0, eta) for m, (tau, eta) in est.items()}


def main(reps, workers, prop99, seed=0, mode="projection"):
    designs = list(DESIGNS)
    calib = None
    if prop99:
        calib = calibrate_prop99(prop99)
        print(f"Prop 99 calibration: sigma_eps = {calib['sigma']:.2f}, "
              f"factor AR(1) = {np.round(calib['phi'], 2)}")
        designs.append("Prop. 99")
    res = {}
    with Pool(workers) as pool:
        for d in designs:
            jobs = [(d, seed + 1000 * i, calib, mode) for i in range(reps)]
            print(f"Starting {d}: {reps} replications", flush=True)
            res[d] = []
            for i, result in enumerate(pool.imap(one_rep, jobs), 1):
                res[d].append(result)
                if i % 25 == 0 or i == reps:
                    print(f"{d}: {i}/{reps}", flush=True)
    print(f"\nTable 5: SDID treatment-effect RMSE, {reps} replications per design")
    print(f"{'Method':<13}" + "".join(f"{d:>14}" for d in designs))
    for m in METHODS:
        row = f"{m:<13}"
        for d in designs:
            e = np.array([r[m][0] for r in res[d]])
            star = ""
            if m == "IR":
                er = np.array([r["Ridge"][0] for r in res[d]])
                p = wilcoxon(e**2, er**2).pvalue
                better = np.mean(e**2) < np.mean(er**2)
                star = "***" if (better and p < 1e-3) else "**" if (better and p < 1e-2) else \
                       "*" if (better and p < 0.1) else ""
            row += f"{np.sqrt(np.mean(e**2)):>11.3f}{star:<3}"
        print(row)
    print("\nBias:")
    for m in METHODS:
        print(f"{m:<13}" + "".join(f"{np.mean([r[m][0] for r in res[d]]):>14.3f}" for d in designs))
    print("\nShare of replications with eta_hat > 1 (IR) / median eta_hat (C-IR):")
    for d in designs:
        eta_ir = np.array([r["IR"][1] for r in res[d]])
        eta_c = np.array([r["C-IR"][1] for r in res[d]])
        print(f"  {d:<12} IR: {np.mean(eta_ir > 1):.0%}   C-IR median: {np.median(eta_c):.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prop99", default=None, help="california_prop99.csv (synthdid repo)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--constrained", choices=["projection", "proximal"], default="projection",
                    help="simplex projection of IR weights (paper, fast) or "
                         "simplex-constrained proximal ridge steps (slow)")
    a = ap.parse_args()
    main(a.reps, a.workers, a.prop99, a.seed, a.constrained)
