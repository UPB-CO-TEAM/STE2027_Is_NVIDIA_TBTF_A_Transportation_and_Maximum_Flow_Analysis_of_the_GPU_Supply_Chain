# -*- coding: utf-8 -*-
"""Sensitivity analysis reported in Sects. 5.1 and 5.3 of the paper.

Run `python3 sensitivity.py`. It prints
1. the stress test (SI, halt loss H, absorption) under alternative assumptions: reserves of up to
   10% or 30%, shocks of 50-100% or 0-100%, demand variations of +-20%, and NVIDIA holding 40% or
   60% of the capacity (capacities 400/350/250 and 600/250/150);
2. the transportation problem in scenario S2 with every unit cost changed at random by -1, 0 or +1
   m.u. (1,000 draws, seed 2026, costs kept at least 1): the deficit and the share of draws in
   which the S2 pattern of unmet demand (0, 50, 200, 50, 100) is still optimal.
The model is the one of stress_test.py; only the ranges are parameters here.
"""

import numpy as np
from scipy.optimize import linprog

import stress_test as stx

A0, B0, SUP = stx.A0, stx.B0, stx.SUPPLIERS
COST = np.array([[2, 5, 4, 6, 7], [3, 4, 6, 5, 6], [5, 6, 7, 4, 5]], dtype=float)


def stress(k, n=20000, seed=2026, theta=(0.2, 1.0), smax=0.2, emax=0.1, a0=A0, b0=B0):
    """SI, halt loss H and absorption of supplier k (same draws and order as stress_test.simulate)."""
    a0, b0 = np.asarray(a0, float), np.asarray(b0, float)
    rng = np.random.default_rng(seed + k)
    th = rng.uniform(theta[0], theta[1], n)
    sigma = rng.uniform(0.0, smax, (n, len(a0)))
    eps = rng.uniform(-emax, emax, (n, len(b0)))
    demand = (b0 * (1 + eps)).sum(1)
    a_ref = a0 * (1 + sigma)
    a_fail = a_ref.copy()
    a_fail[:, k] = a0[k] * (1 - th)
    a_halt = a_ref.copy()
    a_halt[:, k] = 0.0
    deficit = lambda a: demand - np.minimum(a.sum(1), demand)
    d_lost = deficit(a_fail) - deficit(a_ref)
    h_lost = deficit(a_halt) - deficit(a_ref)
    cap = a_ref[:, k] - a_fail[:, k]
    absorbed = np.nanmean(np.where(cap > 1e-9, 1 - d_lost / np.where(cap > 1e-9, cap, 1), np.nan))
    return d_lost.mean() / demand.mean(), h_lost.mean() / demand.mean(), absorbed


def transport_lp(C, A, B, fix=None):
    """Minimum cost of the balanced problem with a zero-cost dummy source (optionally fixed dummy shipments)."""
    m, n = C.shape
    Cd = np.vstack([C, np.zeros(n)])
    Ad = np.append(A, B.sum() - A.sum())
    M, N = Cd.shape
    A_eq, b_eq = [], []
    for i in range(M):
        row = np.zeros(M * N)
        row[i * N:(i + 1) * N] = 1
        A_eq.append(row)
        b_eq.append(Ad[i])
    for j in range(N):
        row = np.zeros(M * N)
        row[j::N] = 1
        A_eq.append(row)
        b_eq.append(B[j])
    bounds = [(0, None)] * (M * N)
    if fix is not None:
        for j in range(N):
            bounds[(M - 1) * N + j] = (fix[j], fix[j])
    res = linprog(Cd.ravel(), A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    return res.fun, res.x.reshape(M, N)[-1]


if __name__ == "__main__":
    cases = {
        "baseline (paper)": {},
        "reserves 0-10%": dict(smax=0.1),
        "reserves 0-30%": dict(smax=0.3),
        "shocks 50-100%": dict(theta=(0.5, 1.0)),
        "shocks 0-100%": dict(theta=(0.0, 1.0)),
        "demand +-20%": dict(emax=0.2),
        "capacities 400/350/250": dict(a0=np.array([400.0, 350.0, 250.0])),
        "capacities 600/250/150": dict(a0=np.array([600.0, 250.0, 150.0])),
    }
    print("Stress test: SI / halt loss H / absorption, NVIDIA, AMD, Intel Arc (N = 20,000, seed 2026 + k)")
    for name, kw in cases.items():
        res = [stress(k, **kw) for k in range(3)]
        si = [r[0] for r in res]
        caps = np.asarray(kw.get("a0", A0), float)
        print(
            f"  {name:24s} SI " + " / ".join(f"{100*s:5.1f}%" for s in si)
            + "  H " + " / ".join(f"{100*r[1]:4.1f}%" for r in res)
            + f"  SI ratios {si[0]/si[1]:.2f} {si[0]/si[2]:.2f} (capacity ratios {caps[0]/caps[1]:.2f} {caps[0]/caps[2]:.2f})"
        )
    A2 = np.array([100.0, 300.0, 200.0])
    z, unmet = transport_lp(COST, A2, B0)
    print(f"\nScenario S2: z* = {z:,.0f} m.u., unmet demand by market {unmet.round().tolist()}")
    rng = np.random.default_rng(2026)
    draws, still, totals = 1000, 0, set()
    for _ in range(draws):
        C = np.maximum(COST + rng.integers(-1, 2, COST.shape), 1)
        z_free, u = transport_lp(C, A2, B0)
        z_fixed, _ = transport_lp(C, A2, B0, fix=unmet)
        still += z_fixed <= z_free + 1e-6
        totals.add(round(u.sum()))
    print(f"Costs changed by -1/0/+1 m.u. ({draws} draws): total unmet always {sorted(totals)} p.u.; "
          f"the S2 pattern stays optimal in {still/draws:.1%} of the draws")
