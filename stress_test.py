# -*- coding: utf-8 -*-
"""Stress test for the GPU supply chain (Sect. 3.3 and Eq. (3) in the paper).

The test is conditional on the shock, as in bank stress tests: it asks what happens IF supplier k
is hit, not how often this happens. For each supplier k we draw N random scenarios:
    theta   ~ U(0.2, 1.0)   share of k's capacity that is lost (from a serious disruption to a halt)
    sigma_i ~ U(0.0, 0.2)   reserve capacity each supplier can activate in a crisis
    eps_j   ~ U(-0.1, 0.1)  demand variation of market j
The failing supplier loses its reserve as well. The deficit of a scenario is total demand minus
the maximum flow of the capacity model; with uncapacitated supplier-market routes the maximum flow
equals min(total supply, total demand). With CUDA lock-in, a share of every market's demand can
only be served by NVIDIA. The loss caused by the failure is measured against the same scenario
without it.

Run `python3 stress_test.py` to reproduce the numbers of the paper (seed 2026, N = 20,000).
"""

import numpy as np

SUPPLIERS = ["NVIDIA", "AMD", "Intel Arc"]
A0 = np.array([500.0, 300.0, 200.0])  # capacities, scenario S1
B0 = np.array([300.0, 150.0, 200.0, 250.0, 100.0])  # demand: USA, Germany, Japan, China, Romania
THETA = (0.2, 1.0)  # range of the share of capacity lost by the failing supplier

# bands of the share of demand lost, used in Fig. 3 of the paper
BAND_EDGES = (0.10, 0.20, 0.30)
BAND_LABELS = ("no loss", "0-10%", "10-20%", "20-30%", "over 30%")


def deficit(a, demand, lock=0.0):
    """Unmet demand = total demand - maximum flow (NVIDIA is supplier 0).

    With lock > 0, a share `lock` of every market's demand can only be served by NVIDIA (CUDA lock-in)."""
    locked, flexible = lock * demand, (1 - lock) * demand
    served_locked = np.minimum(locked, a[..., 0])
    served = served_locked + np.minimum(flexible, a[..., 1:].sum(-1) + a[..., 0] - served_locked)
    return demand - served


def simulate(k, n=20000, seed=2026, theta_range=THETA, lockin=False, a0=A0, b0=B0):
    """Per-scenario results when supplier k is hit."""
    a0, b0 = np.asarray(a0, float), np.asarray(b0, float)
    rng = np.random.default_rng(seed + k)
    theta = rng.uniform(theta_range[0], theta_range[1], n)
    sigma = rng.uniform(0.0, 0.2, (n, len(a0)))
    eps = rng.uniform(-0.1, 0.1, (n, len(b0)))
    lock = rng.uniform(0.1, 0.5, n) if lockin else np.zeros(n)
    demand = (b0 * (1 + eps)).sum(1)
    a_ref = a0 * (1 + sigma)
    a_fail = a_ref.copy()
    a_fail[:, k] = a0[k] * (1 - theta)
    d_lost = deficit(a_fail, demand, lock) - deficit(a_ref, demand, lock)
    cap_lost = a_ref[:, k] - a_fail[:, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        absorbed = np.where(cap_lost > 1e-9, 1 - d_lost / cap_lost, np.nan)
    return {
        "theta": theta,
        "share": d_lost / demand,
        "d_lost": d_lost,
        "demand": demand,
        "cap_lost": cap_lost,
        "absorbed": absorbed,
    }


def bands(share):
    """Share of scenarios in each band of demand lost (no loss, 0-10, 10-20, 20-30, over 30%)."""
    share = np.asarray(share)
    none = share <= 1e-9
    out = [none.mean()]
    lo = 0.0
    for hi in BAND_EDGES:
        out.append(((share > lo) & (share <= hi) & ~none).mean())
        lo = hi
    out.append((share > BAND_EDGES[-1]).mean())
    return np.array(out)


def stress_test(k, n=20000, seed=2026, theta_range=THETA, lockin=False, a0=A0, b0=B0):
    """Summary indicators for supplier k: systemic importance, tail shares, absorption."""
    r = simulate(k, n, seed, theta_range, lockin, a0, b0)
    share = r["share"]
    return {
        "SI": r["d_lost"].mean() / r["demand"].mean(),  # expected share of demand lost when k is hit
        "median": float(np.median(share)),
        "p95": float(np.percentile(share, 95)),
        "P(no loss)": float((share <= 1e-9).mean()),
        "P(share>20%)": float((share > 0.2).mean()),
        "P(share>30%)": float((share > 0.3).mean()),
        "absorbed": float(np.nanmean(r["absorbed"])),
        "bands": bands(share),
    }


if __name__ == "__main__":
    for lockin in (False, True):
        print("CUDA lock-in 10-50%" if lockin else "No lock-in")
        for k, name in enumerate(SUPPLIERS):
            r = stress_test(k, lockin=lockin)
            print(
                f"  {name:9s} SI {100*r['SI']:5.1f}%  median {100*r['median']:5.1f}%  "
                f"p95 {100*r['p95']:5.1f}%  P(>20%) {100*r['P(share>20%)']:5.1f}%  "
                f"P(>30%) {100*r['P(share>30%)']:5.1f}%  absorbed {100*r['absorbed']:5.1f}%"
            )
            if not lockin:
                h = stress_test(k, theta_range=(1.0, 1.0))
                print(f"            halt loss H {100*h['SI']:5.1f}%")
                print("            bands " + "  ".join(f"{l} {100*v:4.1f}%" for l, v in zip(BAND_LABELS, r["bands"])))
    a_cal = np.array([880.0, 120.0, 0.0]) * np.array([0.2, 1.0, 1.0])
    print(
        f"Calibrated S2: supply {a_cal.sum():.0f}, unmet {1000 - a_cal.sum():.0f} "
        f"({100 * (1 - a_cal.sum() / 1000):.1f}%)"
    )
