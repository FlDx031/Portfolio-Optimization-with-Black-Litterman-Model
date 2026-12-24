"""Numerical cross-check using the cached historical inputs.

Run from the root with python -m tests.verify_historical after the notebook.
This uses the same data but independent ridge and optimizer algebra.
"""

from itertools import combinations
import numpy as np
import pandas as pd
from src.data import load_prices, load_macro_features
from src.backtest import run_backtest


def main():
    assets = ["SPY", "EFA", "EEM", "IEF", "GLD"]
    p = load_prices(assets, "2010-01-01", "2026-01-15")
    groups = list(p.groupby(p.index.to_period("M")))
    signals = pd.DatetimeIndex([a[1].index[-1] for a in groups[:-1]])
    execs = pd.DatetimeIndex([a[1].index[0] for a in groups[1:]])
    macro = load_macro_features(
        signals[:-1][signals[:-1] >= pd.Timestamp("2010-11-01")]
    )
    result = run_backtest(p, assets, macro=macro)
    ep = p.loc[execs, assets].to_numpy()
    r = ep[1:] / ep[:-1] - 1
    mp = p.loc[signals, assets].to_numpy()
    m = np.full(mp.shape, np.nan)
    for i in range(12, len(mp)):
        m[i] = mp[i - 1] / mp[i - 12] - 1
    x1 = m[:-1]
    x2 = np.column_stack([x1, macro.reindex(signals[:-1]).to_numpy()])
    rf = 1.02 ** (1 / 12) - 1

    def fit(x, y, z):
        means = x.mean(0)
        scales = x.std(0)
        scales[scales <= 1e-12] = 1
        design = np.column_stack([np.ones(len(x)), (x - means) / scales])
        penalty = np.column_stack([np.zeros(x.shape[1]), np.eye(x.shape[1])])
        beta = np.linalg.lstsq(
            np.vstack([design, penalty]),
            np.vstack([y, np.zeros((x.shape[1], y.shape[1]))]),
            rcond=None,
        )[0]
        return np.r_[1, (z - means) / scales] @ beta

    def solve_active(mu, cov):
        best = None
        best_score = -np.inf
        n = len(mu)
        for k in range(1, n + 1):
            for inds in combinations(range(n), k):
                ii = list(inds)
                Sigma = 3 * cov[np.ix_(ii, ii)]
                ones = np.ones(k)
                a = np.linalg.solve(Sigma, mu[ii])
                b = np.linalg.solve(Sigma, ones)
                weight = a - b * ((a.sum() - 1) / b.sum())
                if weight.min() < -1e-9:
                    continue
                w = np.zeros(n)
                w[ii] = weight
                score = w @ mu - 1.5 * w @ cov @ w
                if score > best_score:
                    best = w
                    best_score = score
        return best

    for name, x in [("BL Ridge Momentum", x1), ("BL Ridge Momentum + Macro", x2)]:
        current = np.zeros(len(assets))
        max_weight_error = 0.0
        max_return_error = 0.0
        max_utility_gap = 0.0
        for j, row in result["timeline"].iterrows():
            i = signals.get_loc(row.signal)
            known = [
                k
                for k in range(i)
                if execs[k + 1] <= signals[i] and np.isfinite(x2[k]).all()
            ][-60:]
            assert len(known) >= 37
            errors = []
            for k in known[-12:]:
                available = [
                    h
                    for h in known
                    if signals[h] < signals[k] and execs[h + 1] <= signals[k]
                ]
                assert len(available) >= 24
                errors.append(r[k] - fit(x[available], r[available], x[k]))
            omega = np.diag(np.maximum(np.mean(np.square(errors), axis=0), 1e-8))
            q = fit(x[known], r[known], x[i]) - rf
            hist = mp[1 : i + 1] / mp[:i] - 1
            hist = hist[-36:]
            cs = np.cov(hist.T)
            cov = 0.8 * cs + 0.2 * np.diag(np.diag(cs)) + np.eye(len(assets)) * 1e-10
            prior = 3 * cov @ np.ones(len(assets)) / len(assets)
            A = 0.05 * cov
            gain = A @ np.linalg.inv(A + omega)
            mu = prior + gain @ (q - prior)
            posterior = cov + A - gain @ A
            w = solve_active(mu, posterior)
            actual = result["weights"].loc[(name, row.execution)].to_numpy()
            max_weight_error = max(max_weight_error, float(np.max(np.abs(actual - w))))
            utility = lambda z: z @ mu - 1.5 * z @ posterior @ z
            max_utility_gap = max(max_utility_gap, abs(utility(actual) - utility(w)))
            gross = actual @ r[i]
            cost = 0.001 * sum(abs(actual - current))
            net = (1 - cost) * (1 + gross) - 1
            max_return_error = max(
                max_return_error, abs(net - result["returns"].loc[row.exit, name])
            )
            current = actual * (1 + r[i]) / (1 + gross)
        print(
            name,
            "max abs weight difference",
            max_weight_error,
            "utility gap",
            max_utility_gap,
            "net return difference",
            max_return_error,
            flush=True,
        )
        assert (
            max_utility_gap < 1e-9
            and max_return_error < 1e-12
            and max_weight_error < 1e-4
        )


if __name__ == "__main__":
    main()
