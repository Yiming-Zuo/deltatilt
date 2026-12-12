"""Independent antithetic transport strata with known probabilities."""

import numpy as np


def stratified_transport_masses(
    n, dimension, probabilities, rng_for_stratum, transport, regions, score, nstates
):
    pr = np.asarray(probabilities, float)
    if n % 2 or np.any(pr <= 0) or not np.isclose(pr.sum(), 1):
        raise ValueError("Invalid complete-pair design or transport probabilities")
    expected = pr * (n // 2)
    pairs = expected.astype(int)
    pairs[
        np.argsort(-(expected - pairs), kind="stable")[: n // 2 - int(pairs.sum())]
    ] += 1
    if np.any(pairs < 2):
        raise ValueError(
            "At least two independent pairs per transport stratum are required"
        )
    edges = np.r_[0.0, pr.cumsum()]
    edges[-1] = 1.0
    mean = np.zeros(nstates * 2)
    cov = np.zeros((len(mean), len(mean)))
    eps = np.finfo(float).eps / 2
    for h, (count, weight) in enumerate(zip(pairs, pr)):
        rng = rng_for_stratum(h)
        first = np.zeros_like(mean)
        second = np.zeros_like(cov)
        for j in range(0, count, 1024):
            size = min(1024, count - j)
            u = rng.random((size, dimension))
            u = np.stack((u, 1 - u), axis=1).reshape(-1, dimension)
            u[:, 0] = edges[h] + u[:, 0] * (edges[h + 1] - edges[h])
            y = transport(np.clip(u, eps, 1 - eps))
            r = regions(y)
            valid = r >= 0
            a = np.zeros((len(y), nstates, 2))
            if valid.any():
                t = score(y[valid], r[valid])
                idx = np.flatnonzero(valid)
                for R in (0, 1):
                    sel = r[valid] == R
                    a[idx[sel], :, R] = np.exp(-t[sel])
            unit = a.reshape(size, 2, -1).mean(1)
            first += unit.sum(0)
            second += unit.T @ unit
        mean += weight * first / count
        cov += (
            weight**2
            * (second - np.outer(first, first) / count)
            / (count * (count - 1))
        )
    if np.any(mean <= 0) or not np.isfinite(mean).all():
        raise ValueError("Missing or nonfinite normalizer")
    return mean.reshape(nstates, 2), cov / np.outer(mean, mean)
