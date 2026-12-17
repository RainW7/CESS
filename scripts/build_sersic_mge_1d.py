"""Regenerate the v1.1 1D Sérsic table offline with PYTHONPATH=src."""
import numpy as np
from scipy.optimize import nnls
from scipy.special import gammaincinv

from cess.morphology.fast_mge import BASIS_PATH
from cess.morphology.mge import _component_log_density, _source_log_density


def fit(n):
    """Fit unit-flux radial probability per d ln(r/Re) using positive weights."""
    gaussian = 1 / np.sqrt(2 * np.log(2))
    if n == .5:
        return np.array([gaussian]), np.ones(1)
    b = gammaincinv(2*n, .5)
    low, high = n * np.log(gammaincinv(2*n, [1.e-8, 1-1.e-8]) / b)
    x = np.linspace(low, high, 1025)
    target = _source_log_density(x, n, b)
    for step in (.40, .33, .27, .22, .17, .14, .11, .09, .07, .05):
        # Anchor log widths at zero so adjacent fits share components.
        logs = np.arange(np.floor(low/step), np.ceil(high/step)) * step
        if n < 1:
            logs = np.unique(np.r_[logs, np.log(gaussian)])
        matrix = _component_log_density(x, logs)
        try:
            w, _ = nnls(matrix, target, maxiter=500)
        except RuntimeError:
            continue
        w /= w.sum()
        if np.trapezoid(abs(matrix @ w - target), x) < 4.e-5:
            active = w > 1.e-9
            return np.exp(logs[active]), w[active]
    raise RuntimeError(f'No converged mixture at n={n}')


def main():
    grid = np.geomspace(.5, 8, 201)
    grid[::50] = [.5, 1, 2, 4, 8]
    grid = np.sort(np.append(grid, 6.))
    fits = [fit(n) for n in grid]
    sigma = np.unique(np.concatenate([s for s, _ in fits]))
    weights = np.zeros((len(grid), len(sigma)), dtype='f')
    for row, (s, w) in zip(weights, fits):
        row[np.searchsorted(sigma, s)] = w
    np.savez_compressed(BASIS_PATH, n=grid, sigma_over_re=sigma, weights=weights)


if __name__ == '__main__':
    main()
