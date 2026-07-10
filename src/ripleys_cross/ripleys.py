import numba as nb
import numpy as np


@nb.njit(parallel=True)
def k_cross(X: np.ndarray, Y: np.ndarray, radii: np.ndarray):
    """
    Compute K-cross
    Between 2 point clouds
    This is currently single threaded but should
    be re-written to utilize multiple cores
    """
    n = X.shape[0]
    m = X.shape[1]
    l = Y.shape[0]
    k = radii.shape[0]
    out = np.zeros(shape=(n, k), dtype=np.int64)
    t = n * l

    for i in nb.prange(t):
        y = i // l
        x = i % l
        for r_idx in range(k):
            out[y, r_idx] = 0

        dist = 0.0

        for feature_idx in range(m):
            diff = (X[y, feature_idx] - Y[x, feature_idx]) ** 2
            dist += diff

        for r_idx in range(k):
            if dist < radii[r_idx] ** 2:
                out[y, r_idx] += 1
    return out


@nb.guvectorize(
    [(nb.float32[:], nb.float32[:], nb.float32[:], nb.int64[:])],
    "(m),(m), (k) -> (k)",
    nopython=True,
    target="parallel",
)
def k_func(x: np.ndarray, y: np.ndarray, k: np.ndarray, out: np.ndarray):
    """
    Leverage Numba Vectorization for
    K function computation with L2 distance

    This function does not fully support K-cross
    since for broadcasting to work x.shape[0] == y.shape[0]
    which isn't usually true for multiple point clouds
    """
    for r in range(k.size):
        dist = 0
        for d in range(x.shape[0]):
            dist += (x[d] - y[d]) ** 2
        if dist < r**2:
            out[r] += 1


def area(radii: np.ndarray):
    """
    2D area of cicle calculation
    for L function and H function
    Linearized 2D K-function
    """
    return np.pi * radii**2


def vol(radii):
    """
    3D volume of sphere calculation
    for L function and H function
    Linearized 3D K-function
    """
    return 4 / 3 * np.pi * radii**3
