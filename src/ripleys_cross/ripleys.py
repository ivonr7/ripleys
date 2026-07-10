import numba as nb
import numpy as np


@nb.guvectorize(
    [(nb.float32[:, :], nb.float32[:, :], nb.float32[:], nb.int64[:, :])],
    "(n,m),(l,m), (k) -> (n,k)",
    target="parallel",
)
def k_cross(X: np.ndarray, Y: np.ndarray, radii: np.ndarray, out: np.ndarray):
    """
    Compute K-cross
    Between 2 point clouds
    This is currently single threaded but should
    be re-written to utilize multiple cores
    """
    n = X.shape[0]
    m = X.shape[1]
    k = radii.shape[0]

    for i in range(n):
        for r_idx in range(k):
            out[i, r_idx] = 0

        for j in range(Y.shape[0]):
            dist = 0.0

            for feature_idx in range(m):
                diff = (X[i, feature_idx] - Y[j, feature_idx]) ** 2
                dist += diff

            for r_idx in range(k):
                if dist < radii[r_idx] ** 2:
                    out[i, r_idx] += 1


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
