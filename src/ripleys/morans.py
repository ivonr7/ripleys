import numba as nb
import numpy as np


@nb.guvectorize(
    [(nb.float32[:, :], nb.int32[:], nb.int32[:], nb.float32[:])],
    "(n,l), (n), (l) -> ()",
    target="parallel",
)
def morans_i(w, g1, g2, out):
    n, m = w.shape
    x_bar = g1.mean()
    y_bar = g2.mean()

    variance_g1 = 0.0
    for x in range(n):
        variance_g1 += (g1[x] - x_bar) ** 2

    variance_g2 = 0.0
    for y in range(m):
        variance_g2 += (g2[y] - y_bar) ** 2

    joint_denominator = np.sqrt(variance_g1) * np.sqrt(variance_g2)

    numerator_sum = 0.0
    w_sum = 0.0

    for x in range(n):
        dx = g1[x] - x_bar
        for y in range(m):
            dy = g2[y] - y_bar

            w_sum += w[x, y]
            numerator_sum += w[x, y] * dx * dy

    out[...] = (n / w_sum) * (numerator_sum / joint_denominator)
