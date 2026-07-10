import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numba as nb
    import numpy as np
    from scipy.spatial import cKDTree
    import matplotlib.pyplot as plt
    import time

    return mo, nb, np, plt, time


@app.cell
def _(np):
    rng = np.random.default_rng()
    pc1 = rng.normal(size=(1_000_000, 2)).astype("float32")
    pc2 = rng.normal(size=(1_000_000, 2)).astype("float32")
    return pc1, pc2


@app.cell
def _(mo, pc1, pc2, plt):
    plt.scatter(pc1[:, 0], pc1[:, 1])
    plt.scatter(pc2[:, 0], pc2[:, 1])
    plt.grid(True)
    mo.center(plt.gca())
    return


@app.cell
def _(nb):
    @nb.guvectorize(
        [(nb.float32[:, :], nb.float32[:, :], nb.float32[:], nb.int64[:, :])],
        "(n,m),(l,m), (k) -> (n,k)",
        nopython=True,
        target="parallel",
    )
    def k_cross(X, Y, radii, out):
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

    return


@app.cell
def _(nb):
    @nb.guvectorize(
        [(nb.float32[:], nb.float32[:], nb.float32[:], nb.int64[:])],
        "(m),(m), (k) -> (k)",
        nopython=True,
        target="parallel",
    )
    def k_func(x,y, k,out):
        for r in range(k.size):
            dist = 0
            for d in range(x.shape[0]):
                dist += (x[d] - y[d]) ** 2
            if dist < r ** 2:
                out[r] += 1


    return (k_func,)


@app.cell
def _(np):
    def area(radii: np.ndarray):
        return np.pi * radii**2

    return (area,)


@app.cell
def _(area, k_func, np, pc1, pc2):
    radii = np.linspace(0.1, 3, 100).astype("float32")
    kvals = k_func(pc1, pc2, radii)
    lvals = kvals / area(radii)
    hvals = lvals - radii
    return hvals, kvals, lvals, radii


@app.cell
def _(plt):
    def plot_interval(r, kvals):
        mu_k = kvals.mean(axis=0)
        std_k = kvals.std(axis=0)
        plt.plot(r, mu_k)
        plt.fill_between(r, mu_k + std_k, mu_k - std_k, alpha=0.2)
        plt.grid(True)

    return (plot_interval,)


@app.cell(hide_code=True)
def _(hvals, kvals, lvals, np, plot_interval, plt, radii):
    plt.figure(figsize=(15, 5))
    plt.subplot(131)
    plot_interval(radii, kvals)
    plt.title("K Function")
    plt.subplot(132)
    plot_interval(radii, lvals)
    plt.plot(radii, radii)
    plt.title("L Function vs NULL (y=x)")
    plt.subplot(133)
    plot_interval(radii, hvals)
    plt.plot(radii, np.zeros(shape=radii.size))
    plt.title("H Function vs NULL (0)")
    plt.gca()
    return


@app.cell
def _(k_func, np, time):
    def time_k(npts:int = 10_000, nk:int = 1000, dim:int = 2):
        rng = np.random.default_rng()
        pc1 = rng.normal(size=(npts, dim)).astype("float32")
        radii = np.linspace(0.1, 3, nk).astype("float32")
        s = time.perf_counter()
        k_func(pc1, pc1, radii)
        e = time.perf_counter()
        return e - s 

    return (time_k,)


@app.cell
def _(mo, time_k):
    sizes = [100, 1000, 10_000, 100_000, 1_000_000, 2_000_000, 3_000_000]
    times = []
    for s in mo.status.progress_bar(sizes, title="Timing K Computation"):
        times.append(time_k(npts = s))
    return sizes, times


@app.cell
def _(plt, sizes, times):
    plt.plot(sizes, times)
    plt.xscale("log")
    plt.ylabel("time (s)")
    plt.xlabel("Number of Points")
    plt.grid(True)
    plt.title("Wall Time vs Input Size for Ripleys K")
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
