from ripleys_cross.ripleys import k_cross, k_func
import numpy as np


def prepare_pc_eager(n: int = 100, d: int = 2):
    return np.random.normal(size=(n, d)).astype("float32")


def test_k():
    pc = prepare_pc_eager(n=10_000)
    k = np.linspace(0.1, 3, 1000, dtype=np.float32)
    r = k_func(pc, pc, k)
    assert r.shape == (10_000, 1000)


def test_k_cross():
    pc = prepare_pc_eager(n=10_000)
    k = np.linspace(0.1, 3, 1000, dtype=np.float32)
    r = k_cross(pc, pc, k)
    assert r.shape == (10_000, 1000)
