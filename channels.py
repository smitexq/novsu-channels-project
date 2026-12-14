import numpy as np


def bsc_channel(p):
    """
    Binary Symmetric Channel (BSC).

    p — вероятность инверсии передаваемого бита.
    """
    if not 0 <= p <= 1:
        raise ValueError("p должно находиться в диапазоне [0, 1]")

    return np.array([
        [1 - p, p],
        [p, 1 - p]
    ], dtype=float)


def bec_channel(epsilon):
    """
    Binary Erasure Channel (BEC).

    epsilon — вероятность стирания символа.
    Выходные символы: 0, 1, ?.
    """
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon должно находиться в диапазоне [0, 1]")

    return np.array([
        [1 - epsilon, 0, epsilon],
        [0, 1 - epsilon, epsilon]
    ], dtype=float)


def z_channel(p):
    """
    Z-канал.

    0 передаётся без ошибки.
    1 превращается в 0 с вероятностью p.
    """
    if not 0 <= p <= 1:
        raise ValueError("p должно находиться в диапазоне [0, 1]")

    return np.array([
        [1, 0],
        [p, 1 - p]
    ], dtype=float)