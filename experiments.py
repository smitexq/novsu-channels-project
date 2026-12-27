import numpy as np

from channels import bsc_channel, bec_channel, z_channel
from information import binary_entropy
from optimization import optimize_capacity


def run_bsc_experiment():
    """Эксперимент для бинарного симметричного канала."""

    p_values = np.linspace(0, 1, 1001)

    capacities = []
    optimal_q = []
    theoretical = []

    for p in p_values:
        W = bsc_channel(p)

        q, C = optimize_capacity(W)

        capacities.append(C)
        optimal_q.append(q)

        # Теоретическая пропускная способность BSC
        theoretical.append(1 - binary_entropy(p))

    return (
        p_values,
        np.array(capacities),
        np.array(optimal_q),
        np.array(theoretical)
    )


def run_bec_experiment():
    """Эксперимент для канала со стиранием."""

    epsilon_values = np.linspace(0, 1, 501)

    capacities = []
    optimal_q = []
    theoretical = []

    for epsilon in epsilon_values:
        W = bec_channel(epsilon)

        q, C = optimize_capacity(W)

        capacities.append(C)
        optimal_q.append(q)

        # Теоретическая пропускная способность BEC
        theoretical.append(1 - epsilon)

    return (
        epsilon_values,
        np.array(capacities),
        np.array(optimal_q),
        np.array(theoretical)
    )


def run_z_experiment():
    """Эксперимент для Z-канала."""

    p_values = np.linspace(0, 1, 501)

    capacities = []
    optimal_q = []
    theoretical = []

    for p in p_values:
        W = z_channel(p)

        q, C = optimize_capacity(W)

        capacities.append(C)
        optimal_q.append(q)

        # Теоретическая пропускная способность Z
        if p == 1:
            theoretical.append(0.0)
        else:
            theoretical.append(
                np.log2(1 + 2 ** (-binary_entropy(p) / (1 - p)))
            )

    return (
        p_values,
        np.array(capacities),
        np.array(optimal_q),
        np.array(theoretical)
    )
