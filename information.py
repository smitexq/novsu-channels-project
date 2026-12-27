import numpy as np


def binary_entropy(p):
    """
    Бинарная энтропия:
    h2(p) = -p*log2(p) - (1-p)*log2(1-p)
    """
    if not 0 <= p <= 1:
        raise ValueError("Аргумент должен находиться в диапазоне [0, 1]")

    if p == 0 or p == 1:
        return 0.0

    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def mutual_information(q, W):
    """
    Вычисляет взаимную информацию I(X;Y).

    q — вероятность передачи символа X=1.
    W — матрица переходных вероятностей канала.
    """

    if not 0 <= q <= 1:
        raise ValueError("q должно находиться в диапазоне [0, 1]")

    W = np.asarray(W, dtype=float)

    if W.shape[0] != 2:
        raise ValueError("Ожидается канал с двумя входными символами")

    if not np.allclose(W.sum(axis=1), 1):
        raise ValueError("Сумма вероятностей в каждой строке W должна быть равна 1")

    # Входное распределение
    Q = np.array([1 - q, q])

    # Выходное распределение P(Y)
    R = Q @ W

    information = 0.0

    for i in range(2):
        for j in range(W.shape[1]):

            joint_probability = Q[i] * W[i, j]

            # Нулевые слагаемые не учитываются:
            # 0 * log(0) принимается равным нулю.
            if joint_probability > 0 and R[j] > 0:
                information += joint_probability * np.log2(
                    W[i, j] / R[j]
                )

    return float(information)