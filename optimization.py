from scipy.optimize import minimize_scalar

from information import mutual_information


def optimize_capacity(W):
    """
    Численно вычисляет пропускную способность канала.

    Возвращает:
        q_best — оптимальное входное распределение P(X=1);
        capacity — пропускную способность канала.
    """

    def objective(q):
        return -mutual_information(q, W)

    # Численная оптимизация на интервале (0, 1)
    result = minimize_scalar(
        objective,
        bounds=(0, 1),
        method="bounded",
        options={"xatol": 1e-12}
    )

    # Проверяем также границы интервала
    candidates = [
        (0.0, mutual_information(0.0, W)),
        (result.x, mutual_information(result.x, W)),
        (1.0, mutual_information(1.0, W))
    ]

    q_best, capacity = max(candidates, key=lambda item: item[1])

    return float(q_best), float(capacity)

