import random

import numpy as np

from channels import bsc_channel, bec_channel, z_channel
from information import binary_entropy
from optimization import optimize_capacity


def test_bsc():
    # Получения случайного числа
    p = round(random.uniform(0.01, 0.99), 2)

    W = bsc_channel(p)
    q, C = optimize_capacity(W)
    # Теоретическое значение для заданного параметра p
    C_theoretical = 1 - binary_entropy(p)

    print(f"\nПроверка BSC (p = {p})")
    print(f"Оптимальное q = {q:.8f}")
    print(f"Численная пропускная способность = {C:.8f}")
    print(f"Теоретическая пропускная способность = {C_theoretical:.8f}")
    print(f"Абсолютная погрешность = {abs(C_theoretical - C):.1f}")

    assert np.isclose(C, C_theoretical, atol=1e-7)

    # Предельные случаи
    _, C0 = optimize_capacity(bsc_channel(0))
    _, C05 = optimize_capacity(bsc_channel(0.5))

    assert np.isclose(C0, 1.0, atol=1e-7)
    assert np.isclose(C05, 0.0, atol=1e-7)


def test_bec():
    # Получения случайного числа
    epsilon = round(random.uniform(0.01, 0.99), 2)

    W = bec_channel(epsilon)
    q, C = optimize_capacity(W)

    C_theoretical = 1 - epsilon

    print(f"\nПроверка BEC (p = {epsilon})")
    print(f"Оптимальное q = {q:.8f}")
    print(f"Численная пропускная способность = {C:.8f}")
    print(f"Теоретическая пропускная способность = {C_theoretical:.8f}")
    print(f"Абсолютная погрешность = {abs(C_theoretical - C):.1f}")

    assert np.isclose(C, C_theoretical, atol=1e-7)

    # Предельные случаи
    _, C0 = optimize_capacity(bec_channel(0))
    _, C1 = optimize_capacity(bec_channel(1))

    assert np.isclose(C0, 1.0, atol=1e-7)
    assert np.isclose(C1, 0.0, atol=1e-7)



def test_z():
    # Получения случайного числа
    p = round(random.uniform(0.01, 0.99), 2)

    W = z_channel(p)
    q, C = optimize_capacity(W)

    # Для p=0.5 аналитическая пропускная способность:
    # C = log2(1.25)
    C_theoretical = np.log2(1 + 2**(-binary_entropy(p)/(1-p)))

    print(f"\nПроверка Z (p = {p})")
    print(f"Оптимальное q = {q:.8f}")
    print(f"Численная пропускная способность = {C:.8f}")
    print(f"Теоретическая пропускная способность = {C_theoretical:.8f}")
    print(f"Абсолютная погрешность = {abs(C_theoretical - C):.1f}")

    assert np.isclose(C, C_theoretical, atol=1e-7)

    # Предельные случаи
    _, C0 = optimize_capacity(z_channel(0))
    _, C1 = optimize_capacity(z_channel(1))

    assert np.isclose(C0, 1.0, atol=1e-7)
    assert np.isclose(C1, 0.0, atol=1e-7)



def run_all_tests():
    test_bsc()
    test_bec()
    test_z()

    print("Все тесты успешно пройдены!")


if __name__ == "__main__":
    run_all_tests()