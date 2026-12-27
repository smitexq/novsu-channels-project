"""
Обучение со стартом из реальных измерений (по одному ряду в строке, через запятую).

Запуск:  python run_measurements.py measurements.txt
Файл awgn_capacity.py должен лежать в той же папке.
"""
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

import awgn_capacity as a


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [np.array([float(v) for v in line.split(",") if v.strip()])
                for line in f if line.strip()]


def dequantize(data, seed=0):
    """
    Измерения округлены, поэтому многие значения совпадают. Одинаковые числа
    получают одинаковый градиент и никогда не расходятся. Добавляем случайный
    сдвиг не больше половины шага измерения.
    """
    step = np.diff(np.unique(data)).min()
    rng = np.random.default_rng(seed)
    noisy = data + rng.uniform(-step / 2, step / 2, size=len(data))
    return torch.tensor(noisy, dtype=torch.float32)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "measurements.txt"
    t0 = time.time()
    for i, data in enumerate(load_rows(path), 1):
        start = dequantize(data)
        print(f"\nРяд {i}: {len(data)} чисел, различных значений {len(np.unique(data))}")
        print(" sigma^2 | I старт -> I итог |   C    | KS старт -> итог")
        results = {}
        for nv in a.NOISE_VARS:
            results[nv] = a.train(nv, start)
            h = results[nv][2]
            print(f"{nv:8.2f} | I: {h['info'][0]:.4f} -> {h['info'][-1]:.4f} "
                  f"(C = {a.capacity(nv):.4f}) | KS: {h['ks'][0]:.3f} -> {h['ks'][-1]:.3f}")
        name = f"distributions_row{i}.png"
        a.plot_distributions(results, name)
        a.plot_capacity(results, f"capacity_row{i}.png")
        print(f"График: {name}")
    print(f"\nОбучение заняло {time.time() - t0:.0f} c")
    # plt.show()


if __name__ == "__main__":
    main()
