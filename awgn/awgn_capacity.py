"""
Оптимальное входное распределение AWGN-канала Y = X + Z, Z ~ N(0, sigma^2).

Обучаемые параметры - сами числа x_1..x_N (изначально случайные).
Они двигаются градиентным подъёмом так, чтобы максимизировать I(X;Y)
при ограничении на мощность E[X^2] <= P. Знание о том, что оптимум
гауссовский, в обучении НЕ используется - только для проверки в конце.

Запуск:  python awgn_capacity.py
Нужно:   pip install torch numpy matplotlib
"""
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

# ---------------- Настройки ----------------
P = 1.0                                     # ограничение на мощность сигнала
NOISE_VARS = [0.05, 0.1, 0.25, 0.5, 1, 2]   # параметр канала sigma^2
N = 1000                                    # сколько чисел оптимизируем
STEPS = 3000                                # шагов обучения на каждое sigma^2
LR = 0.01
INIT = "uniform"                            # "uniform", "bimodal", "exponential", "waves", "weather"
EXTRA_INIT = None                        # доп. эксперимент; None - не запускать
SEED = 0
ANNEAL = True        # сначала учимся при малом шуме, затем плавно переходим к нужному
ANNEAL_FROM = 0.02   # начальная дисперсия шума при ANNEAL = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def random_start(kind):
    """Случайный начальный набор чисел."""
    if kind == "uniform":
        return torch.rand(N)
    if kind == "bimodal":
        sign = (torch.rand(N) > 0.5).float() * 2 - 1
        return sign + 0.2 * torch.randn(N)
    if kind == "exponential":
        return torch.empty(N).exponential_()
    if kind == "waves":                  # 5 холмов, как синусоида
        u = torch.linspace(0, 1, 10001)
        cdf = u - torch.sin(10 * math.pi * u) / (10 * math.pi)  # плотность 1 - cos(10*pi*u)
        idx = torch.searchsorted(cdf, torch.rand(N)).clamp(max=10000)
        return u[idx]
    if kind == "weather":
        matrix = []
        with open("measurements.txt") as f:
            for i in f.readlines():
                matrix.append(
                    list(map(float, i.split(', ')))
                )

        return torch.tensor(matrix[3])
    raise ValueError(f"Неизвестный тип старта: {kind}")


def normalize(theta):
    """Нулевое среднее и мощность ровно P."""
    x = theta - theta.mean()
    return x * torch.sqrt(P / x.pow(2).mean())


def mutual_information(x, noise_var, y):
    """
    I(X;Y) = h(Y) - h(Z), в натах.
    X принимает значения x_i с вероятностью 1/N, поэтому p(y) - это смесь
    N гауссиан, а h(Y) считается численным интегрированием по сетке y.
    """
    dy = y[1] - y[0]
    kernel = torch.exp(-(y[:, None] - x[None, :]) ** 2 / (2 * noise_var))
    p_y = kernel.mean(dim=1) / math.sqrt(2 * math.pi * noise_var)
    h_y = -(p_y * torch.log(p_y.clamp_min(1e-30))).sum() * dy
    h_z = 0.5 * math.log(2 * math.pi * math.e * noise_var)
    return h_y - h_z


def capacity(noise_var):
    """Формула Шеннона (только для сравнения), бит на отсчёт."""
    return 0.5 * np.log2(1 + P / np.asarray(noise_var))


def ks_to_gauss(x):
    """Расстояние Колмогорова-Смирнова до N(0, P): 0 = полное совпадение."""
    s = np.sort(x)
    cdf = np.array([0.5 * (1 + math.erf(v / math.sqrt(2 * P))) for v in s])
    n = len(s)
    return max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n))


def train(noise_var, init=INIT):
    torch.manual_seed(SEED)                  # одинаковый старт для всех sigma^2
    # init - название старта или готовый набор чисел (тензор)
    theta = random_start(init) if isinstance(init, str) else init.clone()
    # приводим к единому масштабу, иначе шаг LR зависит от единиц измерения
    theta = ((theta - theta.mean()) / theta.std()).to(DEVICE).requires_grad_(True)

    half_width = 5 * math.sqrt(P) + 5 * math.sqrt(noise_var)
    first_var = min(ANNEAL_FROM, noise_var) if ANNEAL else noise_var
    step = math.sqrt(first_var) / 5          # сетка заметно мельче шума
    y = torch.linspace(-half_width, half_width,
                       int(2 * half_width / step) + 1, device=DEVICE)

    opt = torch.optim.Adam([theta], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)

    start_x = normalize(theta).detach().cpu().numpy()
    history = {"step": [], "info": [], "ks": []}

    for it in range(STEPS + 1):
        # дисперсия шума на этом шаге: first_var -> noise_var за 60% обучения
        frac = min(it / (0.6 * STEPS), 1.0)
        train_var = first_var * (noise_var / first_var) ** frac

        if it % (5 if it < 200 else 50) == 0:
            x_now = normalize(theta).detach().cpu().numpy()
            history["step"].append(it)
            with torch.no_grad():    # всегда меряем при целевом шуме
                info = mutual_information(normalize(theta), noise_var, y)
            history["info"].append(info.item() / math.log(2))
            history["ks"].append(ks_to_gauss(x_now))
        if it == STEPS:
            break
        opt.zero_grad()
        info = mutual_information(normalize(theta), train_var, y)
        (-info).backward()                   # максимизируем I(X;Y)
        opt.step()
        sched.step()

    final_x = normalize(theta).detach().cpu().numpy()
    return start_x, final_x, history


def plot_distributions(results, filename="distributions.png", n_bins=35):
    cols = 3
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows), squeeze=False)
    t = np.linspace(-4, 4, 400) * math.sqrt(P)
    gauss = np.exp(-t ** 2 / (2 * P)) / math.sqrt(2 * math.pi * P)
    bins = np.linspace(t[0], t[-1], n_bins + 1)

    for ax, (nv, (start, final, _)) in zip(axes.flat, results.items()):
        ax.hist(start, bins=bins, density=True, alpha=0.35, color="gray",
                label="случайный старт")
        ax.hist(final, bins=bins, density=True, alpha=0.7, color="tab:blue",
                label="после обучения")
        ax.plot(t, gauss, "r", lw=2, label="N(0, P)")
        ax.set_title(f"$\\sigma^2$ = {nv}   (SNR = {10 * math.log10(P / nv):.0f} дБ)")
        ax.set_xlabel("x")
    for ax in axes.flat[len(results):]:
        ax.axis("off")
    axes[0, 0].legend()
    fig.suptitle("Входное распределение: до и после оптимизации")
    fig.tight_layout()
    fig.savefig(filename, dpi=130)



def plot_capacity(results, filename="capacity.png"):
    nvs = list(results)
    grid = np.geomspace(min(nvs), max(nvs), 200)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))

    a.plot(grid, capacity(grid), "r", label="теория Шеннона")
    a.plot(nvs, [results[v][2]["info"][-1] for v in nvs], "o", ms=8,
           label="после обучения")
    a.plot(nvs, [results[v][2]["info"][0] for v in nvs], "x--", color="gray",
           label="случайный старт")
    a.set_ylabel("бит на отсчёт")
    a.set_title("Пропускная способность от дисперсии шума")
    a.legend()

    # абсолютная погрешность обученного результата: |C - I|
    trained = np.array([results[v][2]["info"][-1] for v in nvs])
    error = np.abs(capacity(nvs) - trained)
    b.plot(nvs, error, "o-", color="tab:blue")
    b.set_ylabel("|C - I(X;Y)|, бит")
    b.set_title("Абсолютная погрешность после обучения")
    b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    b.set_ylim(bottom=0)

    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlabel("$\\sigma^2$")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)


def plot_training(results):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    for i, (nv, (_, _, h)) in enumerate(results.items()):
        color = f"C{i}"
        a.plot(h["step"], h["info"], color=color, label=f"$\\sigma^2$ = {nv}")
        a.axhline(capacity(nv), color=color, ls="--", lw=1)
        b.plot(h["step"], h["ks"], color=color, label=f"$\\sigma^2$ = {nv}")
    a.set_title("Взаимная информация (пунктир - предел Шеннона)")
    a.set_ylabel("бит на отсчёт")
    b.set_title("Расстояние до гауссовского распределения (KS)")
    b.set_yscale("log")
    for ax in (a, b):
        ax.set_xlabel("шаг обучения")
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlim(0, STEPS)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig("training.png", dpi=130)


def main():
    t0 = time.time()
    results = {}
    print(f"Устройство: {DEVICE}, старт: {INIT}, P = {P}\n")
    print(" sigma^2 | I старт -> I итог |   C    | KS старт -> итог")
    for nv in NOISE_VARS:
        start, final, h = train(nv)
        results[nv] = (start, final, h)
        print(f"{nv:8.2f} | {h['info'][0]:7.4f} -> {h['info'][-1]:6.4f} | {capacity(nv):6.4f} |"
              f"  {h['ks'][0]:.3f} -> {h['ks'][-1]:.3f}")
    print(f"\nОбучение заняло {time.time() - t0:.0f} c")

    plot_distributions(results)
    plot_capacity(results)
    # plot_training(results)
    print("Графики: distributions.png, output.png, capacity.png, training.png")

    if EXTRA_INIT:
        global LR
        LR = 0.03

        print(f"\nДополнительный эксперимент, старт: {EXTRA_INIT}")
        print(" sigma^2 | I старт -> I итог |   C    | KS старт -> итог")
        extra = {}
        for nv in NOISE_VARS:
            extra[nv] = train(nv, EXTRA_INIT)
            start, final, h = extra[nv]
            print(f"{nv:8.2f} | {h['info'][0]:7.4f} -> {h['info'][-1]:6.4f} | {capacity(nv):6.4f} |"
                  f"  {h['ks'][0]:.3f} -> {h['ks'][-1]:.3f}")
        name = f"distributions_{EXTRA_INIT}.png"
        plot_distributions(extra, name, n_bins=80)   # узкие столбики, чтобы видеть холмы
        plot_capacity(extra, f"capacity_{EXTRA_INIT}.png")
        print(f"График: {name}")
    # plt.show()


if __name__ == "__main__":
    main()
