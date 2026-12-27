import matplotlib.pyplot as plt

from experiments import (
    run_bsc_experiment,
    run_bec_experiment,
    run_z_experiment
)


def plot_bsc():
    p, capacity, q, theoretical = run_bsc_experiment()

    plt.figure(figsize=(8, 5))

    plt.plot(p, capacity, label="Численный результат")
    plt.plot(p, theoretical, "--", label="Теоретическая формула")

    plt.xlabel("Вероятность ошибки p")
    plt.ylabel("Пропускная способность")
    plt.title("Пропускная способность BSC")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("bsc_capacity.png", dpi=300)
    # plt.show()


def plot_bec():
    epsilon, capacity, q, theoretical = run_bec_experiment()

    plt.figure(figsize=(8, 5))

    plt.plot(epsilon, capacity, label="Численный результат")
    plt.plot(epsilon, theoretical, "--", label="Теоретическая формула")

    plt.xlabel("Вероятность стирания p")
    plt.ylabel("Пропускная способность")
    plt.title("Пропускная способность BEC")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("bec_capacity.png", dpi=300)
    # plt.show()


def plot_z():
    p, capacity, q, theoretical = run_z_experiment()

    plt.figure(figsize=(8, 5))

    plt.plot(p, capacity, label="Численный результат")
    plt.plot(p, theoretical, "--", label="Теоретическая формула")

    plt.xlabel("Вероятность ошибки p")
    plt.ylabel("Пропускная способность")
    plt.title("Пропускная способность Z-канала")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("z_capacity.png", dpi=300)
    # plt.show()
