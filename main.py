from tests import run_all_tests

from visualization import (
    plot_bsc,
    plot_bec,
    plot_z
)


def main():
    print("====================================")
    print("ВЫЧИСЛЕНИЕ ПРОПУСКНОЙ СПОСОБНОСТИ")
    print("====================================")

    # Проверка корректности вычислений
    run_all_tests()

    # Построение графиков
    print()
    print("Построение графиков...")

    plot_bsc()
    plot_bec()
    plot_z()

    print("Работа программы завершена.")


if __name__ == "__main__":
    main()