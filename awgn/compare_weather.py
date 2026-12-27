import matplotlib.pyplot as plt

SIGMA2 = [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]
Y_LABEL = "Расстояния KS"          # например, "Расстояние KS"
TITLES = ["Данные до обратки", "Данные после обратки"]

LEFT = {
    "Exp":            [0.009, 0.009, 0.011, 0.012, 0.013, 0.014],
    "Испарение":      [0.032, 0.034, 0.032, 0.029, 0.030, 0.031],
    "Солн. свет":     [0.027, 0.034, 0.041, 0.047, 0.044, 0.042],
    "Порывы ветра":   [0.045, 0.045, 0.046, 0.046, 0.045, 0.045],
    "Скорость ветра": [0.053, 0.058, 0.063, 0.059, 0.057, 0.055],
}
RIGHT = {
    "Exp":            [0.009, 0.009, 0.011, 0.012, 0.013, 0.014],
    "Испарение":      [0.012, 0.014, 0.015, 0.016, 0.015, 0.015],
    "Солн. свет":     [0.013, 0.015, 0.015, 0.014, 0.018, 0.019],
    "Порывы ветра":   [0.033, 0.035, 0.035, 0.036, 0.036, 0.036],
    "Скорость ветра": [0.023, 0.024, 0.026, 0.028, 0.028, 0.028],
}


def draw(ax, data, title, gap):
    x = range(len(SIGMA2))      # точки на равном расстоянии, чтобы подписи не слипались
    colors = {}
    for name, values in data.items():
        line, = ax.plot(x, values, "o-", lw=2, label=name)
        colors[name] = line.get_color()

    # подписи значений под точками; близкие подписи раздвигаются вниз
    for i in x:
        previous = None
        for name, values in sorted(data.items(), key=lambda kv: -kv[1][i]):
            y = values[i] - 0.6 * gap
            if previous is not None:
                y = min(y, previous - gap)
            previous = y
            ax.text(i, y, f"{values[i]:.3f}", color=colors[name], fontsize=8.5,
                    ha="center", va="top", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colors[name], lw=0.8))

    ax.set_title(title)
    ax.set_xticks(list(x), [f"{s:.2f}" for s in SIGMA2])
    ax.set_xlabel(r"Дисперсия шума $\sigma^2$")
    ax.grid(alpha=0.3)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(15, 10), sharey=True)
    top = max(max(v) for d in (LEFT, RIGHT) for v in d.values())
    for ax, data, title in zip(axes, (LEFT, RIGHT), TITLES):
        draw(ax, data, title, gap=top * 0.024)
    axes[0].set_ylim(0, top * 1.08)     # общий масштаб, чтобы сравнивать честно
    axes[0].set_ylabel(Y_LABEL)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig("compare_weather.png", dpi=140)
    plt.show()


if __name__ == "__main__":
    main()