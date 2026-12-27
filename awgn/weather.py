#!/usr/bin/env python3
"""Export selected weather measurements and build their histograms."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# The order here is also the order of the lines in measurements.txt.
COLUMNS = [
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed3pm",
]

LABELS = {
    "Evaporation": "Испарение (мм)",
    "Sunshine": "Солнечный свет (часы)",
    "WindGustSpeed": "Скорость порыва ветра (км/ч)",
    "WindSpeed3pm": "Скорость ветра в 3 часа дня (км/ч)",
}


def format_number(value: float) -> str:
    """Format numbers without unnecessary trailing zeroes."""
    return f"{value:.15g}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export four weather measurements to a TXT file and "
            "plot their histograms."
        )
    )
    parser.add_argument(
        "csv_file",
        nargs="?",
        default="weather.csv",
        help="Path to the CSV file (default: weather.csv)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help=(
            "Path to the TXT output file "
            "(default: measurements.txt next to the CSV file)"
        ),
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.is_file():
        raise SystemExit(f"File not found: {csv_path}")

    # The first row of the CSV is expected to contain column names.
    data = pd.read_csv(csv_path)

    missing_columns = [column for column in COLUMNS if column not in data.columns]
    if missing_columns:
        raise SystemExit(
            "The CSV does not contain required columns: "
            + ", ".join(missing_columns)
        )

    # Convert selected columns to numeric values once. Empty or invalid cells
    # are excluded from both the TXT export and the histograms.
    measurements = {}
    for column in COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        measurements[column] = values

    # Write one measurement per line, in the same order as COLUMNS.
    # The TXT file intentionally has no header: line 1 = Evaporation,
    # line 2 = Sunshine, line 3 = WindGustSpeed, line 4 = WindSpeed3pm.
    output_path = (
        Path(args.output)
        if args.output
        else csv_path.with_name("measurements.txt")
    )
    lines = [
        ", ".join(format_number(float(value)) for value in measurements[column])
        for column in COLUMNS
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Measurements saved to: {output_path}")
    for column in COLUMNS:
        values = measurements[column]
        print(
            f"{column}: {len(values)} values, "
            f"missing/invalid: {len(data) - len(values)}"
        )

    # Build the four histograms.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, column in zip(axes, COLUMNS):
        values = measurements[column]

        if values.empty:
            ax.set_title(f"{column} — no numeric data")
            ax.set_axis_off()
            continue

        ax.hist(values, bins="auto", edgecolor="black", alpha=0.75)
        # ax.set_title(column)
        ax.set_xlabel(LABELS[column])
        ax.set_ylabel("Число наблюдений")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Данные погоды", fontsize=16)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
