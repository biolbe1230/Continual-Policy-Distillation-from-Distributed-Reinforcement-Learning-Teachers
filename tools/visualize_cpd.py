#!/usr/bin/env python
"""Visualize CPD evaluation matrices saved as .npy files."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a .npy matrix and save a padded confusion-matrix heatmap. "
            "For example, a 13x40 matrix is padded to 40x40 with 0.0."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Path to the .npy matrix file.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output image path. Defaults to <input_stem>_heatmap.png.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=40,
        help="Minimum square matrix size after padding.",
    )
    parser.add_argument(
        "--pad-value",
        type=float,
        default=0.0,
        help="Value used for padding missing rows/columns.",
    )
    parser.add_argument(
        "--nan-value",
        type=float,
        default=0.0,
        help="Value used to replace NaN/Inf entries before plotting.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="offline-CPD: 40*1 tasks; replay: 0.05",
        help="Figure title.",
    )
    parser.add_argument(
        "--xlabel",
        type=str,
        default="Task",
        help="X-axis label.",
    )
    parser.add_argument(
        "--ylabel",
        type=str,
        default="Checkpoint Stage",
        help="Y-axis label.",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="YlGnBu",
        help="Matplotlib/seaborn colormap.",
    )
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--annot",
        action="store_true",
        help="Draw numeric values in cells. Useful only for small matrices.",
    )
    return parser.parse_args()


def load_matrix(path: Path, nan_value: float) -> np.ndarray:
    matrix = np.load(path)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D .npy matrix, got shape {matrix.shape}.")
    matrix = np.asarray(matrix, dtype=np.float32)
    return np.nan_to_num(matrix, nan=nan_value, posinf=nan_value, neginf=nan_value)


def pad_to_square(
    matrix: np.ndarray,
    min_size: int,
    pad_value: float,
) -> np.ndarray:
    rows, cols = matrix.shape
    target_size = max(min_size, rows, cols)
    padded = np.full((target_size, target_size), pad_value, dtype=np.float32)
    padded[:rows, :cols] = matrix
    return padded


def figure_size(matrix_size: int) -> tuple[float, float]:
    cell_size = 0.38 if matrix_size <= 50 else 0.24
    size = min(28.0, max(10.0, matrix_size * cell_size + 2.5))
    return size, size


def tick_font_size(matrix_size: int) -> int:
    if matrix_size <= 20:
        return 10
    if matrix_size <= 50:
        return 7
    return 5


def plot_heatmap(
    matrix: np.ndarray,
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    cmap: str,
    vmin: float,
    vmax: float,
    dpi: int,
    annot: bool,
) -> None:
    matrix_size = matrix.shape[0]
    labels = [str(i) for i in range(1, matrix_size + 1)]
    fontsize = tick_font_size(matrix_size)

    plt.figure(figsize=figure_size(matrix_size))
    sns.heatmap(
        matrix,
        annot=annot and matrix_size <= 25,
        fmt=".2f",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"shrink": 0.8},
    )
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=90, fontsize=fontsize)
    plt.yticks(rotation=0, fontsize=fontsize)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi)
    plt.close()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else input_path.with_name(f"{input_path.stem}_heatmap.png")
    )

    matrix = load_matrix(input_path, nan_value=args.nan_value)
    padded = pad_to_square(
        matrix,
        min_size=args.min_size,
        pad_value=args.pad_value,
    )
    plot_heatmap(
        padded,
        output_path=output_path,
        title=args.title,
        xlabel=args.xlabel,
        ylabel=args.ylabel,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
        dpi=args.dpi,
        annot=args.annot,
    )
    print(
        f"Saved heatmap to {output_path} "
        f"(input_shape={matrix.shape}, plotted_shape={padded.shape})."
    )


if __name__ == "__main__":
    main()
