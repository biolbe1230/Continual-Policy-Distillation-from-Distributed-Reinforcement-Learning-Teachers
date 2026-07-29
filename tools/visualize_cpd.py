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
            "Read a .npy matrix and save the same best-checkpoint heatmap "
            "style used by Run.test()."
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
        default=0,
        help="Optional minimum square matrix size after padding. Default disables padding.",
    )
    parser.add_argument(
        "--pad-value",
        type=float,
        default=float("nan"),
        help="Value used for padding missing rows/columns.",
    )
    parser.add_argument(
        "--nan-value",
        type=float,
        default=None,
        help="Optional value used to replace NaN/Inf entries before plotting.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Best checkpoint success by stage and task",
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
        default="Best checkpoint stage",
        help="Y-axis label.",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="Blues",  # RdBu_r
        help="Matplotlib/seaborn colormap.",
    )
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--annot",
        action="store_true",
        default=True,
        help="Draw integer percentage labels in cells when the matrix is not too large.",
    )
    parser.add_argument(
        "--no-annot",
        action="store_false",
        dest="annot",
        help="Disable numeric cell labels.",
    )
    return parser.parse_args()


def load_matrix(path: Path, nan_value: float | None) -> np.ndarray:
    matrix = np.load(path)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D .npy matrix, got shape {matrix.shape}.")
    matrix = np.asarray(matrix, dtype=np.float32)
    if nan_value is None:
        return matrix
    return np.nan_to_num(matrix, nan=nan_value, posinf=nan_value, neginf=nan_value)


def pad_to_square(
    matrix: np.ndarray,
    min_size: int,
    pad_value: float,
) -> np.ndarray:
    if min_size <= 0:
        return matrix
    rows, cols = matrix.shape
    target_size = max(min_size, rows, cols)
    if target_size == rows and target_size == cols:
        return matrix
    padded = np.full((target_size, target_size), pad_value, dtype=np.float32)
    padded[:rows, :cols] = matrix
    return padded


def figure_size(num_rows: int, num_cols: int) -> tuple[float, float]:
    fig_width = max(12.0, min(36.0, 0.45 * num_cols + 4.0))
    fig_height = max(8.0, min(36.0, 0.42 * num_rows + 3.0))
    return fig_width, fig_height


def annotation_labels(matrix: np.ndarray, enabled: bool) -> np.ndarray | None:
    num_rows, num_cols = matrix.shape
    if not enabled or num_rows * num_cols > 2_500:
        return None
    annot = np.empty(matrix.shape, dtype=object)
    for row_idx in range(num_rows):
        for col_idx in range(num_cols):
            value = matrix[row_idx, col_idx]
            annot[row_idx, col_idx] = (
                "" if np.isnan(value) else str(int(round(float(value) * 100)))
            )
    return annot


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
    num_rows, num_cols = matrix.shape
    annot_labels = annotation_labels(matrix, annot)
    annotation_font = max(4.0, min(8.0, 220.0 / max(num_rows, num_cols, 1)))
    fig, ax = plt.subplots(figsize=figure_size(num_rows, num_cols))
    sns.heatmap(
        matrix,
        mask=np.isnan(matrix),
        annot=annot_labels,
        fmt="",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        square=False,
        linewidths=0.15 if max(num_rows, num_cols) <= 50 else 0.0,
        linecolor="white",
        xticklabels=[str(index) for index in range(1, num_cols + 1)],
        yticklabels=[str(index) for index in range(1, num_rows + 1)],
        annot_kws={"fontsize": annotation_font},
        cbar_kws={"shrink": 0.8, "label": "success"},
        ax=ax,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="both", labelsize=max(6.0, annotation_font))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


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
