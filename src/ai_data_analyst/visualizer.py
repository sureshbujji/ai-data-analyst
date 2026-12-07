"""Charting for ai-data-analyst.

Headless matplotlib (Agg backend) with a light theme: white background,
muted blue bars/lines, grid only on the y-axis. Every function validates
its inputs and raises :class:`ChartError` on bad data instead of writing
a broken image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#2f6fb2"
LIGHT_BLUE = "#7aa7d1"
GREY = "#6b7280"


class ChartError(Exception):
    """Raised when a chart cannot be built from the given data."""


def _validate(records: list[dict[str, Any]], x: str, y: str | None) -> None:
    if not records:
        raise ChartError("cannot chart an empty result")
    if x not in records[0]:
        raise ChartError(f"x column not found: {x!r}")
    if y is not None and y not in records[0]:
        raise ChartError(f"y column not found: {y!r}")


def _save(fig, path: str | Path, dpi: int = 120) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return str(path)


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=GREY)
    ax.title.set_color("#111827")


def bar_chart(records, x, y, title, path, dpi=120) -> str:
    _validate(records, x, y)
    labels = [str(r[x]) for r in records]
    values = [float(r[y]) for r in records]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, values, color=BLUE)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _style(ax)
    return _save(fig, path, dpi)


def line_chart(records, x, y, title, path, dpi=120) -> str:
    _validate(records, x, y)
    labels = [str(r[x]) for r in records]
    values = [float(r[y]) for r in records]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(labels, values, color=BLUE, marker="o", linewidth=2)
    ax.fill_between(range(len(values)), values, color=LIGHT_BLUE, alpha=0.25)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _style(ax)
    return _save(fig, path, dpi)


def hist_chart(values, title, path, bins=10, dpi=120) -> str:
    if not values:
        raise ChartError("cannot chart an empty result")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist([float(v) for v in values], bins=bins, color=BLUE, edgecolor="white")
    ax.set_title(title)
    _style(ax)
    return _save(fig, path, dpi)


def scatter_chart(records, x, y, title, path, dpi=120) -> str:
    _validate(records, x, y)
    xs = [float(r[x]) for r in records]
    ys = [float(r[y]) for r in records]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(xs, ys, color=BLUE, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _style(ax)
    return _save(fig, path, dpi)
