"""Plot voltage, current and temperature over time for a Panasonic 18650PF drive cycle.

Data: Kollmeyer, P. (2018). "Panasonic 18650PF Li-ion Battery Data",
Mendeley Data, V1, doi:10.17632/wykht8y7tg.1 (CC BY 4.0).
https://data.mendeley.com/datasets/wykht8y7tg/1

Each .mat file holds a `meas` struct with fields such as Time [s], Voltage [V],
Current [A], Battery_Temp_degC and Chamber_Temp_degC.

Usage:
    python scripts/plot_drive_cycle.py data/raw/25degC_US06_Pan18650PF.mat
    python scripts/plot_drive_cycle.py <file.mat> --out figures/us06.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "figures"

# Colors and inks from a validated, colorblind-safe categorical palette.
SERIES_1 = "#257de0"  # blue: the measured cell signal
SERIES_2 = "#f47230"  # orange: chamber (ambient) temperature
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def _field(meas, *names: str) -> np.ndarray | None:
    """Return the first matching field of the `meas` struct (case-insensitive)."""
    lookup = {f.lower(): f for f in meas._fieldnames}
    for name in names:
        key = lookup.get(name.lower())
        if key is not None:
            return np.asarray(getattr(meas, key), dtype=float).ravel()
    return None


def load_drive_cycle(path: Path) -> dict[str, np.ndarray | None]:
    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "meas" not in mat:
        raise KeyError(f"{path.name}: expected a 'meas' struct, found {list(mat)}")
    meas = mat["meas"]
    data = {
        "time_s": _field(meas, "Time"),
        "voltage_V": _field(meas, "Voltage"),
        "current_A": _field(meas, "Current"),
        "cell_temp_C": _field(meas, "Battery_Temp_degC"),
        "chamber_temp_C": _field(meas, "Chamber_Temp_degC"),
    }
    missing = [k for k in ("time_s", "voltage_V", "current_A", "cell_temp_C") if data[k] is None]
    if missing:
        raise KeyError(f"{path.name}: missing fields {missing}; has {meas._fieldnames}")
    return data


def plot_drive_cycle(data: dict, title: str, out_path: Path) -> Path:
    t_min = (data["time_s"] - data["time_s"][0]) / 60.0

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
    })
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)

    panels = [
        (axes[0], data["voltage_V"], "Voltage (V)"),
        (axes[1], data["current_A"], "Current (A)"),
        (axes[2], data["cell_temp_C"], "Temperature (°C)"),
    ]
    for ax, y, label in panels:
        ax.plot(t_min, y, color=SERIES_1, linewidth=1.0)
        ax.set_ylabel(label)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    # Current sign convention: positive = charge (regen), negative = discharge.
    axes[1].axhline(0, color=TEXT_SECONDARY, linewidth=0.6)

    temp_ax = axes[2]
    if data["chamber_temp_C"] is not None:
        temp_ax.plot(t_min, data["chamber_temp_C"], color=SERIES_2, linewidth=1.0)
        temp_ax.lines[0].set_label("Cell surface")
        temp_ax.lines[-1].set_label("Chamber")
        temp_ax.legend(frameon=False, loc="best", labelcolor=TEXT_PRIMARY)

    axes[-1].set_xlabel("Time (min)")
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.0, "Data: Kollmeyer, Panasonic 18650PF, Mendeley Data (CC BY 4.0)",
             ha="right", va="bottom", fontsize=7, color=TEXT_SECONDARY)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mat_file", type=Path, help="Panasonic 18650PF .mat drive-cycle file")
    parser.add_argument("--out", type=Path, help="output image (default: figures/<file stem>.png)")
    args = parser.parse_args()

    data = load_drive_cycle(args.mat_file)
    stem = args.mat_file.stem
    title = f"Panasonic 18650PF drive cycle: {stem.split(' ', 1)[-1].replace('_Pan18650PF', '').replace('_', ' ').replace('degC', ' °C')}"
    out = args.out or FIGURES_DIR / f"{stem.replace(' ', '_')}.png"
    print(f"Saved {plot_drive_cycle(data, title, out)}")


if __name__ == "__main__":
    main()
