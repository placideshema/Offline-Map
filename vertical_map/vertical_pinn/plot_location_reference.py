"""Overlay recorded phone location altitude on existing vertical model replays."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the original replay CSVs")
    parser.add_argument("walks", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(args.walks), 1, figsize=(10, 3 * len(args.walks)),
                             squeeze=False, layout="constrained")
    for walk, ax in zip(args.walks, axes[:, 0]):
        replay = np.genfromtxt(args.results / f"{walk.name}-vertical.csv", delimiter=",", names=True)
        location = np.genfromtxt(walk / "Location.csv", delimiter=",", names=True)
        usable = (np.isfinite(location["seconds_elapsed"])
                  & np.isfinite(location["altitudeAboveMeanSeaLevel"])
                  & np.isfinite(location["verticalAccuracy"])
                  & (location["verticalAccuracy"] >= 0))
        location = location[usable]
        location.sort(order="seconds_elapsed")
        times, indices = np.unique(location["seconds_elapsed"], return_index=True)
        altitude = location["altitudeAboveMeanSeaLevel"][indices]
        accuracy = location["verticalAccuracy"][indices]
        if len(times) < 2:
            raise ValueError(f"{walk.name}: at least two valid location altitude readings are required")

        output = []
        shown = False
        for span in np.unique(replay["span"]):
            rows = replay[replay["span"] == span]
            time = rows["time_s"]
            ax.plot(time, rows["pressure_z_m"], color="#147461",
                    label="Pressure equation" if not shown else None)
            ax.plot(time, rows["pinn_z_m"], color="#bb5928",
                    label="Physics-informed network" if not shown else None)
            origin = np.interp(time[0], times, altitude, left=np.nan, right=np.nan)
            reference = np.interp(time, times, altitude, left=np.nan, right=np.nan) - origin
            vertical_accuracy = np.interp(time, times, accuracy, left=np.nan, right=np.nan)
            ax.plot(time, reference, color="#254a80", linestyle="--",
                    label="Phone location altitude" if not shown else None)
            output.append(np.column_stack([time, rows["span"], rows["pressure_z_m"],
                                           rows["pinn_z_m"], reference, vertical_accuracy]))
            shown = True
        table = np.vstack(output)
        if not np.isfinite(table[:, 4]).any():
            raise ValueError(f"{walk.name}: location altitude does not cover the replay origin")
        np.savetxt(args.out_dir / f"{walk.name}-vertical-with-reference.csv", table, delimiter=",",
                   header="time_s,span,pressure_z_m,pinn_z_m,location_z_m,location_vertical_accuracy_m",
                   fmt=["%.6f", "%d", "%.6f", "%.6f", "%.6f", "%.6f"], comments="")
        ax.set(title=walk.name.capitalize(), ylabel="Relative elevation (m)")
        ax.grid(axis="y", alpha=0.22)
        print(f"{walk.name}: {np.isfinite(table[:, 4]).sum()} of {len(table)} rows with reference")
    axes[0, 0].legend(loc="best")
    axes[-1, 0].set_xlabel("Recording time (s)")
    fig.savefig(args.out_dir / "comparison-with-location-reference.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
