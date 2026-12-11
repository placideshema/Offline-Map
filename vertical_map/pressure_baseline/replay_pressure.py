"""Replay relative elevation from raw barometric pressure on existing walks."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walks", nargs="+", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--temperature-c", type=float, default=15)
    args = parser.parse_args()
    temperature = args.temperature_c + 273.15
    if not np.isfinite(temperature) or temperature <= 0:
        parser.error("Temperature must be finite and above absolute zero")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(args.walks), 1, figsize=(8, 2.7 * len(args.walks)),
                             squeeze=False, layout="constrained")
    summary = []
    for walk, ax in zip(args.walks, axes[:, 0]):
        data = pd.read_csv(walk / "Barometer.csv").sort_values("seconds_elapsed")
        data = data.drop_duplicates("seconds_elapsed")
        time = data.seconds_elapsed.to_numpy()
        pressure = data.pressure.to_numpy()
        if len(time) < 2 or not np.isfinite(time).all() or not (
                np.isfinite(pressure) & (pressure > 0)).all():
            raise ValueError(f"{walk.name}: need valid timestamps and positive pressure")
        physics = (287.05 * temperature / 9.80665) * np.log(pressure[0] / pressure)
        phone = data.relativeAltitude.to_numpy()
        phone -= phone[0]
        data = data.assign(physics_z_m=physics, phone_z_m=phone)
        data[["seconds_elapsed", "pressure", "physics_z_m", "phone_z_m"]].to_csv(
            args.out_dir / f"{walk.name}-vertical.csv", index=False)
        ax.plot(time - time[0], phone, color="#999da3", lw=3, label="Phone relative altitude")
        ax.plot(time - time[0], physics, color="#126958", ls="--", label="Pressure equation")
        ax.set(title=walk.name.capitalize(), ylabel="Relative elevation (m)")
        summary.append({"walk": walk.name, "samples": len(time),
                        "elevation_span_m": np.ptp(physics), "end_z_m": physics[-1],
                        "difference_from_phone_rmse_m": np.sqrt(np.nanmean((physics - phone)**2))})

    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Elapsed time (s)")
    fig.savefig(args.out_dir / "vertical-profiles.png", dpi=160)
    plt.close(fig)
    results = pd.DataFrame(summary)
    results.to_csv(args.out_dir / "summary.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
