"""Compare a one-time course calibration with continuous magnetic heading."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from evaluate import interpolate, read_stream


def compare(walk, output):
    acceleration, orientation, magnetometer, location = [
        read_stream(walk, name)
        for name in ("Accelerometer", "Orientation", "Magnetometer", "Location")
    ]
    start = max(stream.seconds_elapsed.iloc[0] for stream in
                (acceleration, orientation, magnetometer, location))
    end = min(stream.seconds_elapsed.iloc[-1] for stream in
              (acceleration, orientation, magnetometer, location))
    rate = 100
    t = np.arange(start, end, 1 / rate)
    attitude = Slerp(orientation.seconds_elapsed, Rotation.from_quat(
        orientation[["qx", "qy", "qz", "qw"]]))(t)

    xyz = ["x", "y", "z"]
    vertical = attitude.apply(interpolate(t, acceleration, xyz))[:, 2]
    bandpass = butter(3, [0.7, 3.0], fs=rate, btype="bandpass", output="sos")
    peaks, _ = find_peaks(sosfiltfilt(bandpass, vertical),
                          distance=0.32 * rate, prominence=0.8)

    # Chest-held phone with the screen facing the walking direction.
    screen = attitude.apply([0, 0, 1])
    yaw = np.arctan2(screen[:, 1], screen[:, 0])
    north = attitude.apply(interpolate(t, magnetometer, xyz))
    magnetic_north = np.arctan2(north[:, 1], north[:, 0])
    magnetic_heading = np.exp(1j * (yaw - magnetic_north + np.pi / 2))
    # Average over the most recent second, preserving the wrap at north.
    def trailing_mean(values):
        return uniform_filter1d(values, size=rate, origin=(rate - 1) // 2,
                                mode="nearest")
    magnetic_heading = np.angle(trailing_mean(magnetic_heading.real)
                                + 1j * trailing_mean(magnetic_heading.imag))

    calibration_end = start + 15
    times = np.r_[np.arange(calibration_end, t[-1], 1.0), t[-1]]
    lat, lon = np.deg2rad(interpolate(np.r_[start, times], location,
                                     ["latitude", "longitude"])).T
    gps = 6371000 * np.column_stack([(lon - lon[1]) * np.cos(lat[1]), lat - lat[1]])
    initial_course = -gps[0]
    calibration_steps = peaks[t[peaks] <= calibration_end]
    if not len(calibration_steps) or np.linalg.norm(initial_course) < 5:
        raise ValueError(f"Insufficient movement for starting course in {walk.name}")
    initial_offset = (np.arctan2(initial_course[1], initial_course[0])
                      - np.angle(np.exp(1j * yaw[calibration_steps]).mean()))
    magnetic_offset = (np.arctan2(initial_course[1], initial_course[0])
                       - np.angle(np.exp(1j * magnetic_heading[calibration_steps]).mean()))
    gps = gps[1:]
    scoring_steps = peaks[t[peaks] > calibration_end]
    step_indices = np.searchsorted(t[scoring_steps], times, side="right")

    routes = {}
    metrics = {
        "starting_course_calibration_s": 15,
        "calibration_displacement_m": float(np.linalg.norm(initial_course)),
        "scored_steps": len(scoring_steps),
        "fixed_step_length_m": 0.70,
    }
    for name, heading in (
        ("initial_course", yaw + initial_offset),
        ("magnetic_heading", magnetic_heading + magnetic_offset),
        ("magnetic_uncalibrated", magnetic_heading),
    ):
        direction = heading[scoring_steps]
        steps = 0.70 * np.column_stack([np.cos(direction), np.sin(direction)])
        routes[name] = np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])[step_indices]
        error = np.linalg.norm(routes[name] - gps, axis=1)
        metrics[name] = {"rmse_m": float(np.sqrt(np.mean(error**2))),
                         "endpoint_m": float(error[-1])}

    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame(np.column_stack([times, gps, *routes.values()]), columns=[
        "seconds_elapsed", "gps_east_m", "gps_north_m", "initial_east_m",
        "initial_north_m", "magnetic_east_m", "magnetic_north_m",
        "magnetic_uncalibrated_east_m", "magnetic_uncalibrated_north_m",
    ]).to_csv(output / "trajectory.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    for path, label in [(gps, "Recorded GPS"),
                        (routes["initial_course"], "Starting course + orientation"),
                        (routes["magnetic_heading"], "Magnetic heading + starting calibration")]:
        line, = ax.plot(*path.T, label=label)
        ax.scatter(*path[-1], marker="x", color=line.get_color())
    ax.set(title=f"{walk.name.capitalize()} walk · scoring after 15 seconds",
           xlabel="East (m)", ylabel="North (m)", aspect="equal")
    ax.legend()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    print(walk.name, json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walks", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for walk in args.walks:
        compare(walk, args.out_dir / walk.name)
