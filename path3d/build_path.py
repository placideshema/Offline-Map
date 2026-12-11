"""Build a local 3D walking path from a chest-held Sensor Logger recording."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp


def read_stream(folder, name, columns):
    fields = ["seconds_elapsed", *columns]
    rows = pd.read_csv(folder / f"{name}.csv", usecols=fields)
    rows = rows.sort_values("seconds_elapsed").drop_duplicates("seconds_elapsed")
    if len(rows) < 2 or not np.isfinite(rows[fields].to_numpy()).all():
        raise ValueError(f"{name}.csv needs at least two finite samples")
    return rows


def build_path(folder, step_length):
    xyz = ["x", "y", "z"]
    quaternion = ["qx", "qy", "qz", "qw"]
    acceleration = read_stream(folder, "Accelerometer", xyz)
    orientation = read_stream(folder, "Orientation", quaternion)
    barometer = read_stream(folder, "Barometer", ["relativeAltitude"])
    streams = (acceleration, orientation, barometer)
    start = max(stream.seconds_elapsed.iloc[0] for stream in streams)
    end = min(stream.seconds_elapsed.iloc[-1] for stream in streams)
    if end - start < 1:
        raise ValueError("The three sensor streams need at least one overlapping second")

    rate = 100
    times = np.arange(start, end, 1 / rate)
    attitude = Slerp(orientation.seconds_elapsed, Rotation.from_quat(
        orientation[quaternion].to_numpy()))(times)
    device_acceleration = np.column_stack([
        np.interp(times, acceleration.seconds_elapsed, acceleration[axis])
        for axis in xyz
    ])
    vertical = attitude.apply(device_acceleration)[:, 2]
    bandpass = butter(3, [0.7, 3.0], fs=rate, btype="bandpass", output="sos")
    peaks, _ = find_peaks(sosfiltfilt(bandpass, vertical),
                          distance=0.32 * rate, prominence=0.8)

    # The upright chest-held phone's screen normal approximates walking direction.
    forward = attitude[peaks].apply([0, 0, 1])[:, :2] if len(peaks) else np.empty((0, 2))
    usable = np.linalg.norm(forward, axis=1) > 0.1
    peaks = peaks[usable]
    forward = forward[usable]
    bearing = np.arctan2(forward[:, 1], forward[:, 0])
    # Define local +x by the first usable step. Positive y points to its left.
    heading = bearing - bearing[:1]
    increments = step_length * np.column_stack([np.cos(heading), np.sin(heading)])
    xy = np.vstack([np.zeros(2), np.cumsum(increments, axis=0)])
    step_times = np.r_[start, times[peaks]]
    # Include barometer timestamps so elevation changes during stops remain visible.
    pressure_times = barometer.seconds_elapsed.to_numpy()
    row_times = np.union1d(np.r_[step_times, end],
                           pressure_times[(pressure_times > start) & (pressure_times < end)])
    step_index = np.searchsorted(step_times, row_times, side="right") - 1
    altitude = np.interp(row_times, pressure_times, barometer.relativeAltitude)
    return pd.DataFrame({
        "time_s": row_times - start,
        "x_m": xy[step_index, 0],
        "y_m": xy[step_index, 1],
        "z_m": altitude - altitude[0],
    }), len(peaks), int((~usable).sum())


def save_plot(path, output, walk_name):
    fig = plt.figure(figsize=(10, 4.8), layout="constrained")
    route = fig.add_subplot(1, 2, 1, projection="3d")
    route.plot(path.x_m, path.y_m, path.z_m, color="#20638a")
    for index, label in [(0, "Start"), (-1, "End")]:
        point = path.iloc[index]
        route.scatter(point.x_m, point.y_m, point.z_m, label=label)
    route.set(title=f"{walk_name.capitalize()} walk", xlabel="Local x (m)",
              ylabel="Local y (m)", zlabel="Relative elevation (m)")
    route.legend()
    profile = fig.add_subplot(1, 2, 2)
    profile.plot(path.time_s, path.z_m, color="#147b67")
    profile.set(title="Elevation profile", xlabel="Time (s)", ylabel="Relative elevation (m)")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walk", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--step-length", type=float, default=0.70)
    args = parser.parse_args()
    if not np.isfinite(args.step_length) or args.step_length <= 0:
        parser.error("--step-length must be a positive finite number")

    path, steps, skipped = build_path(args.walk, args.step_length)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path.to_csv(args.out_dir / "path.csv", index=False)
    save_plot(path, args.out_dir / "path.png", args.walk.name)
    print(f"{args.walk.name}: {steps} steps, {skipped} unusable headings, "
          f"{steps * args.step_length:.1f} m horizontal distance, "
          f"{path.z_m.max() - path.z_m.min():.1f} m elevation span")


if __name__ == "__main__":
    main()
