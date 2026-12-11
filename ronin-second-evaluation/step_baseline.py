"""Compare fixed-stride step odometry with RoNIN on the same GPS timestamps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from evaluate import interpolate, read_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walk", type=Path)
    parser.add_argument("--stride", type=float, default=0.70, help="Meters per step")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(out / "trajectory.csv")
    scored_times = comparison.seconds_elapsed.to_numpy()
    gps = comparison[["gps_east_m", "gps_north_m"]].to_numpy()
    ronin = comparison[["aligned_x_m", "aligned_y_m"]].to_numpy()

    acceleration = read_stream(args.walk, "Accelerometer")
    orientation = read_stream(args.walk, "Orientation")
    start = max(acceleration.seconds_elapsed.iloc[0], orientation.seconds_elapsed.iloc[0])
    stop = min(acceleration.seconds_elapsed.iloc[-1], orientation.seconds_elapsed.iloc[-1])
    rate = 100
    times = np.arange(start, stop, 1 / rate)
    attitude = Slerp(
        orientation.seconds_elapsed,
        Rotation.from_quat(orientation[["qx", "qy", "qz", "qw"]]),
    )(times)
    vertical = attitude.apply(interpolate(times, acceleration, ["x", "y", "z"]))[:, 2]
    filtered = sosfiltfilt(butter(3, [0.7, 3.0], fs=rate, btype="bandpass", output="sos"), vertical)
    peaks, _ = find_peaks(filtered, distance=0.32 * rate, prominence=0.8)
    peaks = peaks[(times[peaks] > scored_times[0]) & (times[peaks] <= scored_times[-1])]

    # Use the top edge for a flat phone and the screen normal for an upright phone.
    top = attitude.apply([0, 1, 0])[:, :2]
    normal = attitude.apply([0, 0, 1])[:, :2]
    heading_axis = "device top" if np.median(np.linalg.norm(top, axis=1)) >= 0.7 else "screen normal"
    heading = (top if heading_axis == "device top" else normal)[peaks]
    magnitude = np.linalg.norm(heading, axis=1)
    heading = np.divide(heading, magnitude[:, None], out=np.zeros_like(heading),
                        where=magnitude[:, None] > 0.1)
    steps = np.vstack([np.zeros(2), np.cumsum(args.stride * heading, axis=0)])
    path = steps[np.searchsorted(times[peaks], scored_times, side="right")]

    u, _, vt = np.linalg.svd(path.T @ gps)
    aligned = path @ u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    error = np.linalg.norm(aligned - gps, axis=1)
    stats = {
        "detected_steps": len(peaks),
        "steps_with_unusable_heading": int(np.count_nonzero(magnitude <= 0.1)),
        "stride_m": args.stride,
        "heading_axis": heading_axis,
        "path_length_m": float(args.stride * np.count_nonzero(magnitude > 0.1)),
        "rotation_only_horizontal_rmse_m": float(np.sqrt(np.mean(error**2))),
        "rotation_only_endpoint_error_m": float(error[-1]),
    }
    (out / "step-metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    comparison.assign(step_x_m=path[:, 0], step_y_m=path[:, 1],
                      step_aligned_x_m=aligned[:, 0], step_aligned_y_m=aligned[:, 1],
                      step_error_m=error).to_csv(out / "step-trajectory.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    for points, label in [(gps, "Recorded GPS"), (ronin, "RoNIN"), (aligned, "Step and heading")]:
        line, = ax.plot(*points.T, label=label)
        ax.scatter(*points[-1], color=line.get_color(), marker="x")
    ax.set(title="Second walk · one fitted rotation per estimate",
           xlabel="East (m)", ylabel="North (m)", aspect="equal")
    ax.legend()
    fig.savefig(out / "step-comparison.png", dpi=170)
    plt.close(fig)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
