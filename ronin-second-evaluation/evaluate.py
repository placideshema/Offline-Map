"""Evaluate the RoNIN LSTM on a Sensor Logger walk."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation, Slerp
import torch


def read_stream(walk, name):
    return (pd.read_csv(walk / (name + ".csv"))
            .sort_values("seconds_elapsed").drop_duplicates("seconds_elapsed"))


def interpolate(times, stream, columns):
    return np.column_stack([
        np.interp(times, stream.seconds_elapsed, stream[column])
        for column in columns
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walk", type=Path)
    parser.add_argument("checkpoint", type=Path,
                        help="Path to woodland-test/ronin_lstm_weights.pt")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.checkpoint.resolve().parent))
    from model import RouteLSTM

    acc, gyro, gravity, orientation = [
        read_stream(args.walk, name)
        for name in ("Accelerometer", "Gyroscope", "Gravity", "Orientation")
    ]
    streams = (acc, gyro, gravity, orientation)
    start = max(s.seconds_elapsed.iloc[0] for s in streams)
    stop = min(s.seconds_elapsed.iloc[-1] for s in streams)
    times = np.arange(start, stop, 1 / 200)
    xyz = ["x", "y", "z"]
    # The phone logs linear acceleration and downward gravity separately.
    specific_force = interpolate(times, acc, xyz) - interpolate(times, gravity, xyz)
    attitude = Slerp(
        orientation.seconds_elapsed,
        Rotation.from_quat(orientation[["qx", "qy", "qz", "qw"]]),
    )(times)
    features = np.column_stack([
        attitude.apply(interpolate(times, gyro, xyz)),
        attitude.apply(specific_force),
    ]).astype(np.float32)
    torch.set_num_threads(1)
    model = RouteLSTM()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        velocity = model(torch.from_numpy(features)[None])[0].numpy()
    path = cumulative_trapezoid(velocity, times, axis=0, initial=0)
    assert np.isfinite(path).all()

    gps = read_stream(args.walk, "Location")
    barometer = read_stream(args.walk, "Barometer")
    start = max(times[0], gps.seconds_elapsed.iloc[0], barometer.seconds_elapsed.iloc[0])
    end = min(times[-1], gps.seconds_elapsed.iloc[-1], barometer.seconds_elapsed.iloc[-1])
    evaluation_times = np.arange(start, end, 1.0)
    evaluation_times = np.r_[evaluation_times, end]
    pred = np.column_stack([np.interp(evaluation_times, times, axis) for axis in path.T])
    pred -= pred[0].copy()
    lat, lon = np.deg2rad(interpolate(evaluation_times, gps, ["latitude", "longitude"])).T
    reference = 6371000 * np.column_stack([
        (lon - lon[0]) * np.cos(lat[0]), lat - lat[0],
    ])
    height = interpolate(evaluation_times, barometer, ["relativeAltitude"]).ravel()
    height -= height[0]

    # Fit a single rotation for the shape comparison. No scale is fitted.
    u, _, vt = np.linalg.svd(pred.T @ reference)
    sign = np.linalg.det(u @ vt)
    rotation = u @ np.diag([1, sign]) @ vt
    aligned = pred @ rotation
    error = np.linalg.norm(aligned - reference, axis=1)

    def length(points):
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    stats = {
        "duration_s": float(end - start),
        "path_length_at_1hz_ronin_m": length(pred),
        "path_length_at_1hz_gps_m": length(reference),
        "raw_horizontal_rmse_m": float(np.sqrt(np.mean(np.sum((pred - reference)**2, axis=1)))),
        "rotation_only_horizontal_rmse_m": float(np.sqrt(np.mean(error**2))),
        "rotation_only_endpoint_error_m": float(error[-1]),
        "fitted_rotation_degrees": float(np.rad2deg(np.arctan2(rotation[0, 1], rotation[0, 0]))),
        "barometer_elevation_span_m": float(np.ptp(height)),
    }
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    pd.DataFrame({
        "seconds_elapsed": evaluation_times,
        "ronin_x_m": pred[:, 0], "ronin_y_m": pred[:, 1],
        "aligned_x_m": aligned[:, 0], "aligned_y_m": aligned[:, 1],
        "gps_east_m": reference[:, 0], "gps_north_m": reference[:, 1],
        "barometer_z_m": height, "rotation_only_error_m": error,
    }).to_csv(out / "trajectory.csv", index=False)

    fig, (map_ax, height_ax) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    map_ax.plot(*reference.T, label="Recorded GPS")
    map_ax.plot(*aligned.T, label="RoNIN rotated to GPS")
    for route in (reference, aligned):
        map_ax.scatter(*route[-1], marker="x", color="black")
    map_ax.scatter(0, 0, marker="o", color="black", s=15)
    map_ax.set(title="Horizontal path", xlabel="East (m)", ylabel="North (m)", aspect="equal")
    map_ax.legend()
    height_ax.plot(evaluation_times - start, height, color="#147b67")
    height_ax.set(title="Barometer", xlabel="Time (s)", ylabel="Relative elevation (m)")
    fig.savefig(out / "comparison.png", dpi=170)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
