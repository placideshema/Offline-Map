"""Replay chest-tuned RoNIN and join its horizontal path with PINN elevation."""

import argparse
import json
from pathlib import Path
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def read_sensor(walk, name, fields):
    rows = np.genfromtxt(walk / f"{name}.csv", delimiter=",", names=True)
    columns = np.column_stack([rows["seconds_elapsed"], *[rows[field] for field in fields]])
    columns = columns[np.isfinite(columns).all(axis=1)]
    columns = columns[np.argsort(columns[:, 0], kind="stable")]
    return columns[np.r_[np.diff(columns[:, 0]) != 0, True]]


def sensorlogger_streams(walk):
    axes = ("x", "y", "z")
    linear = read_sensor(walk, "Accelerometer", axes)
    gravity = read_sensor(walk, "Gravity", axes)
    gyro = read_sensor(walk, "Gyroscope", axes)
    attitude = read_sensor(walk, "Orientation", ("qx", "qy", "qz", "qw"))
    if len(gravity) < 2:
        raise ValueError("Gravity stream needs at least two readings")
    t = linear[:, 0]
    right = np.searchsorted(gravity[:, 0], t)
    nearest = np.minimum(np.abs(t - gravity[right.clip(0, len(gravity) - 1), 0]),
                         np.abs(t - gravity[(right - 1).clip(0), 0]))
    inside = (t >= gravity[0, 0]) & (t <= gravity[-1, 0]) & (nearest <= 0.05)
    linear = linear[inside]
    g = np.column_stack([np.interp(linear[:, 0], gravity[:, 0], values)
                         for values in gravity[:, 1:].T])
    # The Sensor Logger gravity vector points down. RoNIN expects specific force,
    # which includes the upward acceleration measured by a stationary sensor.
    linear[:, 1:] -= g
    streams = {"acce": linear, "gyro": gyro, "game_rv": attitude}
    if any(len(rows) < 2 for rows in streams.values()):
        raise ValueError("Each required IMU stream needs at least two valid samples")
    for rows in streams.values():
        rows[:, 0] = np.round(rows[:, 0] * 1e9)
    return streams


def combine(times, xy, horizontal_span, vertical):
    output = []
    for h_id in np.unique(horizontal_span):
        horizontal = np.flatnonzero(horizontal_span == h_id)
        for v_id in np.unique(vertical["span"]):
            height = vertical[vertical["span"] == v_id]
            selected = horizontal[(times[horizontal] >= height["time_s"][0])
                                  & (times[horizontal] <= height["time_s"][-1])]
            if len(selected) < 2:
                continue
            z = np.interp(times[selected], height["time_s"], height["pinn_z_m"])
            local = np.column_stack([xy[selected], z])
            local -= local[0].copy()
            output.append(np.column_stack([times[selected], np.full(len(selected), len(output)), local]))
    if not output:
        raise ValueError("The horizontal and vertical replays have no common continuous interval")
    return np.vstack(output)


def save_plot(output, rows, name):
    fig = plt.figure(figsize=(11, 5), layout="constrained")
    route = fig.add_subplot(121, projection="3d")
    elevation = fig.add_subplot(122)
    for span in np.unique(rows[:, 1]):
        time, _, x, y, z = rows[rows[:, 1] == span].T
        line, = route.plot(x, y, z)
        route.scatter(x[0], y[0], z[0], color=line.get_color(), marker="o")
        route.scatter(x[-1], y[-1], z[-1], color=line.get_color(), marker="x")
        elevation.plot(time, z, color=line.get_color())
    route.set(title="Local 3D path", xlabel="Local x (m)", ylabel="Local y (m)",
              zlabel="Relative elevation (m)")
    elevation.set(title="80% physics PINN elevation on shared timestamps",
                  xlabel="Recording time (s)", ylabel="Relative elevation (m)")
    fig.suptitle(f"{name.capitalize()} walk · chest-tuned RoNIN + vertical PINN")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walk", type=Path)
    parser.add_argument("horizontal_package", type=Path)
    parser.add_argument("vertical_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.horizontal_package.resolve()))
    from horizontal_model import integrate, load_model, predict, prepare

    torch.set_num_threads(2)
    model, config = load_model(args.horizontal_package / "horizontal_model.pt")
    streams = sensorlogger_streams(args.walk)
    config = replace(config, accel_hz=float(1e9 / np.median(np.diff(streams["acce"][:, 0]))))
    samples = prepare(streams, config)
    starts, velocity = predict(model, samples)
    middle = samples.midpoint(starts)
    horizontal_span = samples.span[starts]
    xy = integrate(middle, horizontal_span, velocity)
    times = middle + samples.origin_ns * 1e-9
    vertical = np.genfromtxt(args.vertical_csv, delimiter=",", names=True)
    rows = combine(times, xy, horizontal_span, vertical)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out_dir / "path.csv", rows, delimiter=",", comments="",
               header="seconds_elapsed,span,x_m,y_m,z_m", fmt=["%.6f", "%d", "%.6f", "%.6f", "%.6f"])
    save_plot(args.out_dir / "path.png", rows, args.walk.name)
    spans = np.unique(rows[:, 1])
    distance = sum(np.linalg.norm(np.diff(rows[rows[:, 1] == span, 2:4], axis=0), axis=1).sum()
                   for span in spans)
    metrics = {
        "horizontal_estimates": len(times), "combined_estimates": len(rows), "spans": len(spans),
        "start_seconds_elapsed": float(rows[0, 0]), "end_seconds_elapsed": float(rows[-1, 0]),
        "horizontal_distance_m": float(distance), "vertical_span_m": float(np.ptp(rows[:, 4])),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
