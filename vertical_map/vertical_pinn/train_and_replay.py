"""Train a pressure-constrained vertical residual network and replay held-out walks."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


SCALE = 287.05 * 288.15 / 9.80665
LAGS = (1, 3, 10)
PHYSICS_LOSS_WEIGHT = 4.0  # Four parts physics to one part reference data.


def pressure_windows(times, pressure, reference=None):
    order = np.argsort(times, kind="stable")
    times, pressure = times[order], pressure[order]
    valid = np.isfinite(times) & np.isfinite(pressure) & (pressure > 0)
    times, pressure = times[valid], pressure[valid]
    grid = np.arange(np.ceil(times[0]), np.floor(times[-1]) + 1)
    if reference is not None:
        rt, rz = reference
        grid = grid[(grid >= rt[0]) & (grid <= rt[-1])]
    indices = np.searchsorted(times, grid, side="right") - 1
    pressure_z = SCALE * np.log(pressure[0] / pressure[indices])
    fresh = (grid - times[indices]) <= 1.25
    if reference is not None:
        right = np.searchsorted(rt, grid).clip(1, len(rt) - 1)
        fresh &= ((rt[right] - rt[right - 1]) <= 0.1)
        reference_z = np.interp(grid, rt, rz)
        fresh &= np.isfinite(reference_z)
    end = np.arange(max(LAGS), len(grid))
    fresh_count = np.r_[0, np.cumsum(~fresh)]
    end = end[fresh_count[end + 1] == fresh_count[end - max(LAGS)]]
    x = np.column_stack([pressure_z[end] - pressure_z[end - lag] for lag in LAGS])
    truth = None if reference is None else reference_z[end] - reference_z[end - 1]
    if truth is not None:
        valid = np.abs(truth) <= 2
        end, x, truth = end[valid], x[valid], truth[valid]
    return grid[end], x, truth


def archive_examples(archive, count):
    examples = []
    with ZipFile(archive) as source:
        names = sorted(name for name in source.namelist() if name.endswith("/data.hdf5"))
        subjects = set()
        for name in names:
            participant = name.split("_", 1)[0]
            if participant in subjects:
                continue
            meta = json.loads(source.read(name.replace("data.hdf5", "info.json")))
            with h5py.File(io.BytesIO(source.read(name)), "r") as recording:
                stamps = recording["synced/time"][meta["start_frame"]:]
                z = recording["pose/tango_pos"][meta["start_frame"]:, 2]
                if "raw/tango/pressure" not in recording:
                    continue
                pressure = recording["raw/tango/pressure"][:, :2]
            offset = int(meta["tango_reference_time"]) - int(meta["imu_reference_time"])
            times = (pressure[:, 0] - offset) * 1e-9 + meta["imu_time_offset"]
            if not len(times) or len(stamps) < 2:
                continue
            times, features, target = pressure_windows(times, pressure[:, 1], (stamps, z))
            if len(times) < 30:
                continue
            examples.append((name.split("/")[0], times, features, target))
            subjects.add(participant)
            if len(examples) == count:
                break
    return examples


class VerticalResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(nn.Linear(len(LAGS), 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, features):
        return features[:, 0] + self.correction(features).squeeze(-1)


def fit(examples):
    features = torch.as_tensor(np.concatenate([row[2] for row in examples]), dtype=torch.float32)
    reference = torch.as_tensor(np.concatenate([row[3] for row in examples]), dtype=torch.float32)
    torch.manual_seed(42)
    model = VerticalResidual()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.SmoothL1Loss(beta=0.1)
    for _ in range(25):
        for ids in torch.randperm(len(features)).split(128):
            prediction = model(features[ids])
            supervised = loss(prediction, reference[ids])
            physics = loss(prediction, features[ids, 0])
            optimizer.zero_grad()
            (supervised + PHYSICS_LOSS_WEIGHT * physics).backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, features):
    return model(torch.as_tensor(features, dtype=torch.float32)).numpy()


def metrics(model, examples):
    squared_errors = {"pressure": [], "pinn": []}
    for _, times, features, target in examples:
        for name, delta in (("pressure", features[:, 0]), ("pinn", predict(model, features))):
            residual = delta - target
            spans = np.split(residual, np.flatnonzero(np.diff(times) != 1) + 1)
            for span in spans:
                if len(span) >= 30:
                    summed = np.r_[0, np.cumsum(span)]
                    squared_errors[name].extend((summed[30:] - summed[:-30]) ** 2)
    if not squared_errors["pressure"]:
        raise ValueError("No contiguous 30-second reference intervals")
    return {name: float(np.sqrt(np.mean(errors))) for name, errors in squared_errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("walks", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = sum((archive_examples(args.archive_dir / f"train_dataset_{part}.zip", 6)
                 for part in (1, 2)), [])
    test = archive_examples(args.archive_dir / "unseen_subjects_test_set.zip", 6)
    if not train or not test or {row[0].split("_")[0] for row in train} & {
            row[0].split("_")[0] for row in test}:
        raise ValueError("Training and test recordings must come from separate participants")
    model = fit(train)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "vertical-residual.pt")
    summary = {"training_recordings": [row[0] for row in train],
               "archive_test_recordings": [row[0] for row in test],
               "archive_30s_elevation_change_rmse_m": metrics(model, test),
               "physics_loss_weight": PHYSICS_LOSS_WEIGHT,
               "physics_share": PHYSICS_LOSS_WEIGHT / (1 + PHYSICS_LOSS_WEIGHT),
               "walks_without_reference": {}}
    fig, axes = plt.subplots(len(args.walks), 1, figsize=(9, 2.7 * len(args.walks)),
                             squeeze=False, layout="constrained")
    for walk, ax in zip(args.walks, axes[:, 0]):
        data = np.genfromtxt(walk / "Barometer.csv", delimiter=",", names=True)
        time, features, _ = pressure_windows(data["seconds_elapsed"], data["pressure"])
        predicted = predict(model, features)
        rows = []
        for span, ids in enumerate(np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) != 1) + 1)):
            if not len(ids):
                continue
            t = np.r_[time[ids[0]] - 1, time[ids]]
            physics = np.r_[0, np.cumsum(features[ids, 0])]
            pinn = np.r_[0, np.cumsum(predicted[ids])]
            rows.append(np.column_stack([t, np.full(len(t), span), physics, pinn]))
            ax.plot(t, physics, color="#126958", label="Pressure baseline" if span == 0 else None)
            ax.plot(t, pinn, color="#c05a2a", label="Physics-informed network" if span == 0 else None)
        profile = np.vstack(rows)
        np.savetxt(args.out_dir / f"{walk.name}-vertical.csv", profile, delimiter=",",
                   header="time_s,span,pressure_z_m,pinn_z_m", comments="",
                   fmt=["%.6f", "%d", "%.6f", "%.6f"])
        summary["walks_without_reference"][walk.name] = {
            "spans": len(rows), "pressure_range_m": float(np.ptp(profile[:, 2])),
            "pinn_range_m": float(np.ptp(profile[:, 3])),
        }
        ax.set(title=walk.name.capitalize(), ylabel="Relative height (m)")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Recording time (s)")
    fig.savefig(args.out_dir / "comparison.png", dpi=160)
    plt.close(fig)
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
