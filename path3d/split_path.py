"""Split a 3D walking path into overlapping windows by horizontal distance."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PATH_COLUMNS = ["time_s", "x_m", "y_m", "z_m"]
TOLERANCE_M = 1e-8


def split_path(path, length, overlap):
    samples = path[PATH_COLUMNS].to_numpy(dtype=float)
    if len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError("Path needs at least two finite samples")
    if np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError("Path timestamps must be strictly increasing")

    steps = np.linalg.norm(np.diff(samples[:, 1:3], axis=0), axis=1)
    distances = np.r_[0.0, np.cumsum(steps)]
    total = distances[-1]
    if total <= TOLERANCE_M:
        raise ValueError("Path has no horizontal movement to split")

    def boundary(distance):
        if distance <= TOLERANCE_M:
            return samples[0]
        if total - distance <= TOLERANCE_M:
            return samples[-1]
        upper = np.searchsorted(distances, distance - TOLERANCE_M)
        if abs(distances[upper] - distance) <= TOLERANCE_M:
            return samples[upper]
        lower = upper - 1
        fraction = (distance - distances[lower]) / (distances[upper] - distances[lower])
        return samples[lower] + fraction * (samples[upper] - samples[lower])

    segments = []
    summary = []
    for index, start in enumerate(np.arange(0, total, length - overlap), start=1):
        end = min(start + length, total)
        is_last = total - end <= TOLERANCE_M
        if is_last:
            end = total
        first_row, last_row = boundary(start), boundary(end)
        # Keep timestamps during stops, when elevation can change at a fixed x and y.
        inside = (samples[:, 0] > first_row[0]) & (samples[:, 0] < last_row[0])
        rows = np.vstack([first_row, samples[inside], last_row])
        segment = pd.DataFrame(rows, columns=PATH_COLUMNS)
        segment.insert(0, "segment_id", index)
        segment.insert(1, "segment_distance_m", np.r_[0, distances[inside] - start, end - start])
        segments.append(segment)
        summary.append({
            "segment_id": index,
            "start_distance_m": start,
            "end_distance_m": end,
            "length_m": end - start,
            "is_partial": end - start < length - TOLERANCE_M,
            "start_time_s": first_row[0],
            "end_time_s": last_row[0],
        })
        if is_last:
            break

    return pd.concat(segments, ignore_index=True), pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--length", type=float, default=100)
    parser.add_argument("--overlap", type=float, default=20)
    args = parser.parse_args()
    if not np.isfinite([args.length, args.overlap]).all() or not 0 <= args.overlap < args.length:
        parser.error("Require 0 <= --overlap < --length, both finite")

    segments, summary = split_path(pd.read_csv(args.path), args.length, args.overlap)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    segments.to_csv(args.out_dir / "segments.csv", index=False, float_format="%.9f")
    summary.to_csv(args.out_dir / "segment-index.csv", index=False, float_format="%.9f")
    print(f"{args.path.parent.name}: {len(summary)} segments, "
          f"last segment {summary.length_m.iloc[-1]:.1f} m")


if __name__ == "__main__":
    main()
