"""Plot the horizontal route and elevation profile for each walking segment."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing the path and segment CSVs")
    args = parser.parse_args()
    folder = args.folder
    path = pd.read_csv(folder / "path.csv")
    segments = pd.read_csv(folder / "segments.csv")
    index = pd.read_csv(folder / "segment-index.csv").set_index("segment_id")
    fig, (route, elevation) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    route.plot(path.x_m, path.y_m, color="#b6bec7", linewidth=4)
    palette = plt.get_cmap("tab10")
    for number, rows in segments.groupby("segment_id"):
        color = palette((number - 1) % 10)
        info = index.loc[number]
        route.plot(rows.x_m, rows.y_m, color=color, linewidth=1.7)
        start = rows.iloc[0]
        route.annotate(str(number), (start.x_m, start.y_m), xytext=(4, 4),
                       textcoords="offset points", fontsize=8,
                       bbox={"facecolor": "white", "edgecolor": color, "pad": 1.5})
        distance = info.start_distance_m + rows.segment_distance_m
        elevation.plot(distance, rows.z_m, color=color, linewidth=2)
        elevation.axvline(info.start_distance_m, color=color, alpha=0.3, linewidth=0.8)
    route.set(title="Horizontal route · labels mark segment starts", xlabel="Local x (m)",
              ylabel="Local y (m)", aspect="equal")
    elevation.set(title="Elevation along the walk", xlabel="Horizontal distance (m)",
                  ylabel="Relative elevation (m)")
    fig.suptitle(f"{folder.name.capitalize()} walk · {len(index)} segments")
    fig.savefig(folder / "segments-overview.png", dpi=170)
    plt.close(fig)

    groups = list(segments.groupby("segment_id"))
    for offset in range(0, len(groups), 4):
        page = groups[offset:offset + 4]
        fig = plt.figure(figsize=(10, 4.2 * ((len(page) + 1) // 2)), layout="constrained")
        for position, (number, rows) in enumerate(page, 1):
            ax = fig.add_subplot((len(page) + 1) // 2, 2, position, projection="3d")
            ax.plot(rows.x_m, rows.y_m, rows.z_m, color=palette((number - 1) % 10))
            for endpoint, marker in [(rows.iloc[0], "o"), (rows.iloc[-1], "x")]:
                ax.scatter(endpoint.x_m, endpoint.y_m, endpoint.z_m, color="black", marker=marker)
            info = index.loc[number]
            ax.set(title=f"Segment {number} · {info.start_distance_m:g}–{info.end_distance_m:g} m",
                   xlabel="Local x (m)", ylabel="Local y (m)", zlabel="Elevation (m)")
        fig.suptitle(f"{folder.name.capitalize()} walk · circle marks start, × marks end")
        fig.savefig(folder / f"segments-3d-{offset // 4 + 1:02d}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
