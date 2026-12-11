# Local 3D walking path

Run from the Offline-Map repository with Python, NumPy, pandas, SciPy, and Matplotlib installed.

```sh
python3 path3d/build_path.py second --out-dir path3d/results/second
```

The script reads Accelerometer.csv, Orientation.csv, and Barometer.csv from a chest-held phone recording. It assumes the screen faces the direction of travel and uses a fixed step length of 0.70 m by default. Use `--step-length` to supply a measured step length in meters.

`path.csv` contains elapsed time in seconds and local x, y, and z in meters. The first usable step defines positive x, and positive y points left of that direction. Each detected step advances the horizontal path. Barometer readings supply elevation relative to the first common timestamp, including during stops. `path.png` shows the 3D path and elevation profile. The local coordinates can be rotated and translated by a later map-matching stage.

## Split into overlapping segments

```sh
python3 path3d/split_path.py path3d/results/second/path.csv --out-dir path3d/results/second
```

The splitter measures cumulative distance along the horizontal path. By default, it creates 100 m windows starting every 80 m and keeps a shorter final window when needed to cover the end of the walk. Use `--length` and `--overlap` to change those distances.

`segment-index.csv` lists each window's start and end distances and timestamps. `segments.csv` contains the original local x, y, z coordinates and walk timestamps, grouped by segment ID, with distance from the start of each segment. Boundaries between logged samples are interpolated.
