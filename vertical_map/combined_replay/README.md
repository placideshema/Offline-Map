# Combined horizontal and vertical replay

Run from the Offline-Map repository with Python 3.12 and the dependencies from the shared horizontal model, plus Matplotlib. Extract `vertical_map/horizontal_model_share.zip` into a temporary directory so it contains `horizontal_model_share/horizontal_model.py` and its checkpoint.

```sh
python vertical_map/combined_replay/combine_walk.py second \
  /path/to/extracted/horizontal_model_share \
  vertical_map/vertical_pinn/results-physics80/second-vertical.csv \
  --out-dir vertical_map/combined_replay/second
```

The adapter uses the Sensor Logger quaternion as the gravity-aligned attitude input and reconstructs acceleration including gravity from the linear acceleration and gravity streams. The shared horizontal checkpoint was trained on Android Tango inputs. The replay is a test of transferring it to this phone recording.

`path.csv` records a point at each RoNIN window midpoint within a continuous PINN elevation span. Elevation is interpolated retrospectively between adjacent PINN samples. Coordinates are local, with a separate zero origin for each shared span. `seconds_elapsed` stays on the Sensor Logger clock. The script uses no location log.
