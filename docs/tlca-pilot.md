# Local TLCA pilot

A small RGB detector returns a housing box and nine independent lamp states.
It keeps the pilot architecture and masked loss separate from the Lightning
training adapter. No data, labels, weights, or local run outputs are included.

## Manifest

Provide a JSON array. Each row has an `image` path relative to the manifest,
a `clip` identifier, a `split` of `train` or `test`, and `boxes`. Each box has a
half-open `xyxy` rectangle in pixels and nine `labels`, ordered as red/yellow/
green circle, red/yellow/green left arrow, and red/yellow/green right arrow.
Use `-1` for unknown, `0` for off, and `1` for on. Source images must be
1280×720; the fixed top-center crop is resized to 320×160. Training frames
must contain a labeled box inside the crop. Empty background cells without
annotations are ignored, not treated as negatives.

Use separate clips in train and test. This example is a localization and
attribute smoke test for partial annotations, not a COCO AP benchmark.

## Run

From the repository root, use an environment with the template's tracking
extra installed. Use matching CUDA Torch/TorchVision builds for `--device gpu`
or `--device cpu` in the CPU environment. The output directory must not exist.

```sh
python -m scripts.tlca_pilot \
  --manifest /path/to/local/manifest.json \
  --output logs/tlca-pilot-local \
  --tracking-db logs/mlflow/mlflow.db \
  --device gpu
```

Losses are logged at one-based epoch steps. Weights, per-box results, and
comparison images remain local. Serve the SQLite dashboard on localhost
only when working with private frames:
`mlflow ui --host 127.0.0.1 --backend-store-uri sqlite:///logs/mlflow/mlflow.db`.
