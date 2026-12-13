# Growing graph forecasting baselines

Unified read-only PyTorch loading and masked multi-step evaluation for the five
frozen processed datasets.

## Data safety

The source directory is opened with NumPy read-only memory maps:

`E:\Projects_Python\immersed_tunnel\growing_graph_preprocessing\processed`

Normalization is performed only on per-sample copies. This project writes only
to its own `results/` directory.

## Run

```powershell
python -m pytest -q
python run_baselines.py
```

The default linear pilot fits two epochs on at most 1,024 deterministic,
evenly-spaced training anchors and validates on at most 512 anchors. Dataset
objects still expose every legal anchor, and every test anchor is evaluated.
Use `--max-train-anchors 0 --max-val-anchors 0` for exhaustive fitting.

Outputs:

- `results/baseline_summary.md`
- `results/baseline_metrics.json`
- `results/checkpoints/*_channel_linear.pt`
