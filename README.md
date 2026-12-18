# Growing graph forecasting baselines

Unified read-only PyTorch loading and masked multi-step evaluation for the five
frozen processed datasets.

## Data safety

The source directory is opened with NumPy read-only memory maps. The default is
`processed/` in the sibling `growing_graph_preprocessing` checkout. Pass
`--processed-root` when the datasets are stored separately.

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

Three baselines are included: parameter-free `LastValidBaseline`, direct shared
`ChannelIndependentLinear`, and residual-anchored `ChannelIndependentNLinear`.
The NLinear variant predicts changes relative to each node's last valid value;
its zero-residual initialization exactly reproduces LastValid.

For the formal comparison table, remove the pilot anchor cap and use a larger
optimization budget, for example:

```powershell
python run_baselines.py `
  --max-train-anchors 0 `
  --max-val-anchors 0 `
  --epochs 50 `
  --patience 8 `
  --batch-size 128
```

Tune epochs/patience on validation performance only. Test metrics must remain a
single final evaluation after model selection.

The residual baseline was also checked on HZMB with all 1,781 training anchors:

```powershell
python run_baselines.py --datasets hzmb `
  --max-train-anchors 0 --max-val-anchors 0 `
  --epochs 50 --patience 8 `
  --results-dir results\hzmb_nlinear_tuning
```

Validation-selected NLinear reduced HZMB normalized test MAE from `0.016145`
(LastValid) to `0.011891`; the separate report is retained under
`results/hzmb_nlinear_tuning/`.

Outputs:

- `results/baseline_summary.md`
- `results/baseline_metrics.json`
- `results/checkpoints/*_channel_linear.pt`
- `results/checkpoints/*_channel_nlinear.pt`

## HTU core model

The paper method is implemented as four deliberately small modules:

- `models/encoder.py`: mask-aware multi-scale history encoder and four-component
  history-sufficiency descriptor.
- `models/graph_updater.py`: prior/Top-K/exploration candidate generation plus
  optional chronological graph state.
- `models/utility_transfer.py`: directed utility estimation and reject-all-capable
  positive-value gating.
- `models/htu_forecaster.py`: M1--M4 assembly and a feature-level counterfactual
  prediction path.

`trainers/utility_trainer.py` jointly optimizes grouped masked forecasting loss
and explicit edge deletion/addition counterfactual utility supervision. The
default utility target uses detached empirical marginal loss reduction. Huber
calibrates the score to the marginal loss, and ranking adds an ordering term.
The positive gate learns its own scale. A node with no accepted edge receives
the last-value anchor and local linear forecast.

Minimal construction:

```python
from models.htu_forecaster import HTUForecaster
from trainers.utility_trainer import HTUTrainer, HTUTrainerConfig

model = HTUForecaster(
    lookback=L,
    horizon=H,
    gate_type="utility_relu",
    update_mode="selective_incremental",
)
trainer = HTUTrainer(
    model,
    config=HTUTrainerConfig(utility_loss_type="huber"),
)
metrics = trainer.train_step(batch, prior_adj=prior_adj)
```

Run the focused architecture checks with:

```powershell
python -m pytest tests/test_htu_core.py -q
```

Check PyTorch-visible GPUs and run the HTU training entry point:

```bash
python run_train.py --list-gpus
python run_train.py --dataset uci_electricity --protocol growth_stage \
  --models htu --utility-loss ranking --epochs 10 --batch-size 64 --device auto
```

`--device auto` selects the visible GPU with the most free memory when the query
is available. Use `--device cuda:0` to pin the job to the first visible device
or `--device cpu` for CPU runs. The automatic worker count is zero on Windows
and two on Linux. Reports go to `results/<dataset>_<protocol>/` by default.
