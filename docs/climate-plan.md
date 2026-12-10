# Climate and weather project (placeholder)

Goal: train a gridded weather or climate model with the same machinery as agent_trace: `ddplab.trainer`, group-aware and time-aware splits, CIs on every metric, Kaggle for GPU runs.

## Decide before writing code

- **Task:** short-range forecasting, downscaling, or nowcasting. Pick one; each needs different data and metrics.
- **Data:** candidates are ERA5 reanalysis and the WeatherBench 2 benchmark. Check current access terms, size and license first, and whether a subset fits in Kaggle's disk and session limits.
- **Splits:** by time only, with a gap longer than the forecast horizon. Random splits of nearby time steps leak badly.
- **Baselines that must be beaten:** persistence and climatology. A model that does not beat them is not forecasting anything.
- **Metrics:** RMSE and anomaly correlation per variable and lead time, reported with intervals from block bootstrap over time.
- **DDP angle:** data is large and the model is modest, which is where data parallelism helps. Mind the data loader: gridded data is I/O heavy.

Create `src/ddplab/climate/` modules only when this plan has answers.
