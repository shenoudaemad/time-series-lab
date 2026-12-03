# Time Series Lab (Holt-Winters from scratch + anomaly detection)

Two classic time-series tools implemented from scratch:

1. **Holt-Winters exponential smoothing** (additive seasonality; level, trend
   and seasonal recursions all hand-coded, hyperparameters picked by grid
   search on one-step-ahead CV error), benchmarked on the airline passengers
   dataset against a statsmodels log-SARIMA reference.
2. **Rolling z-score anomaly detection** on a synthetic server-metric stream
   with a daily cycle and injected spikes.

## Results — 24-month airline passengers forecast

| Model | Test RMSE | Test MAE |
|---|---|---|
| **Holt-Winters (scratch, alpha=0.1 beta=0.05 gamma=0.3)** | **37.2** | **28.0** |
| log-SARIMA (2,1,1)(1,1,1,12), statsmodels | 36.3 | 32.7 |

The scratch implementation matches a tuned SARIMA within one RMSE point.
(Modeling note encoded in the demo: on the raw series SARIMA sits near RMSE 72
because variance grows with the level — the log transform is the standard fix.)

![forecast](results/forecast.png)

## Results — anomaly detection

Synthetic metric (daily cycle + noise) with 4 injected anomalies at t = 120,
121, 250, 301: the rolling z-score detector (window 48, threshold 3.5) flags
**3 of 4** with **1 false positive** (during warm-up).

![anomalies](results/anomalies.png)

Full numbers in [results/metrics.json](results/metrics.json).

## Usage

```bash
pip install -r requirements.txt
python demo.py   # forecast benchmark + anomaly demo, writes results/
```

## Layout

- `src/holtwinters.py` — Holt-Winters class, one-step fitted replay, grid search
- `src/anomaly.py` — rolling z-score detector
- `demo.py` — airline benchmark vs statsmodels + synthetic anomaly demo

## License

MIT — see [LICENSE](LICENSE).
