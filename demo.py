"""Holt-Winters (scratch) vs ARIMA (statsmodels) on airline passengers + anomaly detection."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.anomaly import rolling_zscore
from src.holtwinters import HoltWinters, grid_search

os.makedirs("results", exist_ok=True)
df = pd.read_csv("airline-passengers.csv")
y = df['"Passengers"'].values.astype(float) if '"Passengers"' in df else df.iloc[:, 1].values.astype(float)
n_test = 24
train, test = y[:-n_test], y[-n_test:]

params, cv_rmse = grid_search(train, 12)
print(f"best Holt-Winters params {params} (one-step CV RMSE {cv_rmse:.2f})")
hw = HoltWinters(12, *params).fit(train)
fc_hw = hw.forecast(n_test)
rmse_hw = float(np.sqrt(((test - fc_hw) ** 2).mean()))
mae_hw = float(np.abs(test - fc_hw).mean())

# SARIMA on the log series: variance grows with level, so raw-series ARIMA
# sits near RMSE 72; log-transform is the standard fix.
arima = ARIMA(np.log(train), order=(2, 1, 1), seasonal_order=(1, 1, 1, 12)).fit()
fc_ar = np.exp(np.asarray(arima.forecast(n_test)))
rmse_ar = float(np.sqrt(((test - fc_ar) ** 2).mean()))
mae_ar = float(np.abs(test - fc_ar).mean())
print(f"Holt-Winters: RMSE={rmse_hw:.2f} MAE={mae_hw:.2f} | ARIMA: RMSE={rmse_ar:.2f} MAE={mae_ar:.2f}")

fig, ax = plt.subplots(figsize=(10, 4.5))
idx = np.arange(len(y))
ax.plot(idx[:-n_test], train, label="train", color="steelblue")
ax.plot(idx[-n_test:], test, label="test", color="black")
ax.plot(idx[-n_test:], fc_hw, "--", label=f"Holt-Winters (scratch) RMSE={rmse_hw:.1f}", color="tomato")
ax.plot(idx[-n_test:], fc_ar, ":", label=f"log-SARIMA (statsmodels) RMSE={rmse_ar:.1f}", color="green")
ax.axvline(idx[-n_test], color="gray", lw=0.8)
ax.legend(); ax.grid(True); ax.set_title("Airline passengers: 24-month forecast")
ax.set_xlabel("months since 1949-01"); ax.set_ylabel("passengers (thousands)")
fig.tight_layout(); fig.savefig("results/forecast.png", dpi=110)

# anomaly detection on synthetic server metrics
rng = np.random.default_rng(0)
n = 400
t = np.arange(n)
metric = 50 + 8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.5, n)  # daily cycle
spikes = [120, 121, 250, 301]
metric[spikes] += [35, 30, -25, 40]
z, flags = rolling_zscore(metric, window=48, thr=3.5)
found = set(np.where(flags)[0])
tp = len(found & set(spikes))
fp = len(found - set(spikes))
print(f"anomalies: injected {len(spikes)}, detected {sorted(found)}, tp={tp} fp={fp}")

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(t, metric)
axes[0].scatter(t[flags], metric[flags], color="red", zorder=5, label="detected")
axes[0].scatter(t[spikes], metric[spikes], facecolors="none", edgecolors="green", s=90, label="injected")
axes[0].legend(); axes[0].grid(True); axes[0].set_title("Synthetic server metric with injected anomalies")
axes[1].plot(t, z); axes[1].axhline(3.5, color="red", ls="--"); axes[1].axhline(-3.5, color="red", ls="--")
axes[1].grid(True); axes[1].set_title("Rolling z-score (window=48)")
fig.tight_layout(); fig.savefig("results/anomalies.png", dpi=110)

with open("results/metrics.json", "w") as f:
    json.dump({"holt_winters_scratch": {"params": params, "test_rmse": round(rmse_hw, 2), "test_mae": round(mae_hw, 2)},
               "log_sarima_statsmodels": {"order": [2, 1, 1], "seasonal_order": [1, 1, 1, 12], "test_rmse": round(rmse_ar, 2), "test_mae": round(mae_ar, 2)},
               "forecast_horizon_months": n_test,
               "anomaly_detection": {"injected": spikes, "detected": sorted(int(i) for i in found),
                                     "true_positives": tp, "false_positives": fp}}, f, indent=2)
print("done")
