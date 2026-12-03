"""Gradio app: Holt-Winters forecasting and rolling z-score anomaly detection."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gradio as gr

from src.anomaly import rolling_zscore
from src.holtwinters import HoltWinters, grid_search


def load(file):
    df = pd.read_csv(file if file else "airline-passengers.csv")
    return df.iloc[:, -1].astype(float).values, str(df.columns[-1])


def forecast(file, season, horizon, auto, a, b, g):
    y, col = load(file)
    season, horizon = int(season), int(horizon)
    if len(y) < 3 * season:
        raise gr.Error(f"Need at least {3 * season} points for season length {season}.")
    if auto:
        (a, b, g), _ = grid_search(y, season)
    hw = HoltWinters(season, a, b, g).fit(y)
    fc = hw.forecast(horizon)
    fit = hw.fitted_values(y)
    rmse = float(np.sqrt(np.nanmean((y[season:] - fit[season:]) ** 2)))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(len(y)), y, label="data")
    ax.plot(range(len(y)), fit, ":", label="one-step fit")
    ax.plot(range(len(y), len(y) + horizon), fc, "--", color="tomato", label="forecast")
    ax.grid(True); ax.legend(); ax.set_title(f"Holt-Winters alpha={a} beta={b} gamma={g} (fit RMSE {rmse:.1f})")
    fig.tight_layout()
    return fig, f"Parameters: alpha={a}, beta={b}, gamma={g}. In-sample one-step RMSE {rmse:.2f}. Column used: {col}."


def anomalies(file, window, thr, use_demo):
    if use_demo or not file:
        rng = np.random.default_rng(0); t = np.arange(400)
        y = 50 + 8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.5, 400); y[[120, 121, 250, 301]] += [35, 30, -25, 40]
    else:
        y, _ = load(file)
    z, flags = rolling_zscore(y, window=int(window), thr=float(thr))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(y); ax.scatter(np.where(flags)[0], y[flags], color="red", zorder=5, label="anomaly")
    ax.legend(); ax.grid(True); fig.tight_layout()
    return fig, f"{int(flags.sum())} anomalies at positions {np.where(flags)[0].tolist()}"


with gr.Blocks(title="Time series lab") as demo:
    gr.Markdown("# Time series lab: Holt-Winters forecast + anomaly detection (from scratch)\n"
                "Uses the airline passengers data by default; or upload a CSV (last column = values).")
    f = gr.File(label="Optional CSV", file_types=[".csv"], type="filepath")
    with gr.Tab("Forecast"):
        with gr.Row():
            s = gr.Number(value=12, precision=0, label="Season length"); h = gr.Slider(6, 60, value=24, step=1, label="Forecast horizon")
            au = gr.Checkbox(value=True, label="Auto-tune parameters")
        with gr.Row():
            a = gr.Slider(0.05, 0.9, value=0.3, label="alpha"); b = gr.Slider(0.01, 0.5, value=0.05, label="beta"); g = gr.Slider(0.05, 0.9, value=0.1, label="gamma")
        btn = gr.Button("Forecast", variant="primary"); p = gr.Plot(); m = gr.Markdown()
        btn.click(forecast, [f, s, h, au, a, b, g], [p, m])
    with gr.Tab("Anomalies"):
        with gr.Row():
            w = gr.Slider(10, 120, value=48, step=1, label="Window"); th = gr.Slider(1.5, 6, value=3.5, step=0.1, label="Z threshold")
            dm = gr.Checkbox(value=True, label="Use synthetic demo series")
        b2 = gr.Button("Detect", variant="primary"); p2 = gr.Plot(); m2 = gr.Markdown(); b2.click(anomalies, [f, w, th, dm], [p2, m2])

if __name__ == "__main__":
    demo.launch()
