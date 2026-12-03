"""Rolling z-score anomaly detection, written from scratch."""
import numpy as np


def rolling_zscore(x, window=24, thr=3.0):
    x = np.asarray(x, dtype=float)
    z = np.zeros(len(x))
    for t in range(len(x)):
        lo = max(0, t - window)
        ref = x[lo:t] if t > lo else x[:t + 1]
        mu, sd = ref.mean(), ref.std()
        z[t] = 0.0 if sd < 1e-9 else (x[t] - mu) / sd
    return z, np.abs(z) > thr
