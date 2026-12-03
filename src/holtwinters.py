"""Additive Holt-Winters exponential smoothing, written from scratch."""
import numpy as np


class HoltWinters:
    def __init__(self, season_len, alpha=0.3, beta=0.05, gamma=0.1):
        self.m, self.alpha, self.beta, self.gamma = season_len, alpha, beta, gamma

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        m = self.m
        # init: level = mean of first season, trend = season-over-season slope
        self.level_ = y[:m].mean()
        self.trend_ = (y[m:2 * m].mean() - y[:m].mean()) / m
        self.season_ = y[:m] - self.level_
        level, trend, season = self.level_, self.trend_, self.season_.copy()
        for t in range(len(y)):
            s = season[t % m]
            new_level = self.alpha * (y[t] - s) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (new_level - level) + (1 - self.beta) * trend
            season[t % m] = self.gamma * (y[t] - new_level) + (1 - self.gamma) * s
            level = new_level
        self.level_, self.trend_, self.season_ = level, trend, season
        self.fitted_ = np.array([self._level_at(y, t) for t in range(len(y))])
        return self

    def _level_at(self, y, t):
        # one-step-ahead fitted value replay (for fitted residuals)
        return np.nan  # replaced in fitted_values()

    def forecast(self, steps):
        m = self.m
        return np.array([self.level_ + (k + 1) * self.trend_ + self.season_[(k) % m]
                         for k in range(steps)])

    def fitted_values(self, y):
        """One-step-ahead predictions over the training data."""
        y = np.asarray(y, dtype=float)
        m = self.m
        level, trend = y[:m].mean(), (y[m:2 * m].mean() - y[:m].mean()) / m
        season = y[:m] - level
        out = np.full(len(y), np.nan)
        for t in range(len(y)):
            out[t] = level + trend + season[t % m]
            s = season[t % m]
            new_level = self.alpha * (y[t] - s) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (new_level - level) + (1 - self.beta) * trend
            season[t % m] = self.gamma * (y[t] - new_level) + (1 - self.gamma) * s
            level = new_level
        return out


def grid_search(y, season_len):
    best = (None, np.inf)
    for a in (0.1, 0.2, 0.3, 0.5):
        for b in (0.01, 0.05, 0.1):
            for g in (0.05, 0.1, 0.2, 0.3):
                hw = HoltWinters(season_len, a, b, g)
                fv = hw.fitted_values(y)[season_len:]
                rmse = np.sqrt(((y[season_len:] - fv) ** 2).mean())
                if rmse < best[1]:
                    best = ((a, b, g), rmse)
    return best
