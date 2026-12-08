import numpy as np
import pandas as pd


def _X(dates, origin):
    return np.column_stack([(dates - origin).days.values, np.eye(7)[dates.dayofweek.values]])


def forecast_daily(daily, horizon=7):
    if len(daily) < 14:
        return []
    dates = pd.DatetimeIndex(pd.to_datetime(daily.date))
    X = _X(dates, dates.min())
    beta, *_ = np.linalg.lstsq(X, daily.cost.values, rcond=None)
    sd = float(np.std(daily.cost.values - X @ beta, ddof=min(8, len(daily) - 1)))
    fd = pd.date_range(dates.max() + pd.Timedelta(days=1), periods=horizon)
    pred = _X(fd, dates.min()) @ beta
    return [[d.strftime("%Y-%m-%d"), float(p), float(max(p - 1.645 * sd, 0)), float(p + 1.645 * sd)] for d, p in zip(fd, pred)]
