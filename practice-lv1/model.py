# model.py
import numpy as np

def fit_ols(xs, ys):

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("Need at least 2 points")

    x_mean = x.mean()
    y_mean = y.mean()

    num = ((x - x_mean) * (y - y_mean)).sum()
    den = ((x - x_mean) ** 2).sum()
    if den == 0:
        raise ValueError("All x values are identical; slope undefined")
    m = num / den
    b = y_mean - m * x_mean
    y_pred = m * x + b

    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else float('nan')
    mse = (ss_res / n)
    return {
        "slope": float(m),
        "intercept": float(b),
        "r2": float(r2),
        "mse": float(mse),
        "predict_func": lambda new_xs: (m * np.asarray(new_xs, dtype=float) + b).tolist()
    }
