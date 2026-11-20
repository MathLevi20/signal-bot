"""Triple-barrier labeling + pesos por unicidade (Lopez de Prado, AFML cap. 3-4).

Para cada barra i (entrada no fechamento de i):
  barreira superior = close_i + k*ATR_i, inferior = close_i - k*ATR_i,
  vertical = i + horizon.
Label: +1 se a superior foi tocada primeiro, -1 se a inferior, 0 se expirou
ou se ambas foram tocadas na mesma barra (ambiguo).

Tambem guarda o retorno REAL de um trade long e de um short, de forma
conservadora: toque duplo na mesma barra => stop; gap alem do stop => sai no open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr


def triple_barrier(df: pd.DataFrame, horizon: int, k: float) -> pd.DataFrame:
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    b = (k * atr(df)).to_numpy(float)
    n = len(df)
    up, dn = c + b, c - b

    label = np.zeros(n, dtype=np.int8)
    r_long = np.full(n, np.nan)
    r_short = np.full(n, np.nan)
    t1 = np.full(n, -1, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    idx = np.arange(n)

    for step in range(1, horizon + 1):
        j = idx + step
        valid = (j < n) & ~done & np.isfinite(b)
        if not valid.any():
            continue
        jj = np.where(valid, j, 0)
        hit_up = valid & (h[jj] >= up)
        hit_dn = valid & (lo[jj] <= dn)
        both = hit_up & hit_dn
        only_up, only_dn = hit_up & ~both, hit_dn & ~both

        # long: TP no up; stop no min(dn, open) | short: TP no dn; stop no max(up, open)
        long_stop = np.minimum(dn, o[jj]) / c - 1
        short_stop = 1 - np.maximum(up, o[jj]) / c
        r_long = np.where(only_up, up / c - 1, r_long)
        r_short = np.where(only_up, short_stop, r_short)
        r_long = np.where(only_dn, long_stop, r_long)
        r_short = np.where(only_dn, 1 - dn / c, r_short)
        r_long = np.where(both, long_stop, r_long)
        r_short = np.where(both, short_stop, r_short)
        label = np.where(only_up, 1, np.where(only_dn, -1, label)).astype(np.int8)

        hit = hit_up | hit_dn
        t1 = np.where(hit, j, t1)
        done |= hit

    # barreira vertical: sai no close de i+horizon
    jv = idx + horizon
    exp = ~done & (jv < n) & np.isfinite(b)
    jvc = np.where(exp, jv, 0)
    r_long = np.where(exp, c[jvc] / c - 1, r_long)
    r_short = np.where(exp, 1 - c[jvc] / c, r_short)
    t1 = np.where(exp, jv, t1)

    out = pd.DataFrame({"label": label, "r_long": r_long, "r_short": r_short, "t1": t1}, index=df.index)
    out.loc[out["t1"] < 0, ["r_long", "r_short"]] = np.nan  # sem futuro suficiente
    return out


def uniqueness_weights(t1: np.ndarray) -> np.ndarray:
    """Peso medio de unicidade: labels que se sobrepoem a muitos outros valem menos."""
    n = len(t1)
    conc = np.zeros(n + 2)
    for i, e in enumerate(t1):  # span (i, e]
        conc[i + 1] += 1
        conc[min(e, n - 1) + 1] -= 1
    conc = np.cumsum(conc)[: n + 1]
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    cs = np.concatenate([[0.0], np.cumsum(inv)])
    w = np.array([(cs[min(e, n - 1) + 1] - cs[i + 1]) / max(min(e, n - 1) - i, 1) for i, e in enumerate(t1)])
    w = np.where(w > 0, w, np.nanmean(w[w > 0]) if (w > 0).any() else 1.0)
    return w / w.mean()
