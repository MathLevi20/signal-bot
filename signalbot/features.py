"""Features estacionarias calculadas SOMENTE com dados ate a barra t (sem look-ahead).

Mesma funcao e usada no treino e no ao vivo, garantindo paridade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WARMUP = 200  # barras necessarias para as janelas mais longas (EMA200)
EPS = 1e-12


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / (dn + EPS))


def _z(s: pd.Series, n: int) -> pd.Series:
    return (s - s.rolling(n).mean()) / (s.rolling(n).std() + EPS)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    lr = np.log(c).diff()
    a = atr(df)
    f: dict[str, pd.Series] = {}

    # momentum multi-horizonte
    for n in (1, 3, 6, 12, 24, 48, 96):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    # volatilidade e regime
    vol24, vol96 = lr.rolling(24).std(), lr.rolling(96).std()
    f["vol_24"], f["vol_96"] = vol24, vol96
    f["vol_ratio"] = vol24 / (vol96 + EPS)
    f["atr_pct"] = a / c
    f["skew_96"] = lr.rolling(96).skew()
    # osciladores / tendencia normalizados por ATR
    f["rsi_14"] = rsi(c, 14)
    f["rsi_6"] = rsi(c, 6)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / (a + EPS)
    for n in (20, 50, 200):
        f[f"dist_ema_{n}"] = (c - c.ewm(span=n, adjust=False).mean()) / (a + EPS)
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - ma20) / (2 * sd20 + EPS)
    f["bb_width"] = sd20 / ma20
    hh, ll = h.rolling(48).max(), l.rolling(48).min()
    f["donchian_pos"] = (c - ll) / (hh - ll + EPS)
    # microestrutura do candle
    rng = h - l
    f["range_pct"] = rng / c
    f["body"] = (c - o) / (rng + EPS)
    f["upper_wick"] = (h - np.maximum(o, c)) / (rng + EPS)
    f["lower_wick"] = (np.minimum(o, c) - l) / (rng + EPS)
    # fluxo: volume, numero de trades e agressao compradora (taker buy)
    f["vol_z"] = _z(np.log1p(v), 96)
    f["trades_z"] = _z(np.log1p(df["trades"]), 96)
    taker = df["taker_buy_base"] / (v + EPS) - 0.5
    f["taker_imb"] = taker
    f["taker_imb_12"] = taker.rolling(12).mean()
    f["taker_imb_48"] = taker.rolling(48).mean()
    # sazonalidade (crypto e 24/7, mas ha padroes por sessao)
    t = df["open_time"]
    hour, dow = t.dt.hour + t.dt.minute / 60, t.dt.dayofweek
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)

    out = pd.DataFrame(f, index=df.index).replace([np.inf, -np.inf], np.nan)
    return out.astype("float32")


FEATURES = list(build_features(pd.DataFrame({
    "open_time": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
    **{k: np.ones(5) for k in ("open", "high", "low", "close", "volume", "trades", "taker_buy_base")},
})).columns)
