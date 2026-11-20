"""Walk-forward com purge + metricas honestas (PSR / Deflated Sharpe).

Cada fold: treino = todo o passado (expansivo), removendo amostras cujo label
termina dentro do teste (purge). O threshold e escolhido numa validacao interna
(fim do treino, tambem purgada) -> nunca olha o fold de teste.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew
from sklearn.metrics import log_loss

from .config import BARS_PER_YEAR, round_trip_cost
from .features import FEATURES
from .labeling import uniqueness_weights
from .model import CLASSES, decide, make_classifier, proba_frame, select_threshold, simulate

log = logging.getLogger(__name__)


def _fit(ds: pd.DataFrame, idx: np.ndarray, mcfg: dict):
    sub = ds.iloc[idx]
    t1_local = sub["t1"].to_numpy() - idx[0]
    w = uniqueness_weights(t1_local)
    clf = make_classifier(mcfg.get("engine", "auto"), mcfg.get("device", "auto"))
    clf.fit(sub[FEATURES], sub["label"].to_numpy(), sample_weight=w)
    return clf


def purged_train_idx(ds: pd.DataFrame, end: int) -> np.ndarray:
    """Indices [0, end) cujo label termina antes de `end`."""
    t1 = ds["t1"].to_numpy()
    return np.arange(end)[t1[:end] < end]


def walk_forward(ds: pd.DataFrame, cfg: dict) -> dict:
    v, m = cfg["validation"], cfg["model"]
    cost = round_trip_cost(cfg)
    n = len(ds)
    start = int(n * v["initial_train_frac"])
    bounds = np.linspace(start, n, v["n_folds"] + 1).astype(int)
    oos_proba = np.full((n, 3), np.nan)
    oos_side = np.zeros(n, dtype=int)
    folds = []

    for f in range(v["n_folds"]):
        s, e = bounds[f], bounds[f + 1]
        tr_idx = purged_train_idx(ds, s)
        # validacao interna p/ threshold
        cut = tr_idx[int(len(tr_idx) * (1 - v["inner_val_frac"]))]
        inner_tr = purged_train_idx(ds, cut)
        val_idx = tr_idx[tr_idx >= cut]
        clf_in = _fit(ds, inner_tr, m)
        pv = proba_frame(clf_in, ds.iloc[val_idx][FEATURES])
        dv = ds.iloc[val_idx]
        thr, _ = select_threshold(pv, dv["r_long"].to_numpy(), dv["r_short"].to_numpy(),
                                  dv["t1"].to_numpy() - val_idx[0], cfg, cost)
        # modelo do fold treinado em todo o passado purgado
        clf = _fit(ds, tr_idx, m)
        te = ds.iloc[s:e]
        p = proba_frame(clf, te[FEATURES])
        oos_proba[s:e] = p
        side = decide(p, thr if thr is not None else np.inf, m["margin"], m["allow_short"])
        oos_side[s:e] = side
        tr = simulate(side, te["r_long"].to_numpy(), te["r_short"].to_numpy(), te["t1"].to_numpy() - s, cost)
        prior = np.bincount(ds.iloc[tr_idx]["label"].to_numpy() + 1, minlength=3) / len(tr_idx)
        ll_model = log_loss(te["label"], p, labels=CLASSES)
        ll_prior = log_loss(te["label"], np.tile(prior, (len(te), 1)), labels=CLASSES)
        folds.append({
            "fold": f + 1, "test_start": str(te["open_time"].iloc[0])[:10],
            "test_end": str(te["open_time"].iloc[-1])[:10], "threshold": thr,
            "trades": len(tr), "ret_sum": float(tr["ret"].sum()) if len(tr) else 0.0,
            "win_rate": float((tr["ret"] > 0).mean()) if len(tr) else np.nan,
            "logloss_gain": ll_prior - ll_model,  # >0 => modelo tem informacao alem da base
        })

    oos = slice(start, n)
    d = ds.iloc[oos]
    trades = simulate(oos_side[oos], d["r_long"].to_numpy(), d["r_short"].to_numpy(),
                      d["t1"].to_numpy() - start, cost)
    trades["entry_time"] = d["open_time"].to_numpy()[trades["entry"]] if len(trades) else []
    bh = float(d["close"].iloc[-1] / d["close"].iloc[0] - 1)
    return {"folds": pd.DataFrame(folds), "trades": trades, "oos_proba": oos_proba,
            "oos_start": start, "buy_hold": bh, "oos_bars": n - start}


def psr(rets: np.ndarray, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado) por trade."""
    n = len(rets)
    if n < 3 or np.std(rets) == 0:
        return float("nan")
    sr = np.mean(rets) / np.std(rets, ddof=1)
    g3, g4 = skew(rets), kurtosis(rets, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - sr_star) * np.sqrt(n - 1) / den))


def deflated_sharpe(rets: np.ndarray, n_trials: int) -> float:
    """DSR: PSR contra o Sharpe maximo esperado ao acaso apos `n_trials` tentativas."""
    n = len(rets)
    if n < 3 or n_trials < 1:
        return float("nan")
    sr = np.mean(rets) / (np.std(rets, ddof=1) + 1e-12)
    g3, g4 = skew(rets), kurtosis(rets, fisher=False)
    var_sr = (1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (n - 1)
    gamma = 0.5772156649
    sr0 = np.sqrt(max(var_sr, 1e-12)) * ((1 - gamma) * norm.ppf(1 - 1 / max(n_trials, 2))
                                          + gamma * norm.ppf(1 - 1 / (max(n_trials, 2) * np.e)))
    return psr(rets, sr0)


def summarize(res: dict, cfg: dict) -> dict:
    tr = res["trades"]
    r = tr["ret"].to_numpy() if len(tr) else np.array([])
    years = res["oos_bars"] / BARS_PER_YEAR.get(cfg["interval"], 8760)
    eq = np.cumprod(1 + r) if len(r) else np.array([1.0])
    dd = float((eq / np.maximum.accumulate(eq) - 1).min()) if len(r) else 0.0
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    tpy = len(r) / years if years else 0
    sharpe = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(tpy)) if len(r) > 2 else float("nan")
    n_trials = len(cfg["model"]["threshold_grid"]) * max(int(cfg["validation"].get("n_configs_tested", 1)), 1)
    folds = res["folds"]
    return {
        "oos_years": round(years, 2),
        "trades": int(len(r)),
        "trades_per_year": round(tpy, 1),
        "win_rate": round(float((r > 0).mean()), 3) if len(r) else None,
        "avg_ret_pct": round(float(r.mean() * 100), 3) if len(r) else None,
        "total_ret_pct": round(float((eq[-1] - 1) * 100), 2),
        "buy_hold_pct": round(res["buy_hold"] * 100, 2),
        "profit_factor": round(float(wins / losses), 2) if losses > 0 else None,
        "max_dd_pct": round(dd * 100, 2),
        "sharpe_ann": round(sharpe, 2) if np.isfinite(sharpe) else None,
        "psr": round(psr(r), 3) if len(r) > 2 else None,
        "deflated_sharpe": round(deflated_sharpe(r, n_trials), 3) if len(r) > 2 else None,
        "logloss_gain_avg": round(float(folds["logloss_gain"].mean()), 4),
        "folds_positive": int((folds["ret_sum"] > 0).sum()),
        "n_folds": int(len(folds)),
    }
