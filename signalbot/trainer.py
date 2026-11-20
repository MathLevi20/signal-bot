"""Treina o modelo final de um simbolo, com relatorio walk-forward anexado."""
from __future__ import annotations

import logging

import numpy as np

from .backtest import _fit, summarize, walk_forward
from .config import round_trip_cost
from .data import load_history
from .model import SignalModel, build_dataset, select_threshold

log = logging.getLogger(__name__)


def train_symbol(symbol: str, cfg: dict, refresh: bool = True) -> SignalModel:
    lab = cfg["labeling"]
    df = load_history(symbol, cfg["interval"], cfg["history_days"], refresh=refresh)
    ds = build_dataset(df, lab["horizon"], lab["barrier_atr"])
    log.info("%s: %d candles, %d amostras rotuladas", symbol, len(df), len(ds))

    res = walk_forward(ds, cfg)
    summary = summarize(res, cfg)

    # threshold final escolhido nas previsoes FORA da amostra do walk-forward
    s = res["oos_start"]
    d = ds.iloc[s:]
    thr, table = select_threshold(res["oos_proba"][s:], d["r_long"].to_numpy(), d["r_short"].to_numpy(),
                                  d["t1"].to_numpy() - s, cfg, round_trip_cost(cfg))
    # gate de qualidade: sem informacao preditiva ou sem edge => modelo nao emite sinais
    gates = {
        "logloss_gain>0": summary["logloss_gain_avg"] > 0,
        "oos_return>0": summary["total_ret_pct"] > 0,
        "majority_folds_positive": summary["folds_positive"] > summary["n_folds"] / 2,
        "dsr>=min": (summary["deflated_sharpe"] or 0) >= cfg["validation"]["min_dsr"],
    }
    if not all(gates.values()):
        log.warning("%s: gates de qualidade reprovados %s -> sinais DESLIGADOS", symbol,
                    [k for k, ok in gates.items() if not ok])
        thr = None

    clf = _fit(ds, np.arange(len(ds)), cfg["model"])
    model = SignalModel(
        symbol=symbol, interval=cfg["interval"], clf=clf, threshold=thr,
        margin=cfg["model"]["margin"], allow_short=cfg["model"]["allow_short"],
        horizon=lab["horizon"], barrier_atr=lab["barrier_atr"],
        report={"summary": summary, "gates": gates, "threshold_table": table,
                "folds": res["folds"].to_dict("records"), "engine": type(clf).__name__},
    )
    model.save()
    return model
