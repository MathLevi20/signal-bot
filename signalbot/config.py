"""Carrega config.yaml com defaults."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict = {
    "symbols": ["BTCUSDT"],
    "interval": "1h",
    "history_days": 1095,
    "labeling": {"horizon": 24, "barrier_atr": 2.0},
    "costs": {"fee_bps": 10, "slippage_bps": 2},
    "model": {
        "engine": "auto",
        "device": "auto",
        "allow_short": True,
        "margin": 0.10,
        "threshold_grid": [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
        "min_trades": 30,
    },
    "validation": {"n_folds": 6, "initial_train_frac": 0.4, "inner_val_frac": 0.25,
                   "n_configs_tested": 1, "min_dsr": 0.0},
    "live": {
        "retrain_hours": 24,
        "max_model_age_hours": 72,
        "state_file": "data/live_state.json",
        "journal_file": "data/signals_journal.csv",
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    path = Path(path)
    user = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = _merge(DEFAULTS, user)
    cfg["symbols"] = [s.upper() for s in cfg["symbols"]]
    return cfg


def round_trip_cost(cfg: dict) -> float:
    c = cfg["costs"]
    return 2 * (c["fee_bps"] + c["slippage_bps"]) / 1e4


BARS_PER_YEAR = {
    "1m": 525_600, "3m": 175_200, "5m": 105_120, "15m": 35_040, "30m": 17_520,
    "1h": 8_760, "2h": 4_380, "4h": 2_190, "6h": 1_460, "8h": 1_095, "12h": 730, "1d": 365,
}
