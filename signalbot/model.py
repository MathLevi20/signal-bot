"""Modelo de ML que LIDERA a decisao: classificador multiclasse (-1/0/+1) sobre
labels triple-barrier. O sinal so sai quando a probabilidade calibrada passa do
threshold escolhido fora da amostra.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ROOT
from .features import FEATURES, WARMUP, build_features
from .labeling import triple_barrier

log = logging.getLogger(__name__)
CLASSES = np.array([-1, 0, 1])


def _cuda_available() -> bool:
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class XGBWrapper:
    """XGBoost exige classes 0..K-1; mapeia -1/0/+1 e expoe classes_ como sklearn."""

    def __init__(self, device: str = "auto", **params) -> None:
        self.device = "cuda" if device == "cuda" or (device == "auto" and _cuda_available()) else "cpu"
        self.params = params
        self.classes_ = CLASSES

    def fit(self, X, y, sample_weight=None):
        from xgboost import XGBClassifier

        self.model = XGBClassifier(objective="multi:softprob", tree_method="hist",
                                   device=self.device, **self.params)
        self.model.fit(X, np.asarray(y) + 1, sample_weight=sample_weight)
        log.debug("xgboost treinado em %s", self.device)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def make_classifier(engine: str = "auto", device: str = "auto"):
    if engine == "xgboost":
        # mesma regularizacao do modelo sklearn; device=cuda usa a GPU (ex. RTX 3060)
        return XGBWrapper(device=device, n_estimators=80, learning_rate=0.03, max_depth=3,
                          min_child_weight=80, reg_lambda=5.0, subsample=0.8,
                          colsample_bytree=0.5, max_bin=256, random_state=42)
    if engine in ("auto", "lightgbm"):
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=400,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                verbose=-1, n_jobs=-1,
            )
        except Exception as e:  # noqa: BLE001 - ImportError ou OSError (libgomp)
            if engine == "lightgbm":
                raise
            log.debug("lightgbm indisponivel (%s); usando sklearn", e)
    from sklearn.ensemble import HistGradientBoostingClassifier

    # regularizacao FORTE: dados financeiros tem baixa razao sinal/ruido.
    # Escolhida por log-loss OOS walk-forward (modelos maiores perdiam p/ a taxa base).
    # Sem class_weight: preserva a calibracao das probabilidades.
    return HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.03, max_depth=3, min_samples_leaf=400,
        l2_regularization=5.0, max_features=0.5,
        early_stopping=False, random_state=42,
    )


def build_dataset(df: pd.DataFrame, horizon: int, k: float) -> pd.DataFrame:
    """Features + labels alinhados; t1 vira posicao dentro do dataset."""
    X = build_features(df)
    y = triple_barrier(df, horizon, k)
    ds = pd.concat([df[["open_time", "close"]], X, y], axis=1)
    ds = ds.iloc[WARMUP:].copy()
    ds = ds[ds["t1"] >= 0]
    ds["t1"] = ds["t1"] - WARMUP
    return ds.reset_index(drop=True)


def proba_frame(clf, X: pd.DataFrame) -> np.ndarray:
    """Probabilidades sempre na ordem [-1, 0, +1]."""
    p = clf.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, cl in enumerate(clf.classes_):
        out[:, int(np.where(CLASSES == cl)[0][0])] = p[:, j]
    return out


def decide(proba: np.ndarray, threshold: float, margin: float, allow_short: bool) -> np.ndarray:
    """+1 compra, -1 venda, 0 nada."""
    p_dn, p_up = proba[:, 0], proba[:, 2]
    long_ = (p_up >= threshold) & (p_up - p_dn >= margin)
    short = (p_dn >= threshold) & (p_dn - p_up >= margin) & allow_short
    return np.where(long_, 1, np.where(short, -1, 0))


def simulate(side: np.ndarray, r_long: np.ndarray, r_short: np.ndarray, t1: np.ndarray,
             cost: float) -> pd.DataFrame:
    """Uma posicao por vez (igual ao ao vivo). Retorna trades com retorno liquido."""
    trades, i, n = [], 0, len(side)
    while i < n:
        s = side[i]
        if s != 0 and np.isfinite(r_long[i]):
            gross = r_long[i] if s > 0 else r_short[i]
            trades.append((i, int(t1[i]), int(s), gross - cost))
            i = max(int(t1[i]), i + 1)
        else:
            i += 1
    return pd.DataFrame(trades, columns=["entry", "exit", "side", "ret"])


def select_threshold(proba, r_long, r_short, t1, cfg, cost) -> tuple[float | None, dict]:
    """Escolhe o threshold que maximiza t-stat do retorno liquido por trade."""
    m = cfg["model"]
    best, best_score, table = None, 0.0, {}
    for thr in m["threshold_grid"]:
        side = decide(proba, thr, m["margin"], m["allow_short"])
        tr = simulate(side, r_long, r_short, t1, cost)
        n = len(tr)
        score = float(tr["ret"].mean() / (tr["ret"].std() + 1e-12) * np.sqrt(n)) if n >= 2 else 0.0
        table[thr] = {"trades": n, "score": round(score, 3)}
        if n >= m["min_trades"] and score > best_score:
            best, best_score = thr, score
    return best, table


@dataclass
class SignalModel:
    symbol: str
    interval: str
    clf: object
    threshold: float | None  # None => modelo sem edge comprovado, nao emite sinais
    margin: float
    allow_short: bool
    horizon: int
    barrier_atr: float
    trained_at: float = field(default_factory=time.time)
    report: dict = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return model_path(self.symbol, self.interval)

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, self.path)
        return self.path

    def predict_last(self, df: pd.DataFrame) -> dict:
        """Avalia apenas o ULTIMO candle fechado."""
        X = build_features(df).iloc[[-1]][FEATURES]
        p = proba_frame(self.clf, X)
        thr = self.threshold if self.threshold is not None else np.inf
        side = int(decide(p, thr, self.margin, self.allow_short)[0])
        return {"p_down": float(p[0, 0]), "p_flat": float(p[0, 1]), "p_up": float(p[0, 2]), "side": side}

    def age_hours(self) -> float:
        return (time.time() - self.trained_at) / 3600


def model_path(symbol: str, interval: str) -> Path:
    return ROOT / "models" / f"{symbol}_{interval}.joblib"


def load_model(symbol: str, interval: str) -> SignalModel | None:
    p = model_path(symbol, interval)
    return joblib.load(p) if p.exists() else None
