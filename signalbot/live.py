"""Loop ao vivo: WebSocket -> candle fechado -> features -> ML -> sinal.

- Uma posicao (sinal aberto) por simbolo, igual ao backtest.
- Acompanha cada sinal ate alvo/stop/expiracao e publica o resultado
  (track record real para comparar com o backtest).
- Retreina em background a cada `retrain_hours` (drift de regime).
- Estado persistido em JSON: reinicios nao perdem sinais abertos.
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import time

import pandas as pd

from .config import ROOT, round_trip_cost
from .data import fetch_klines, load_history, stream_closed_klines
from .model import SignalModel, load_model
from .notifier import Notifier, format_result, format_signal
from .trainer import train_symbol

log = logging.getLogger(__name__)
BUFFER = 600


class LiveBot:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.interval = cfg["interval"]
        self.cost = round_trip_cost(cfg)
        self.models: dict[str, SignalModel] = {}
        self.bars: dict[str, pd.DataFrame] = {}
        self.state_file = ROOT / cfg["live"]["state_file"]
        self.journal = ROOT / cfg["live"]["journal_file"]
        self.open: dict[str, dict] = self._load_state()
        self.notifier = Notifier()
        self._retraining: set[str] = set()

    # ---------- estado ----------
    def _load_state(self) -> dict:
        try:
            return json.loads(self.state_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.open, indent=2))
        tmp.replace(self.state_file)

    def _journal(self, sig: dict) -> None:
        new = not self.journal.exists()
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sig.keys()))
            if new:
                w.writeheader()
            w.writerow(sig)

    # ---------- modelos ----------
    def _ensure_model(self, sym: str) -> None:
        m = load_model(sym, self.interval)
        if m is None or m.age_hours() > self.cfg["live"]["max_model_age_hours"]:
            log.info("%s: treinando modelo (ausente ou velho)...", sym)
            m = train_symbol(sym, self.cfg)
        self.models[sym] = m
        status = f"threshold={m.threshold}" if m.threshold is not None else "SINAIS DESLIGADOS (sem edge OOS)"
        log.info("%s: modelo pronto, %s, resumo=%s", sym, status, m.report.get("summary"))

    async def _retrain(self, sym: str) -> None:
        if sym in self._retraining:
            return
        self._retraining.add(sym)
        try:
            m = await asyncio.to_thread(train_symbol, sym, self.cfg)
            self.models[sym] = m
            log.info("%s: retreinado (threshold=%s)", sym, m.threshold)
        except Exception:  # noqa: BLE001
            log.exception("%s: falha ao retreinar; mantendo modelo anterior", sym)
        finally:
            self._retraining.discard(sym)

    # ---------- dados ----------
    def _append_bar(self, sym: str, row: dict) -> None:
        df = self.bars[sym]
        last = df["open_time"].iloc[-1]
        new_t = row["open_time"]
        step = df["open_time"].iloc[-1] - df["open_time"].iloc[-2]
        if new_t <= last:
            return
        if new_t - last > step:  # buraco (queda de conexao): completa via REST
            log.warning("%s: gap de %s, completando via REST", sym, new_t - last)
            gap = fetch_klines(sym, self.interval, int(last.timestamp() * 1000) + 1)
            df = pd.concat([df, gap])
        df = pd.concat([df, pd.DataFrame([row])]).drop_duplicates("open_time", keep="last")
        self.bars[sym] = df.sort_values("open_time").tail(BUFFER).reset_index(drop=True)

    # ---------- sinais ----------
    async def _update_open(self, sym: str, bar: dict) -> None:
        sig = self.open.get(sym)
        if not sig:
            return
        sig["bars_held"] += 1
        long_ = sig["side"] > 0
        hit_tp = bar["high"] >= sig["tp"] if long_ else bar["low"] <= sig["tp"]
        hit_sl = bar["low"] <= sig["sl"] if long_ else bar["high"] >= sig["sl"]
        exit_px = outcome = None
        if hit_sl:  # conservador: toque duplo conta como stop; gap sai no open
            outcome = "sl"
            exit_px = min(sig["sl"], bar["open"]) if long_ else max(sig["sl"], bar["open"])
        elif hit_tp:
            outcome, exit_px = "tp", sig["tp"]
        elif sig["bars_held"] >= sig["horizon"]:
            outcome, exit_px = "expired", bar["close"]
        if outcome:
            gross = exit_px / sig["entry"] - 1 if long_ else 1 - exit_px / sig["entry"]
            sig.update(outcome=outcome, exit=exit_px, ret_pct=(gross - self.cost) * 100,
                       closed_at=str(bar["close_time"]))
            self._journal(sig)
            del self.open[sym]
            self._save_state()
            await self.notifier.send(format_result(sig))

    async def _evaluate(self, sym: str) -> None:
        m = self.models.get(sym)
        if m is None or sym in self.open:
            return
        df = self.bars[sym]
        pred = m.predict_last(df)
        last = df.iloc[-1]
        log.info("%s %s close=%.4f p_up=%.2f p_flat=%.2f p_dn=%.2f -> %s", sym, last["open_time"],
                 last["close"], pred["p_up"], pred["p_flat"], pred["p_down"], pred["side"])
        if pred["side"] == 0:
            return
        from .features import atr

        b = float(m.barrier_atr * atr(df).iloc[-1])
        entry = float(last["close"])
        long_ = pred["side"] > 0
        step = df["open_time"].iloc[-1] - df["open_time"].iloc[-2]
        sig = {
            "id": f"{sym}-{int(time.time())}", "symbol": sym, "interval": self.interval,
            "side": pred["side"], "entry": entry,
            "tp": entry + b if long_ else entry - b, "sl": entry - b if long_ else entry + b,
            "horizon": m.horizon, "bars_held": 0,
            "opened_at": str(last["close_time"]),
            "expires": str(last["close_time"] + step * m.horizon),
            **{k: round(pred[k], 4) for k in ("p_up", "p_flat", "p_down")},
        }
        self.open[sym] = sig
        self._save_state()
        await self.notifier.send(format_signal(sig, m.report.get("summary", {})))

    def daily_summary(self, day) -> str:
        """Resumo do dia (UTC) a partir do journal: sinais fechados e P&L."""
        try:
            j = pd.read_csv(self.journal)
            j = j[pd.to_datetime(j["closed_at"], utc=True).dt.date == day]
        except (FileNotFoundError, pd.errors.EmptyDataError, KeyError):
            j = pd.DataFrame(columns=["ret_pct", "outcome"])
        abertos = ", ".join(self.open) or "nenhum"
        if j.empty:
            return f"📊 Resumo {day}: nenhum sinal fechado. Abertos: {abertos}"
        wins = int((j["ret_pct"] > 0).sum())
        return (f"📊 Resumo {day}: {len(j)} sinais fechados, {wins} positivos, "
                f"soma {j['ret_pct'].sum():+.2f}% (por trade, liquido). Abertos: {abertos}")

    # ---------- loop ----------
    async def run(self) -> None:
        syms = self.cfg["symbols"]
        for s in syms:
            self._ensure_model(s)
            self.bars[s] = load_history(s, self.interval, days=60).tail(BUFFER).reset_index(drop=True)
        last_retrain = time.time()
        day = pd.Timestamp.now(tz="UTC").date()
        await self.notifier.send(f"🤖 Bot de sinais ativo: {', '.join(syms)} ({self.interval})")
        try:
            async for sym, row in stream_closed_klines(syms, self.interval):
                if sym not in self.bars:
                    continue
                self._append_bar(sym, row)
                await self._update_open(sym, row)
                await self._evaluate(sym)
                today = row["close_time"].date()
                if today != day:
                    await self.notifier.send(self.daily_summary(day))
                    day = today
                if time.time() - last_retrain > self.cfg["live"]["retrain_hours"] * 3600:
                    last_retrain = time.time()
                    for s in syms:
                        asyncio.create_task(self._retrain(s))
        finally:
            await self.notifier.close()
