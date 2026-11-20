"""Dados de mercado: REST (historico) + WebSocket (tempo real) da Binance.

- REST publico, sem chave. Usa api.binance.com e cai para data-api.binance.vision
  (endpoint oficial so de market data) se o primeiro falhar.
- WebSocket combinado (<symbol>@kline_<interval>) com reconexao automatica,
  backoff exponencial e reconexao preventiva antes do limite de 24h da Binance.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import AsyncIterator

import httpx
import pandas as pd

from .config import ROOT

log = logging.getLogger(__name__)

REST_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
WS_HOST = "wss://stream.binance.com:9443"
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
NUM_COLS = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote"]


def _to_frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=KLINE_COLS).drop(columns="ignore")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


def _get(client: httpx.Client, path: str, params: dict) -> list:
    last_err: Exception | None = None
    for host in REST_HOSTS:
        for attempt in range(3):
            try:
                r = client.get(host + path, params=params, timeout=15)
                if r.status_code in (418, 429):  # rate limit: respeita Retry-After
                    wait = int(r.headers.get("Retry-After", 5))
                    log.warning("rate limit em %s, aguardando %ss", host, wait)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"falha ao buscar {path}: {last_err}")


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int | None = None) -> pd.DataFrame:
    """Baixa klines paginando de 1000 em 1000. Retorna apenas candles FECHADOS."""
    end_ms = end_ms or int(time.time() * 1000)
    rows: list[list] = []
    with httpx.Client(headers={"User-Agent": "signal-bot/1.0"}) as client:
        cur = start_ms
        while cur < end_ms:
            batch = _get(client, "/api/v3/klines", {
                "symbol": symbol, "interval": interval, "startTime": cur, "endTime": end_ms, "limit": 1000,
            })
            if not batch:
                break
            rows.extend(batch)
            nxt = batch[-1][0] + 1
            if nxt <= cur or len(batch) < 1000:
                break
            cur = nxt
    if not rows:
        return pd.DataFrame(columns=KLINE_COLS[:-1])
    df = _to_frame(rows)
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["close_time"] < now]  # descarta candle em formacao
    return df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)


def cache_path(symbol: str, interval: str) -> Path:
    return ROOT / "data" / f"{symbol}_{interval}.csv.gz"


def load_history(symbol: str, interval: str, days: int, refresh: bool = True) -> pd.DataFrame:
    """Historico com cache incremental em disco."""
    p = cache_path(symbol, interval)
    start_ms = int((time.time() - days * 86400) * 1000)
    if p.exists():
        df = pd.read_csv(p, parse_dates=["open_time", "close_time"])
        if refresh and len(df):
            last = int(df["open_time"].iloc[-1].timestamp() * 1000) + 1
            new = fetch_klines(symbol, interval, last)
            df = pd.concat([df, new]).drop_duplicates("open_time", keep="last")
        first_ms = int(df["open_time"].iloc[0].timestamp() * 1000) if len(df) else None
        if first_ms is None or first_ms > start_ms + 86_400_000:  # precisa de mais passado
            older = fetch_klines(symbol, interval, start_ms, first_ms)
            df = pd.concat([older, df]).drop_duplicates("open_time", keep="last")
    else:
        df = fetch_klines(symbol, interval, start_ms)
    df = df.sort_values("open_time").reset_index(drop=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, compression="gzip")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    return df[df["open_time"] >= cutoff].reset_index(drop=True)


def ws_kline_to_row(k: dict) -> dict:
    return {
        "open_time": pd.to_datetime(k["t"], unit="ms", utc=True),
        "open": float(k["o"]), "high": float(k["h"]), "low": float(k["l"]), "close": float(k["c"]),
        "volume": float(k["v"]),
        "close_time": pd.to_datetime(k["T"], unit="ms", utc=True),
        "quote_volume": float(k["q"]), "trades": int(k["n"]),
        "taker_buy_base": float(k["V"]), "taker_buy_quote": float(k["Q"]),
    }


async def stream_closed_klines(symbols: list[str], interval: str) -> AsyncIterator[tuple[str, dict]]:
    """Gera (symbol, row) a cada candle FECHADO. Reconecta sozinho."""
    import websockets

    streams = "/".join(f"{s.lower()}@kline_{interval}" for s in symbols)
    url = f"{WS_HOST}/stream?streams={streams}"
    backoff = 1
    while True:
        started = time.monotonic()
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=1024) as ws:
                log.info("WebSocket conectado: %s", streams)
                backoff = 1
                while True:
                    # Binance encerra conexoes com 24h; reconecta antes
                    if time.monotonic() - started > 23 * 3600:
                        log.info("reconexao preventiva (23h)")
                        break
                    raw = await asyncio.wait_for(ws.recv(), timeout=90)
                    msg = json.loads(raw)
                    k = msg.get("data", {}).get("k")
                    if k and k.get("x"):  # x = candle fechado
                        yield k["s"], ws_kline_to_row(k)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - qualquer falha de rede => reconecta
            log.warning("WebSocket caiu (%s). Reconectando em %ss", e, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)
