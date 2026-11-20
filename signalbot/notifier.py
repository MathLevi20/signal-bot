"""Envio de sinais: console sempre; Telegram se TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID existirem."""
from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self) -> None:
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.client = httpx.AsyncClient(timeout=10)
        if self.token and self.chat_id:
            log.info("Telegram habilitado")

    async def send(self, text: str) -> None:
        print("\n" + text + "\n", flush=True)
        if not (self.token and self.chat_id):
            return
        try:
            r = await self.client.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.error("falha no Telegram: %s", e)

    async def close(self) -> None:
        await self.client.aclose()


def fmt_price(p: float) -> str:
    return f"{p:,.2f}" if p >= 100 else f"{p:.4f}" if p >= 1 else f"{p:.6f}"


def format_signal(sig: dict, model_summary: dict) -> str:
    side = "🟢 COMPRA" if sig["side"] > 0 else "🔴 VENDA"
    conf = sig["p_up"] if sig["side"] > 0 else sig["p_down"]
    return (
        f"<b>{side} {sig['symbol']}</b> ({sig['interval']})\n"
        f"Entrada: {fmt_price(sig['entry'])}\n"
        f"Alvo: {fmt_price(sig['tp'])}  |  Stop: {fmt_price(sig['sl'])}\n"
        f"Validade: {sig['horizon']} candles (ate {sig['expires'][:16]} UTC)\n"
        f"Prob. ML: {conf:.0%}  (sobe {sig['p_up']:.0%} / lateral {sig['p_flat']:.0%} / cai {sig['p_down']:.0%})\n"
        f"Backtest OOS: win {model_summary.get('win_rate')}, PF {model_summary.get('profit_factor')}, "
        f"DSR {model_summary.get('deflated_sharpe')}\n"
        f"<i>Nao e recomendacao financeira.</i>"
    )


def format_result(sig: dict) -> str:
    icon = {"tp": "✅ ALVO", "sl": "❌ STOP", "expired": "⏱ EXPIROU"}[sig["outcome"]]
    return (f"{icon} {sig['symbol']} {'long' if sig['side'] > 0 else 'short'}: "
            f"{sig['ret_pct']:+.2f}% (liquido de custos)")
