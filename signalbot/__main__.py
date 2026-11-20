"""CLI: python -m signalbot {train,backtest,scan,live,report}"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging

import pandas as pd

from .config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(prog="signalbot", description="Bot de sinais cripto liderado por ML")
    ap.add_argument("cmd", choices=["train", "backtest", "scan", "live", "report"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--symbols", nargs="*", help="sobrescreve symbols do config")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(a.config) if a.config else load_config()
    if a.symbols:
        cfg["symbols"] = [s.upper() for s in a.symbols]

    if a.cmd in ("train", "backtest"):
        from .trainer import train_symbol

        rows = []
        for s in cfg["symbols"]:
            m = train_symbol(s, cfg)
            r = m.report
            print(f"\n=== {s} ({r['engine']}) ===")
            print(pd.DataFrame(r["folds"]).to_string(index=False))
            print("threshold por valor:", r["threshold_table"])
            print("gates:", r["gates"], "-> threshold final:", m.threshold)
            rows.append({"symbol": s, "threshold": m.threshold, **r["summary"]})
        print("\n=== RESUMO WALK-FORWARD (fora da amostra, liquido de custos) ===")
        print(pd.DataFrame(rows).set_index("symbol").T.to_string())

    elif a.cmd == "report":
        from .model import load_model

        for s in cfg["symbols"]:
            m = load_model(s, cfg["interval"])
            print(s, json.dumps(m.report["summary"] if m else "sem modelo", indent=2, default=str))

    elif a.cmd == "scan":
        from .data import load_history
        from .model import load_model

        for s in cfg["symbols"]:
            m = load_model(s, cfg["interval"])
            if m is None:
                print(f"{s}: sem modelo, rode `train` antes")
                continue
            df = load_history(s, cfg["interval"], days=60)
            p = m.predict_last(df)
            side = {1: "COMPRA", -1: "VENDA", 0: "-"}[p["side"]]
            print(f"{s} {df['open_time'].iloc[-1]} close={df['close'].iloc[-1]:.4f} "
                  f"p_up={p['p_up']:.2f} p_flat={p['p_flat']:.2f} p_dn={p['p_down']:.2f} "
                  f"thr={m.threshold} -> {side}")

    elif a.cmd == "live":
        from .live import LiveBot

        try:
            asyncio.run(LiveBot(cfg).run())
        except KeyboardInterrupt:
            print("encerrado")


if __name__ == "__main__":
    main()
