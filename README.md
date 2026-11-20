# signal-bot — sinais cripto liderados por ML

Bot de sinais (compra/venda com alvo e stop) para Binance em que **o modelo de
ML decide**: nenhum indicador emite sinal sozinho. O sinal só sai quando a
probabilidade prevista passa de um threshold escolhido **fora da amostra**, e
apenas se o modelo passar por travas de qualidade no backtest walk-forward.

> ⚠️ Não é recomendação financeira. A maioria das estratégias com ML em
> mercado não sobrevive a custos e mudanças de regime. O bot foi feito para
> **dizer quando não há edge** em vez de inventar sinais.

## Arquitetura

```
Binance REST (histórico, cache incremental)   Binance WebSocket (kline fechado, ~tempo real)
              │                                              │
              └──────────► features.py (mesma função no treino e ao vivo) ◄──┘
                                   │
            labeling.py: triple-barrier (TP/SL = k·ATR, expiração em H candles)
                                   │
   model.py: GBM multiclasse (-1 / 0 / +1), pesos por unicidade, bem regularizado
                                   │
backtest.py: walk-forward expansivo + purge, threshold escolhido em validação interna,
             custos (taxa + slippage), PSR, Deflated Sharpe, ganho de log-loss vs taxa base
                                   │
           trainer.py: gates de qualidade → threshold final ou SINAIS DESLIGADOS
                                   │
   live.py: 1 sinal aberto por símbolo, acompanha até alvo/stop/expiração,
            journal CSV, estado em JSON, retreino periódico, reconexão automática
                                   │
                  notifier.py: console + Telegram
```

## Boas práticas aplicadas (e de onde vêm)

| Prática | Por quê | Onde |
|---|---|---|
| **Triple-barrier labeling** | O label é o resultado real de um trade (alvo, stop ou tempo), não "a próxima barra sobe?" | `labeling.py` |
| **Labels conservadores** | Toque duplo na mesma barra conta como stop; gap além do stop sai no open | `labeling.py`, `live.py` |
| **Pesos por unicidade** | Labels sobrepostos não são independentes; amostras redundantes pesam menos | `labeling.py` |
| **Walk-forward com purge** | Nada que encoste no período de teste entra no treino (evita vazamento) | `backtest.py` |
| **Threshold fora da amostra** | O threshold de cada fold é escolhido numa validação interna, nunca no teste | `backtest.py` |
| **Custos realistas** | 10 bps de taxa + 2 bps de slippage por lado | `config.yaml` |
| **Log-loss vs taxa base** | Mede se o modelo sabe algo além da frequência das classes | `backtest.py` |
| **PSR / Deflated Sharpe** | Corrige o Sharpe por assimetria, curtose e número de tentativas | `backtest.py` |
| **Gates de qualidade** | Sem ganho de log-loss, sem retorno OOS positivo ou com maioria dos folds negativa, o bot fica mudo | `trainer.py` |
| **Regularização forte** | Modelos maiores ficavam abaixo da taxa base fora da amostra (testado) | `model.py` |
| **Paridade treino/ao vivo** | Mesma função de features; decisão só no candle fechado | `features.py`, `live.py` |
| **Track record real** | Todo sinal é acompanhado e registrado em `data/signals_journal.csv` | `live.py` |
| **Retreino periódico** | Mercado muda de regime (drift) | `live.py` |

## Fontes de dados rápidas

- **WebSocket da Binance** (`<symbol>@kline_<interval>`): stream combinado, push
  contínuo, sem chave de API. O bot reage ao evento `x=true` (candle fechado).
- **Fallback de REST**: `api.binance.com` → `data-api.binance.vision` (endpoint
  oficial só de market data).
- Reconexão com backoff exponencial, reconexão preventiva antes do limite de
  24h da conexão e preenchimento de buracos via REST.

## Dois perfis

| | `config.yaml` (swing, "bom") | `config_daytrade.yaml` (day trade) |
|---|---|---|
| Candle | 4h | 15min |
| Duração máx. do trade | 12 candles (2 dias) | 32 candles (8h, fecha no mesmo dia) |
| Alvo/stop | 2× ATR | 3× ATR |
| Mercado | Spot, **só compras** | Futuros USDT-M, compra e venda |
| Custos (por lado) | 0,10% + 0,02% slippage | 0,05% + 0,01% slippage |
| Universo | 10 moedas líquidas | 10 moedas líquidas |
| Extra | — | resumo diário no Telegram |

Cada moeda tem o próprio modelo e as próprias travas de qualidade: só emitem
sinais as moedas que passaram no walk-forward.

```bash
.venv/bin/python -m signalbot backtest --config config_daytrade.yaml
.venv/bin/python -m signalbot live --config config_daytrade.yaml
```

`validation.n_configs_tested` registra quantas configurações já foram testadas
e entra no Deflated Sharpe. Atualize esse número sempre que ajustar parâmetros
olhando o backtest, ou o resultado vai parecer melhor do que é.

## Instalação

```bash
cd ~/signal-bot
~/.local/bin/uv venv .venv
~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
# opcional, mais rápido: sudo apt install libgomp1 && uv pip install lightgbm
```

## Rodando com GPU (ex. RTX 3060)

1. Instale o driver NVIDIA e confira com `nvidia-smi`. O CUDA Toolkit não é
   necessário: o XGBoost do PyPI já vem com o runtime.
2. Instale as dependências com GPU:
   ```bash
   git clone <este-repo> && cd signal-bot
   uv venv .venv && uv pip install --python .venv/bin/python -r requirements-gpu.txt
   # Windows: .venv\Scripts\python em vez de .venv/bin/python
   ```
3. No `config.yaml` / `config_daytrade.yaml`:
   ```yaml
   model:
     engine: xgboost
     device: cuda      # ou auto (usa GPU se nvidia-smi responder)
   ```
4. Rode o backtest normalmente. Os dados e modelos são gerados localmente (ficam fora do git).

A GPU acelera o treino, o que vale para tuning (Optuna) e modelos maiores, mas
não cria vantagem por si só. Todo modelo novo precisa ganhar do atual no mesmo
walk-forward. Lembre de aumentar `n_configs_tested` a cada configuração testada.

## Uso

```bash
.venv/bin/python -m signalbot backtest            # walk-forward + treina e salva os modelos
.venv/bin/python -m signalbot report              # resumo dos modelos salvos
.venv/bin/python -m signalbot scan                # avalia o último candle fechado
.venv/bin/python -m signalbot live                # bot ao vivo (WebSocket)
.venv/bin/python -m signalbot backtest --symbols BTCUSDT --config outro.yaml
```

Telegram (opcional): crie um bot com o @BotFather e exporte:

```bash
export TELEGRAM_BOT_TOKEN=123:abc
export TELEGRAM_CHAT_ID=987654
```

Para rodar 24/7, use `tmux`, `systemd` ou `docker` com restart automático. O
estado em `data/live_state.json` sobrevive a reinícios.

## Como ler o relatório

- `logloss_gain_avg > 0`: o modelo tem informação além da taxa base.
- `deflated_sharpe` perto de 1: pouco provável que o Sharpe seja sorte. Abaixo
  de ~0.95, trate com ceticismo.
- `threshold: None`: o bot **não vai emitir sinais** para esse ativo. É uma
  decisão, não um bug.

## Próximos passos sugeridos

- Features de derivativos (funding rate, open interest, basis) e fator BTC para altcoins.
- Meta-labeling: um modelo primário define o lado e o ML decide se aceita e o tamanho.
- Tuning com Optuna dentro do purged CV, contando as tentativas no Deflated Sharpe.
- Paper trading por algumas semanas e comparação do journal com o backtest antes de usar dinheiro real.

## Referências

- López de Prado, *Advances in Financial Machine Learning* (triple-barrier, purge/embargo, unicidade, meta-labeling)
- Bailey & López de Prado, *The Deflated Sharpe Ratio* / *The Probabilistic Sharpe Ratio*
- Documentação oficial de WebSocket da Binance: https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams
