# CLAUDE.md — contexto do projeto signal-bot

> Este arquivo passa o contexto da sessão em que o projeto foi criado
> (2026-11-20) para continuar em outro PC. Leia antes de mexer no código.

## Usuário e preferências
- Fala português (pt-BR); responda em português, de forma direta.
- Quer um bot de sinais cripto **liderado por ML**, com boas práticas de pesquisa e fontes de dados rápidas.
- Vai rodar numa máquina com **RTX 3060** (usar `engine: xgboost`, `device: cuda`).
- Seja **honesto sobre resultados**: o usuário perguntou quanto daria para ganhar. Nunca prometa retorno.

## Estado atual
- Código completo e testado: dados (REST + WebSocket Binance), features, triple-barrier,
  walk-forward com purge, PSR/DSR, gates de qualidade, bot ao vivo, Telegram, resumo diário.
- Dois perfis: `config.yaml` (swing 4h spot, só compras) e `config_daytrade.yaml` (15m futuros, 8h máx.).
- Testado ao vivo: WebSocket recebe candle fechado em ~10s; ciclo abrir → acompanhar → fechar → journal OK.
- Dados (`data/`) e modelos (`models/`) NÃO estão no git: rode `backtest` para gerar.

## Decisões tomadas (e por quê)
1. **Modelo pequeno e muito regularizado** (80 árvores, profundidade 3, min 400 amostras/folha).
   Medido por log-loss fora da amostra: o modelo maior (200 iter, 15 folhas) ficava ABAIXO da
   previsão ingênua; o pequeno ganhou da taxa base em 6/6 folds no BTC e no ETH 1h.
2. **Sem `class_weight="balanced"`**: distorcia a calibração das probabilidades.
3. **4h em vez de 1h**: no 1h nenhum ativo passou nos gates; no 4h o resultado foi melhor.
4. **Gates**: ganho de log-loss > 0, retorno OOS > 0, maioria dos folds positiva, DSR ≥ `min_dsr`.
   Se reprovar → `threshold=None` → o ativo não emite sinais (comportamento correto, não é bug).
5. **`n_configs_tested`** entra no Deflated Sharpe. Swing = 6 até agora. Incremente a cada config nova.

## Resultados (walk-forward OOS, líquido de custos)

### Swing 4h, só compras, 10 moedas (~3,5 anos OOS)
| | Retorno | Buy & hold | Max DD | DSR | Sinais |
|---|---|---|---|---|---|
| SOL | +12% | +227% | −61% | 0,05 | ligados |
| AVAX | +6% | −59% | −51% | 0,04 | ligados |
| DOGE | +44% | −26% | −46% | 0,09 | desligado (só 2/6 folds +) |
| XRP | +10% | +108% | −24% | 0,04 | desligado (só 2/6 folds +) |
| BTC, ETH, BNB, ADA, LINK, LTC | negativos | | | ~0 | desligados |

**Leitura honesta:** passar 2 de 10 moedas é compatível com sorte (há múltiplos testes também
entre moedas). DSR ≈ 0,05 → **sem edge estatisticamente comprovado**.

### Day trade 15m, futuros (~1,2 ano OOS)
- **10 de 10 moedas reprovadas.** Todas com retorno OOS negativo após custos:
  BTC −40%, ETH −14%, SOL −19%, XRP −38%, DOGE −36%, ADA −47%, AVAX −35%, LTC −13%;
  BNB e LINK nem geraram trades na validação. Win rate 44–52%, profit factor 0,63–0,92,
  DSR ≈ 0, no máximo 1/6 folds positivos.
- O modelo tem ganho de log-loss > 0 (prevê **volatilidade**: quando o preço vai andar), mas não
  prevê **direção** bem o suficiente para pagar ~0,12% de custo por trade em barreiras de 3×ATR(15m).
- Conclusão: **não usar o day trade com dinheiro** nesta versão. Caminhos para tentar: taxas
  maker (ordens limite, 0,02%), dados de order book/fluxo, barreiras assimétricas, ou filtrar
  só regimes de alta volatilidade.

### Experimentos anteriores (contexto)
- 1h, 3 moedas, modelo pequeno: todos reprovados (BTC −18%, ETH +3%, SOL −9%).
- 4h, 3 moedas, long+short: só SOL passou (+108% vs +227% buy&hold, DD −61%, DSR 0,44).

## Próximos passos combinados (ordem de prioridade)
1. **Dados novos** (maior ganho esperado): funding rate e open interest (Binance futures API),
   retorno do BTC como fator para as altcoins.
2. **Modelo único com todas as moedas** (cross-sectional): ~10× mais dados, menos overfitting.
   Precisa de um walk-forward por tempo com purge entre moedas.
3. **Gravar order book** (`<symbol>@depth@100ms`) desde já, para um futuro modelo de day trade com
   deep learning na GPU (tipo DeepLOB). Não existe histórico grátis: precisa gravar semanas/meses.
4. **Na GPU**: XGBoost-CUDA + Optuna dentro do purged CV (contar as tentativas no DSR); depois
   testar LSTM/TCN/TFT no MESMO walk-forward e só adotar se ganhar do GBM fora da amostra.
5. Paper trading (`live`) por 1–3 meses e comparar `data/journal_*.csv` com o backtest.

## Comandos
```bash
.venv/bin/python -m signalbot backtest [--config config_daytrade.yaml] [--symbols BTCUSDT]
.venv/bin/python -m signalbot report | scan | live
```
Um backtest completo leva ~15 min (swing, 10 moedas, CPU) e ~35 min (day trade). A 1ª vez baixa os dados.

## Mapa do código
- `signalbot/data.py` — REST com fallback `data-api.binance.vision`, cache em CSV, WebSocket com reconexão.
- `signalbot/features.py` — 37 features; a MESMA função é usada no treino e no ao vivo.
- `signalbot/labeling.py` — triple-barrier conservador (toque duplo = stop) + pesos por unicidade.
- `signalbot/model.py` — motores (sklearn / lightgbm / xgboost+GPU), `decide`, `simulate`, `select_threshold`.
- `signalbot/backtest.py` — walk-forward com purge, PSR, DSR, `summarize`.
- `signalbot/trainer.py` — treina o modelo final + gates.
- `signalbot/live.py` — loop ao vivo, journal, estado JSON, retreino, resumo diário.
