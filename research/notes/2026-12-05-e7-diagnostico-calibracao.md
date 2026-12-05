# E7 — Diagnóstico do GBM, incerteza de calibração e dados offline

- **Data:** 2026-12-05 (trabalho iniciado em 2026-11-28; houve interrupções por limite de API)
- **Branch:** `claude/serene-clarke-qqq11r`
- **Épico:** E7 de `docs/plano-expansao.md` (E7.1 → E7.2 → E7.3)
- **Coordenação:** agente principal seguindo `AGENTS.md`, com no máximo dois especialistas
  ativos ao mesmo tempo. Todos os especialistas foram acionados por **delegação por
  instruções** (as `developer_instructions` de `.codex/agents/*.toml` incluídas na tarefa);
  nenhum perfil nativo foi carregado.
- **Ambiente:** o container não tinha SciPy, ruff, yfinance nem `.venv`. Usei uma venv
  isolada no scratchpad, fora do repositório (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
  pandas 3.0.5, ruff 0.17.6, mypy 2.4.1). Nenhuma dependência foi adicionada ao projeto.

## Objetivo e hipótese

O simulador assume um GBM com log-retornos diários i.i.d. normais e parâmetros (μ, σ)
fixos, iguais à estimativa histórica. O E7 torna explícitas três fontes de erro que até
aqui ficavam misturadas:

1. **Erro Monte Carlo:** já tratado no E1 (`interval_kind: "monte_carlo_estimator"`).
2. **Incerteza de calibração:** variabilidade amostral de (μ̂, σ̂)
   (`interval_kind: "calibration_uncertainty"`).
3. **Erro de modelo:** se o GBM i.i.d. normal descreve os dados. Os diagnósticos do E7.1
   respondem a isso.

O E7 também torna o acesso a dados reprodutível sem rede.

## Implementação e arquivos

### E7.1 — `src/validation/diagnostics.py`

`gbm_diagnostics(returns, *, lags=(5, 10, 20), arch_lags=5, alpha=0.05, holm=False)`
recebe log-retornos diários e aplica:

| Teste | Fórmula | g.l. | Fonte |
| --- | --- | --- | --- |
| Jarque–Bera | `n/6·(g1² + g2²/4)` (via `scipy.stats.jarque_bera`) | χ²(2) | Jarque e Bera (1980, 1987) |
| Anderson–Darling | `A* = A²(1 + 0,75/n + 2,25/n²)`; p-valor fechado em 4 faixas | — | D'Agostino e Stephens (1986), Tab. 4.9; Stephens (1974) |
| Ljung–Box em r | `Q = n(n+2)Σρ̂_k²/(n−k)` | χ²(h) | Ljung e Box (1978) |
| Ljung–Box em ε² = (r−r̄)² | idem | χ²(h) | McLeod e Li (1983) |
| ARCH-LM | `(n−q)·R²` de ε²_t sobre 1 e ε²_{t−1..t−q} | χ²(q) | Engle (1982) |
| Assimetria e curtose em excesso | g1 e g2 com SE exato sob normalidade | normal | Joanes e Gill (1998) |

Detalhes:

- **Lags:** Ljung–Box em 5, 10 e 20; ARCH-LM com q = 5.
- **Anderson–Darling:** para A* ≥ 10, o p-valor é fixado em 3,7e-24, com
  `pvalue_bound: "upper"` e uma nota. É a convenção do `nortest::ad.test`, conferida
  como implementação independente.
- **Testes múltiplos:** a saída avisa que os p-valores múltiplos não estão corrigidos. A
  correção de Holm (1979) é opcional (`holm=True`; `holm_adjust` é pública).
- **Degenerados:**
  - série constante até arredondamento, n < 8, lags ≥ n, lags inválidos ou duplicados
    e memória do ARCH-LM acima de `MAX_WORKING_BYTES` → `ValueError`;
  - ε² constante → LB(ε²) e ARCH-LM `None`, com nota, e excluídos do Holm.

### E7.2 — `src/calibration/uncertainty.py`

| Função | O que calcula |
| --- | --- |
| `drift_standard_error` | `SE(mu) = √(252σ_a²/n + σ_a⁴/(2(n−1)))`, IC normal e aviso obrigatório: o SE do drift anual ≈ σ/√anos é enorme em amostras curtas |
| `sigma_chi2_interval` | IC pivotal χ²(n−1), válido só sob normalidade i.i.d. |
| `sigma_block_bootstrap_interval` | MBB de Künsch (1989), reutiliza `forecasting.uncertainty.block_indices`, L padrão `max(10, ⌈n^{1/3}⌉)` |
| `propagate_parameter_uncertainty` | *parameter bootstrap*, paramétrico ou por blocos; métricas analíticas via `validation.calibration_sensitivity._terminal_metrics`, importada sem alteração |
| `uncertainty_decomposition` | três seções rotuladas e separadas: `monte_carlo_error`, `calibration_uncertainty`, `model_error` |

### E7.3 — dados

- **`src/calibration/providers.py`:** `PriceProvider` (Protocol) com
  `fetch(ticker, period) -> pd.Series`. Implementações:
  - `YFinanceProvider`, o padrão;
  - `CsvPriceProvider`, com colunas `date` e `close` validadas por `validate_prices`.
    O CSV rejeita datas com fuso e ignora o período.
- **`src/calibration/cache.py`:** `SnapshotCache` guarda o formato de `historical_snapshot`
  com chave `(ticker, period, retrieved_at)`.
  - O nome do arquivo é seguro e injetivo (percent-encoding mais hash da chave).
  - A publicação é atômica e nunca sobrescreve uma entrada.
  - `load` e `latest` verificam o sha256.
  - O módulo não importa yfinance.
- **`main.py`:**
  - `--offline` exige `--cache-dir`, não usa a rede e não consulta fundamentos.
  - `--prices-csv PATH` grava `requested_period: "full_file"`.
  - `--cache-dir DIR` grava novos snapshots.
  - `--offline` e `--prices-csv` são mutuamente exclusivos; `--replay` rejeita as três flags.
  - Sem as flags, o comportamento é o anterior: `tests/test_main.py` passa sem modificação.

## Metodologia de validação

Todos os testes usam semente fixa e tolerâncias justificadas no docstring (plano §2.5).
Os testes de muitas réplicas têm uma versão rápida e uma versão `slow`. A mutação foi
feita sempre em cópias no scratchpad.

## Resultados medidos

Os números abaixo foram medidos pelos especialistas.

### E7.1 — tamanho sob H0

Dados normais, n = 750, α = 0,05, 500 réplicas, semente 20261128. Banda aceita
[0,0208; 0,0792] (α ± 3 SE binomial). Remedido em 2026-12-05 na versão final, com
LB sobre ε² = (r − r̄)²; antes da mudança, o LB(r²) dava 0,040 / 0,038 / 0,050.

| Teste | Taxa de rejeição |
| --- | --- |
| JB | 0,068 |
| AD | 0,060 |
| LB(r), lags 5/10/20 | 0,044 / 0,030 / 0,050 |
| LB(ε²), lags 5/10/20 | 0,042 / 0,038 / 0,050 |
| ARCH-LM | 0,046 |
| z de assimetria | 0,068 |
| z de curtose | 0,060 |

O 0,068 do JB fica +1,85 SE acima de 0,05. Com 20 000–40 000 réplicas o revisor mediu o
JB **conservador** em amostra pequena: 0,0299 ± 0,0009 com n = 30 e 0,048 com n = 750.

### E7.1 — poder sob GARCH(1,1) normal

| Parâmetros | Réplicas e semente | ARCH-LM(5) | LB(r², 10) |
| --- | --- | --- | --- |
| α = 0,15, β = 0,80, n = 750 | R = 500, semente 7101 | 1,00 | 1,00 |
| α = 0,10, β = 0,85 (exploratório) | R = 500, semente 7103 | 0,968 | 0,978 |

O limiar de 80% está justificado com folga. Na mesma rodada (semente 7101, versão final),
o LB(ε²) com lags 5/20 deu 1,00/0,998, o JB 0,812 e o AD 0,704. O LB(r) rejeitou
0,29–0,34, porque sob GARCH ele rejeita em excesso (H0 de não autocorrelação verdadeira,
mas os ρ̂_k são heteroscedásticos). Por isso os testes não exigem que ele aceite H0.

### E7.1 — Holm

FWER medido sob H0 global com m = 10: 0,0491 (R = 20 000, semente 99). O valor exato é
0,04889.

### E7.2 — cobertura dos ICs de σ (nível 95%)

| Cenário | Método | Cobertura medida |
| --- | --- | --- |
| Normal, n = 750 | χ² | 0,9605 (R = 2000, semente 102); 0,9633 (R = 300, semente 101) |
| Normal, n = 750, L = 10 | bootstrap por blocos | 0,96 (R = 300, B = 999, semente 202); 0,95 (R = 100) |
| GARCH α = 0,10, β = 0,85, n = 750, R = 300, B = 999, semente 302 | χ² | 0,47 |
| idem | bootstrap por blocos | 0,68 |

No cenário GARCH, a largura do IC por blocos ficou 1,61× a do χ².

Outras medições de cobertura sob GARCH (α = 0,10, β = 0,85):

| Fonte | χ² | Bootstrap por blocos |
| --- | --- | --- |
| Pesquisador | 0,36–0,47 | 0,70–0,79 conforme L (10/25/50) |
| Revisor, R = 300 | 0,427 ± 0,029 | 0,697 ± 0,027 com L = 10; 0,793 ± 0,023 com L = 30 |
| Testador, várias sementes, L = 10 | — | 0,59–0,68 |

**Conclusão:** sob GARCH persistente o bootstrap por blocos cobre bem menos que o nominal,
mas muito mais que o χ². Por isso o teste exige ganho pareado sobre o χ² e um piso
justificado, não a cobertura nominal. Este é um **desvio registrado** do critério
"cobertura razoável".

### E7.2 — SE do drift

Parâmetros σ_a = 0,3, μ = 0,08, n = 750. O SE teórico é 0,1739.

| Réplicas e semente | DP empírico de μ̂ | `se_mu` médio | Cobertura do IC de mu |
| --- | --- | --- | --- |
| R = 3000, semente 502 | 0,1735 | 0,1738 | 0,9477 |

A dispersão de σ* paramétrico foi 0,00768; a teoria σ̂/√(2(n−1)) dá 0,00772.

### Mutação

| Escopo | Mutantes mortos |
| --- | --- |
| E7.1 | 35/38. Sobreviventes: `ndarray_list`, equivalente; `r2_noclip`, praticamente equivalente; `budget_512`, mesmo valor de constante |
| E7.2 (duas suítes) | 22/22 |
| E7.3 | 10/10 (testador); 30/31 (revisão das correções; 1 equivalente) |

## Testes e verificações executados

Venv do scratchpad, `MPLBACKEND=Agg`, sobre `caa9c6c`; o README e a nota vêm
depois, sem código:

| Comando | Resultado |
| --- | --- |
| `python -m pytest -q -m "not slow"` | 3304 passed, 45 deselected, 51 subtests passed (73,8 s) |
| `python -m pytest -q` | 3349 passed, 51 subtests passed (257 s) |
| `python -m ruff check` | All checks passed! |
| `python -m mypy` | Success: no issues found in 111 source files |

- `tests/test_main.py` passou sem modificação, e nenhum teste preexistente foi alterado
  pelo E7.
- Arquivos congelados intocados: `src/risk/statistics.py`, `src/backtest/**`,
  `research/experiments/**`, `research/tail-risk/**`, simuladores,
  `forecasting/uncertainty.py` e `validation/calibration_sensitivity.py`.

Revisões independentes (`revisor_quant`, somente leitura):

| Tarefa | Revisão inicial | Correções | Nova revisão |
| --- | --- | --- | --- |
| E7.1 | 2 P2 + 7 P3 | `3fc0bf8` | 4 P3 → `b2e4e5c`; 5 P3 → `72d65fd` |
| E7.2 | 1 P2 + 10 P3 | `b2e4e5c` | aprovada; P3 → `72d65fd` |
| E7.3 | 1 P2 + 6 P3 | `caa9c6c` | aprovada; 4 P3 abertos (ver §15) |

## Limitações

- **p-valores múltiplos:** não são corrigidos por padrão. Holm é opcional e conservador
  sob dependência.
- **Poder em amostras curtas:** com 1–3 anos de dados os testes de normalidade e de ARCH
  têm poder limitado. Não rejeitar não confirma o GBM.
- **Aproximações assintóticas:** JB, LB e ARCH-LM são assintóticos. Em n pequeno o tamanho
  real se afasta do nominal; com n = 30, por exemplo, o JB ficou em 0,03 e o LB lag 20 em
  0,088.
- **Bootstrap por blocos:** o resultado depende do tamanho do bloco L e subcobre sob
  volatilidade persistente (ver tabela). O IC χ² só vale sob normalidade i.i.d.
- **Faixa paramétrica de σ:** é uma faixa percentil de *plug-in*, não um IC pivotal, e
  cobre menos que o nominal com n pequeno (exata: 0,893 com n = 10; 0,931 com n = 30).
- **Incerteza de calibração:** é a distribuição amostral frequentista dos estimadores sob
  o modelo. Não é intervalo preditivo nem posterior, não inclui erro de modelo e não
  constitui previsão.
- **Cache não é *point-in-time*:** `retrieved_at` é o momento do download, os preços
  ajustados do yfinance podem ser revisados retroativamente e o `period` é relativo à data
  do download.
- **Hash do snapshot:** o sha256 do `historical_snapshot` cobre só as observações.
  Metadados como `source` não ficam protegidos (propriedade de `report.py`).
- **Fontes primárias:** não foram lidas na sessão. As citações vêm do conhecimento dos
  especialistas e da documentação do SciPy. Os coeficientes do AD foram conferidos contra
  o `nortest`.
- **Obsidian:** o vault não estava acessível neste container (`~/.codex` ausente). Esta
  nota serve de rascunho.

## Próximos passos

- **E9.2:** integrar diagnósticos e incerteza de calibração ao relatório JSON (schema v2).
- **E9.1:** subcomando `diagnose` na CLI. O QQ-plot do E9.3 depende do E7.1.
- **Bootstrap:** avaliar o bootstrap estacionário (Politis e Romano), ou um bloco escolhido
  pelos dados, para melhorar a cobertura sob GARCH.
- **Cache:** decidir se o hash do snapshot deve cobrir também os metadados.
- **P3 abertos do E7.3:**
  - N1/N2: arquivo corrompido de outra chave com `_`, ou de outro período, gera
    `ValueError` fail-closed em vez da dica.
  - N3: faltam dois testes de regressão do filtro por prefixo.
  - N4: `format="ISO8601"` aceita `2024-01` e `20240102` e requer pandas ≥ 2.0, que não
    está fixado em `pyproject.toml`.
- **Contratos novos do E7.2 a confirmar pelo usuário:** `block_length` explícito > n →
  `ValueError`; `MAX_DRAWS = 1e6`; n ≤ 2 097 152 no bootstrap.
