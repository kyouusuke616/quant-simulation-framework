---
projeto: quant-simulation-framework
data: 2026-11-29
tipo: registro-de-entrega
epico: E9 (CLI, relatórios e visualização)
estado: E9.1, E9.2 e E9.3 concluídos e revisados (E9.1 em 2026-12-06); E9.4 fora de escopo
branch: claude/serene-clarke-qqq11r
---

# E9 — relatórios v2, gráficos e subcomandos do CLI (E9.1–E9.3)

## Objetivo

Integrar, serializar e visualizar o que os épicos concluídos e revisados já
entregam (E1, E2, E6), sem lógica quantitativa nova. Este registro não traz
resultados experimentais: os números citados abaixo são de testes e de replay.

## Decisões

1. **Schema v2 opt-in.** `run_simulation(..., schema_version=2,
   sampling=SamplingConfig(...))`. O padrão continua v1, para que o CLI (`main.py`,
   que não pode ser alterado enquanto o E7 está em andamento) e
   `tests/test_main.py` fiquem idênticos. O v1 permanece byte-idêntico; a
   fixture congelada `tests/fixtures/report_v1_synthetic.json` (SHA-256
   `ca330600…c18f7`), gerada pelo código de `a312089`, comprova isso.
2. **Amostragem.** `variance_reduction` ∈ {`none`, `antithetic`, `qmc`}, que é
   o enum real de `GbmSimulator`. A variável de controle é um estimador, não um
   modo de amostragem. Sobre a média terminal ela seria trivial (Y = X), por
   isso fica fora do `sampling` e do schema. O gráfico de convergência aceita
   séries `control` vindas de `control_estimator`.
3. **Pendências herdadas do E1.4 e do E2 (§15), resolvidas:**
   - VRF `inf` → `null` com nota (`json_safe_ratio`; `nan` → `ValueError`).
   - `risk_intervals` e o bloco v1 `convergence` só aparecem em `none`
     (i.i.d.); nos demais modos há `risk_intervals_omitted`.
   - O bloco ganhou `units` e `parameter_scope`.
4. **Estimador por modo:** `mean_estimator`, `antithetic_mean` (SE por pares) e
   `qmc_mean` (SE entre scrambles), todos importados dos módulos revisados.
5. **Convergência comparável.** `convergence_estimator` usa
   `convergence_with_estimator` com `evaluations_per_unit` = 1, 2 ou R, e
   `power2` no QMC.
6. **Medida e parâmetros.** `measure: "physical"`. `model_parameters` é
   organizado por modelo e traz unidades (mu em ano^-1, sigma em ano^-1/2).
7. **Schema publicado.** `docs/report-schema-v2.json` é validado por um
   validador de subconjunto (`tests/json_schema_subset.py`), sem dependência
   nova. Uma palavra-chave não suportada faz o teste falhar.
8. **Gráficos** em arquivo novo, `src/simulation/report_plots.py`, sem editar
   `plotting.py` e seguindo a nota de design escuro de 2026-11-18. Percentis
   são rotulados como percentis e ICs como ICs do estimador.
9. **E9.1 bloqueado.** Em 2026-11-28 havia uma sessão E7 ativa, e o E7 segue
   "pendente" na §15. Como o E7.3 edita `main.py`, o arquivo não foi tocado.
10. **`tomllib`/`tomli`.** Nenhuma dependência nova; `pyproject.toml` não foi
    alterado. Para executar a validação, uma `.venv` local foi criada com
    `pip install -e ".[dev]"`, que só instala dependências já declaradas.

## Equipe e fluxo

Todos os papéis foram acionados por delegação por instruções, com no máximo
dois especialistas ativos ao mesmo tempo:

1. O principal fez o E9.2. Em paralelo, o `frontend` fez o E9.3.
2. Commit `789a650`.
3. `testador_quant` e `revisor_quant` atuaram em paralelo.
4. O `corretor` corrigiu os achados (`e82ddbc`).
5. Nova revisão do `revisor_quant`: **aprovado**.

## Testes realmente executados

- **Suíte rápida, linha de base em `a312089`:** `pytest -q -m "not slow"` →
  2859 passed, 37 deselected.
- **Após as correções:**
  - `pytest -q` (completa) → 3126 passed, 1 skipped, 1 xfailed, 51 subtests.
  - `pytest -q -m "not slow"` → 3085 passed, 1 skipped, 41 deselected, 1 xfailed.
  - `ruff check` → OK.
  - `mypy` → OK (102 arquivos).
  - O skip é a verificação cruzada com `jsonschema`, que não está instalado na
    `.venv`.
- **Replay offline de um v1 pelo CLI para um destino novo** no scratchpad
  (`main.py --replay tests/fixtures/report_v1_synthetic.json --no-plot`):
  - O `report.json` saiu **byte-idêntico** à fixture.
  - risk = {expected_price 112.61297886196182, prob_loss 0.3671875,
    var 18.98077371857688, cvar 24.01614892186156}.
- **Revisor.** Sem mudanças em v1:
  - SHA idêntico entre o código antigo e o novo, com e sem diagnósticos.
  - `evaluations_per_unit` correto nos três modos.
  - O SE do estimador `none` coincide com o SE do IC da média.
- **Testador.** Lei: a média terminal fica a até 4·SE de s0·e^{μT} com N=4096
  (z = −0,22, −1,28 e −0,31 para none, antithetic e qmc); 11 adulterações
  foram rejeitadas.

## Limitações e pendências

- **P2 aberto (pré-requisito do E9.1):** `main.py --replay` de um v2
  antithetic/qmc refaz um run v1 i.i.d. sem aviso. O CLI ainda não grava v2.
- **Builders pendentes.** Só `single_asset_gbm` tem builder e replay v2.
  `merton_jump`/`kou_jump` (E4.1/E4.2 revisados em 2026-11-28, mas não
  marcados como concluídos na §15), `heston`, `garch_t` e `multi_asset_gbm`
  estão reservados no enum.
- **Por dependência:**
  - QQ-plot normal/t: aguarda o E7.1 concluído na §15.
  - Superfície de preço e volatilidade implícita, e subcomando `price` com MC:
    aguardam o E3.3+.
  - `diagnose`: aguarda o E7.1.
  - E4: E4.3/E4.4 com P2 pendentes.
  - E7 e E8: em outras sessões.
- **P3 abertos:**
  - `historical_data.ticker` não é comparado no replay (herdado).
  - Os testes de blocos de diagnóstico malformados cobrem só a v1. A v2 usa o
    mesmo helper, mas não tem caso explícito (lacuna de teste).
- **P3 fechados depois da entrega (`8edb8c9`, revisão aprovada):**
  - `simulation` com chave extra ou tipo errado, e `out_of_sample` ou
    `calibration_sensitivity` sem `protocol`/`configuration`, levantavam
    `TypeError`/`KeyError` (v1 e v2). Agora levantam `ValueError`.
  - 10 testes de regressão: falham sem a correção e passam com ela.
  - Suíte rápida: 3193 passed, 1 skipped, 45 deselected.
- **Obsidian:** vault não acessível nesta sessão de nuvem; este arquivo é o
  rascunho do registro.

## Atualização 2026-12-06 — E9.1 (subcomandos do CLI)

### Liberação
- Em 2026-12-06 a §15 passou a marcar E7.1–E7.3 e E4.1–E4.4 como concluídos e revisados.
- A sessão do E7 estava encerrada, sem trabalho pendente.
- Entre 2026-11-29 e 2026-12-05, verificações agendadas mantiveram o `main.py`
  intocado enquanto o E7 seguia em andamento.

### Fluxo e commits
1. `backend_quant` → construtores v2 por `report_kind` (`e2455ed`). A revisão
   aprovou com P3; as correções vieram em `b27a94b`.
2. `frontend` → CLI (`502423f`).
3. `testador_quant` → testes (`47abbb5`), em paralelo com o `revisor_quant`.
4. `corretor` → P3-1..P3-5 e P3-7 (`ebab9ff`) e depois N1 (`f2dfff6`).
5. O principal corrigiu N2 e o README (`1d5c248`).
6. As re-revisões aprovaram, sem achados restantes.

Todos os papéis foram acionados por delegação por instruções.

### Decisões
- **Modo plano idêntico.** Sem subcomando, o comportamento não muda e
  continua gravando v1. Os subcomandos gravam v2.
- **Simulação.** `simulate --model` só aceita `gbm`, único modelo com
  construtor v2 replayável. Merton, Kou, Heston e GARCH-t estão revisados,
  mas ficam pendentes de construtor.
- **Multiativo.** Exige `--correlation-from-history`: nenhuma correlação é
  assumida implicitamente. Pesos iniciais buy-and-hold com V0 = 1, mesma
  moeda e sem câmbio.
- **Preço.** `price` cobre só BS analítico e volatilidade implícita, sob Q
  (`r − q`). A volatilidade vem de `--vol` ou de `--vol-from-history`, nunca
  dos dois; o segundo emite o aviso P≠Q. O `mu` histórico nunca é usado.
- **Calibração e diagnóstico.** `calibrate` (E7.2) e `diagnose` (E7.1) gravam
  relatórios replayáveis.
- **`--config`.**
  - Precedência CLI > arquivo > padrão.
  - O CLI desliga flags (`--no-…`), remove valores (`--no-weights`…) e vence
    grupos exclusivos; o lado descartado fica registrado como `overridden_by_cli`.
  - Usa `tomllib` no 3.11+. No 3.10 dá erro claro; `tomli` não foi
    adicionado e `pyproject.toml` não mudou.
- **P2-1.** O `--replay` plano de um v2 refaz com o mesmo `sampling`. Com
  overrides, ou para outros tipos de relatório, o usuário é direcionado a
  `main.py replay`/`simulate`.
- **Pacote.** Renomeado de `app` para `gbm_cli`, para evitar colisão no
  site-packages.

### Testes realmente executados (HEAD `f2dfff6`)
- `pytest -q` (completa): **3688 passed, 1 skipped**, 51 subtests.
- `pytest -q -m "not slow"`: **3639 passed, 1 skipped, 49 deselected**.
- `ruff check`: OK. `mypy`: OK, 121 arquivos.
- `main.py --help`: sem diff em relação a `b27a94b`.
- `<sub> --help` dos 6 subcomandos: OK.
- Replay offline da fixture v1 para destinos novos: pelo `--replay` plano e
  pelo `replay`, ambos **byte-idênticos** à fixture. VaR 18.98077371857688,
  CVaR 24.01614892186156.
- O revisor confirmou, com reprodução:
  - `s0` na última data comum;
  - Σ C_i = CVaR;
  - preço BSM igual à fórmula independente, invariante ao `mu`;
  - gregas iguais às diferenças finitas;
  - schema `anyOf` rejeitando a mistura de ramos.

### Limitações e pendências
- **Construtores v2:** faltam para Merton, Kou, Heston e GARCH-t.
- **Gráficos:** QQ-plot (o E7.1 está concluído, mas o gráfico não foi
  implementado) e superfície de volatilidade implícita (E3.3).
- **Precificação:** `price` por MC e `--compare` aguardam o E3.3+ e o E3.9.
- **P3 abertos:**
  - P3-6: duplicação entre o `main.py` legado e o `gbm_cli`.
  - P3-c: `calibration/data.py` aceita chaves extras no topo do snapshot
    multiativo (o schema rejeita).
- **Ambiente:**
  - Os testes com TOML real são pulados no 3.10; o caminho de erro é coberto
    por simulação de versão.
  - Não houve execução real em Python 3.10/3.12 nem com outras versões de
    numpy, pandas e scipy.
- **Custo:** `risk --plots` e `replay` executam o modelo duas vezes, uma para
  validar e outra para refazer.
