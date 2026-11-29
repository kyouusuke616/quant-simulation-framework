---
projeto: quant-simulation-framework
data: 2026-11-29
tipo: registro-de-entrega
epico: E9 (CLI, relatórios e visualização)
estado: E9.2 e E9.3 concluídos e revisados; E9.1 bloqueado; E9.4 fora de escopo
branch: claude/serene-clarke-qqq11r
---

# E9 — relatórios v2 e gráficos (E9.2, E9.3); E9.1 bloqueado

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
