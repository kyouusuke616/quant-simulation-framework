# E8 — Desempenho e memória (E8.1 benchmarks, E8.2 streaming)

> Rascunho também destinado ao vault Obsidian `AI Quant`: `~/.codex/quant-obsidian.json`
> não existe neste contêiner, então o registro no vault fica pendente.

## Objetivo
- **E8.1:** medir tempo e pico de memória de todos os simuladores em tamanhos fixos,
  de forma reproduzível, para localizar gargalos antes de qualquer otimização.
- **E8.2:** terminal em streaming (memória O(batch), independente de `steps`) para
  modelos dependentes de trajetória.
- **E8.3/E8.4:** parecer sobre Numba e float32 com base nas medições.

## Implementação
- `benchmarks/run_benchmarks.py` (+ `benchmarks/README.md`): 22 casos (GBM normal, t,
  antitéticas e QMC, paths e terminal; Merton e Kou; Heston QE-M e full truncation,
  paths e terminal em streaming; GARCH-t, paths e terminal; GBM multiativo).
  - Tempo: `time.perf_counter`, 1 aquecimento + 5 repetições, mediana, mín., máx.,
    IQR, desvio padrão. Cada chamada constrói o simulador (≈0,1 ms, desprezível).
  - Memória: `tracemalloc` numa chamada extra, fora da medição de tempo.
  - A estimativa de bytes de cada caso é calculada antes de simular e comparada com
    `MAX_WORKING_BYTES` (256 MiB); casos acima do orçamento são recusados.
  - Saída JSON com ambiente, configuração, semente (20261128) e convenção de RNG; o
    destino é aberto com modo `"x"` (nunca sobrescreve). Saídas brutas ficam fora do
    Git; só `benchmarks/results/summary-2026-11-29-e8.json` é versionado.
- `GarchTSimulator.generate_terminal(*, batch_size=None)` (`src/simulation/garch.py`,
  só adições): lote b roda todos os dias antes do lote b+1, com estado `(n_batch,)`.
  Orçamento `8 n + 8·_TERMINAL_WORK_VECTORS·batch`, com `_TERMINAL_WORK_VECTORS = 9`
  separado de `_WORK_VECTORS = 8` (este continua valendo para `generate_paths`).
- Heston já tinha `generate_terminal` em streaming (E5.1); Merton e Kou já têm terminal
  exato em uma etapa (`jump_diffusion.py` não foi tocado).

## Testes realmente executados
- `tests/test_garch_terminal.py` (backend): forma, determinismo, lote único igual a
  `generate_paths()[-1]`, validação de `batch_size`, erro de memória antes de alocar,
  casos degenerados, gancho de drift.
- `tests/test_streaming_terminal.py` (testador): n=40 000, lotes de 3 000 contra
  `generate_paths()[-1]` com semente independente, em y = ln(S_T/s0).

  | Modelo | z média | z variância | p KS | Contra a teoria |
  | --- | --- | --- | --- | --- |
  | GARCH-t (20 dias) | 0,51 | 0,95 | 0,60 | z média −0,36; z variância 0,41 |
  | Heston QE-M (24 passos) | −0,75 | −0,67 | 0,17 | z de E[S_T]: −1,00 / 0,42 |
  | Heston FT (24 passos) | −0,84 | −0,42 | 0,32 | z de E[S_T]: −0,77 / 0,69 |

  Memória (n=20 000, batch 2 000): o pico é idêntico com 10 e 200 passos (GARCH
  273 874 B; QE 581 768 B; FT 321 832 B), abaixo do orçamento.
- `tests/test_benchmarks_smoke.py` (marcador `slow`): todos os casos em tamanho mínimo.
- Revisão independente (`revisor_quant`, commit `757cbad`): 1 P1 (o carregador do
  smoke test não registrava o módulo em `sys.modules`; os 2 testes falhavam) e P3s
  (folga de vetores abaixo de lotes de 32 768; texto sobre construção fora do tempo;
  IQR com < 4 repetições; NaN latente; um caso com erro abortava o run). Tudo
  corrigido em `6d80012`. O pior caso medido depois é 8,23 vetores, com gancho
  array e lote de 1 024, abaixo de 9.
- Suítes em `6d80012`: `pytest -m "not slow"` 2950 passed; `pytest` 2989 passed;
  `ruff check` e `mypy` limpos.

## Resultados medidos
Ambiente: Intel Xeon @ 2,10 GHz, 4 CPUs, Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
sem variáveis de threads definidas. Run 1: árvore de trabalho antes do commit;
run 2: commit limpo `a614aa1`. Mediana em segundos (5 repetições); pico em MiB.

| Caso (steps × n) | Run 1 | Run 2 | Pico | Estimativa |
| --- | --- | --- | --- | --- |
| gbm_paths_none (252 × 65 536) | 0,769 | 0,987 | 126,5 | 126,5 |
| gbm_paths_t | 1,244 | 1,335 | 252,5 | 252,5 |
| gbm_paths_antithetic | 0,682 | 0,920 | 126,5 | 126,5 |
| gbm_paths_qmc (R=16) | 0,622 | 0,474 | 142,4 | 142,5 |
| gbm_terminal_none (n=2^20) | 0,018 | 0,023 | 8,0 | 8,0 |
| merton_paths | 0,932 | 1,189 | 127,0 | 129,5 |
| kou_paths | 0,964 | 1,307 | 127,1 | 129,5 |
| merton_terminal (n=2^20) | 0,068 | 0,060 | 8,3 | 8,5 |
| kou_terminal (n=2^20) | 0,123 | 0,112 | 8,4 | 8,5 |
| heston_qe_paths | 1,639 | 1,564 | 139,1 | 142,5 |
| heston_qe_terminal (batch 16 384) | 1,363 | 1,363 | 3,8 | 4,5 |
| heston_qe_terminal, 1 008 passos | 5,425 | 5,201 | 3,8 | 4,5 |
| heston_ft_paths | 0,768 | 0,707 | 131,0 | 142,5 |
| heston_ft_terminal | 0,592 | 0,606 | 1,8 | 4,5 |
| garch_paths | 0,852 | 0,785 | 144,8 | 146,3 |
| garch_paths_last_row (antes do E8.2) | 0,851 | 0,778 | 144,8 | 146,3 |
| garch_terminal (depois do E8.2) | 0,690 | 0,636 | 1,4 | 1,5 / 1,6 |
| garch_terminal, 1 008 passos | 2,838 | 2,292 | 1,4 | 1,5 / 1,6 |
| multi_asset_paths (4 ativos, n=16 384) | 0,446 | 0,430 | 127,6 | 127,6 |
| multi_asset_terminal (n=262 144) | 0,028 | 0,023 | 8,4 | 8,4 |

Antes/depois do E8.2 para o terminal GARCH: o pico cai de 144,8 MiB para 1,4 MiB
(≈105×) e o tempo de 0,78–0,85 s para 0,64–0,69 s. Com 4× mais passos, o tempo do
streaming cresce de forma aproximadamente linear e o pico não muda (Heston e GARCH).

Perfil (252 passos, n=65 536, 1 lote, mediana de 5):
- Heston QE: laço de passos 1,68 s, dos quais 0,68 s (40%) são sorteios do RNG e
  1,00 s aritmética; sem a correção martingale, 1,04 s.
- GARCH-t: terminal 0,70 s, dos quais 0,67 s (96%) são `standard_t`.

## Parecer E8.3 (Numba) e E8.4 (float32)
- **Recomendação: não implementar agora.** Nenhuma dependência foi instalada e
  `pyproject.toml` não foi alterado; a decisão é do usuário.
- **GARCH-t:** limitado pelo RNG (96%). Um kernel compilado não acelera
  `standard_t` do NumPy; trocar o gerador quebraria a igualdade bit a bit com
  `backtest.garch.simulate_cumulative`. Ganho esperado desprezível.
- **Heston QE-M:** é o único gargalo aritmético relevante (≈1,0 s de 1,7 s). Fundir
  o passo num kernel Numba poderia reduzir essa parte, mas os 40% de RNG continuam,
  então o ganho total esperado é no máximo ~2× (estimativa não medida). Custos:
  dependência opcional nova, dois caminhos para manter e teste de equivalência de lei.
  Alternativa sem dependência: reduzir temporários de `_qe_step` em NumPy, com
  benchmark antes/depois.
- **GBM/saltos:** limitados por RNG e por banda de memória numa matriz de 126 MiB;
  o terminal exato já é O(n) e rápido.
- **float32:** reduziria pela metade a memória das matrizes, mas mudaria o contrato
  `float64` de §2.2. O log-preço acumulado em float32 tem ~7 dígitos significativos:
  erro relativo de arredondamento ~6e-8 por operação, crescendo ~√steps ao acumular,
  e o RNG em float32 é outro fluxo. Não há ganho medido que justifique.

## Limitações
- Os benchmarks dependem da máquina, da quantidade de threads e da carga. Entre dois
  runs do mesmo código houve variação de até ~30% (gbm_paths_none 0,77 → 0,99 s);
  compare apenas números do mesmo run e veja o IQR no JSON.
- `tracemalloc` mede as alocações Python/NumPy, não a memória total do processo (RSS),
  buffers de threads ou fragmentação do alocador.
- Cada lei foi testada com uma única semente por caso, conforme §2.5.
- O ganho de Numba é uma estimativa, não uma medição.

## Próximos passos
- Decisão do usuário sobre E8.3 (Numba) e E8.4 (float32).
- Opcional: reduzir temporários do passo QE em NumPy, com benchmark antes/depois.
- Registro no vault Obsidian quando estiver acessível.
