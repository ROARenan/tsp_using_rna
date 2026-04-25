# Plano de Implementação

## Visão Geral

Este plano converte o design do sistema TSP com AG + RNA em uma sequência de
tarefas incrementais de codificação. Cada tarefa é discreta, construível sobre
as anteriores e termina integrando o novo código ao fluxo existente, sem deixar
código órfão. O foco é exclusivamente em escrever, modificar e testar código
Python utilizando apenas `numpy`, `pandas`, `matplotlib` e a biblioteca padrão.

Convenções adotadas:

- Linguagem de implementação: **Python** (conforme design, sem pseudocódigo a
  resolver).
- Testes de propriedade (PBT) implementados com `unittest` + geradores do
  `numpy.random.default_rng`, mínimo de 100 iterações por propriedade, cada
  teste anotado com a tag `# Feature: tsp-ga-with-neural-network, Property N`.
- Sub-tarefas marcadas com `*` são opcionais (testes): podem ser puladas para
  um MVP mais rápido, mas são fortemente recomendadas para validar as 13
  propriedades consolidadas no design.
- Referências aos requisitos aparecem em `_Requisitos: X.Y_` ao final de cada
  tarefa, e referências às propriedades em sub-tarefas de PBT seguem o padrão
  `**Propriedade N: ...**` / `**Valida: Requisitos X.Y**`.

## Tarefas

- [x] 1. Scaffolding do projeto e restrição de bibliotecas
  - [x] 1.1 Criar estrutura de diretórios e arquivos vazios dos módulos
    - Criar `src/tsp_utils.py`, `src/genetic_algorithm.py`,
      `src/neural_network.py`, `src/main.py`, `src/report_generator.py`
      com docstrings de módulo e `__all__` iniciais
    - Criar pastas `tests/`, `templates/`, `results/`, `figures/`
      (incluir `.gitkeep` nas pastas de saída vazias)
    - Criar `requirements.txt` com `numpy`, `pandas`, `matplotlib` em versões
      fixas e `README.md` mínimo descrevendo a execução via `main.py`
    - _Requisitos: 10.1, 10.5, 10.6, 13.3_

  - [ ]* 1.2 Escrever teste estático de restrição de bibliotecas
    - Criar `tests/test_imports.py` que percorre todos os `.py` do projeto,
      faz `ast.parse` e falha se algum import estiver fora do conjunto
      `{numpy, pandas, matplotlib, random, time, os, argparse, ast,
      dataclasses, pathlib, typing, unittest, subprocess, re, math,
      itertools, collections, json, sys}`
    - _Requisitos: 10.6, 10.7_

  - [x] 1.3 Criar esqueleto do template LaTeX do artigo
    - Criar `templates/artigo_template.tex` espelhando a estrutura de
      `artigo_sample.tex` (mesmos `\usepackage`, `\begin{titlepage}` em
      português, mesmas seções na mesma ordem)
    - Ajustar título, autores e seções para o tema TSP com AG + RNA
    - Inserir placeholders `{{CHAVE}}` nos pontos onde valores numéricos,
      a tabela de resultados e legendas serão injetados
    - _Requisitos: 14.1, 14.2, 14.3, 14.6_

- [ ] 2. Implementar `tsp_utils.py` (I/O, matriz de distâncias, visualização)
  - [ ] 2.1 Implementar `load_dataset` e `select_instance`
    - `load_dataset(path)` lê o CSV com `pandas`, normaliza nomes de coluna
      tolerando variações (`city_id`/`id`, `x`/`X`, `y`/`Y`) e valida
      presença + tipos numéricos das três colunas
    - Lançar `FileNotFoundError` se `path` não existir e `ValueError`
      descritivo se o CSV não contiver as colunas esperadas
    - `select_instance(df, size, seed)` retorna 20/50/len(df) cidades para
      `'pequena'/'média'/'grande'`, usando `df.sample(n=K, random_state=seed)`
      para determinismo
    - _Requisitos: 1.1, 1.2, 1.3, 1.4, 1.8, 15.1_

  - [ ] 2.2 Implementar `build_distance_matrix` e `route_distance`
    - `build_distance_matrix(coords)` calcula `D` vetorizadamente via
      `coords[:,None,:] - coords[None,:,:]`, simetriza com
      `D = 0.5*(D + D.T)` e zera a diagonal com `np.fill_diagonal`
    - `route_distance(route, D)` usa `D[route, np.roll(route, -1)].sum()`
      para fechar o ciclo com uma única soma vetorizada
    - _Requisitos: 1.5, 1.6, 1.7, 2.3_

  - [ ]* 2.3 PBT: matriz de distâncias simétrica com diagonal zero
    - **Propriedade 1: Matriz de distâncias é simétrica com diagonal zero**
    - **Valida: Requisitos 1.5, 1.6, 1.7**
    - Criar `tests/test_properties.py::test_distance_matrix_symmetric_zero_diag`
      com 100 iterações, gerando `N ∈ [2, 50]` coordenadas aleatórias via
      `gen_coords(rng)` e asserindo `np.allclose(D, D.T)` e
      `np.all(np.diag(D) == 0.0)`

  - [ ]* 2.4 PBT: invariância da distância por rotação e reflexão
    - **Propriedade 2: Distância da rota é invariante por rotação cíclica e
      reflexão**
    - **Valida: Requisitos 2.6, 2.7**
    - Em `tests/test_properties.py::test_route_distance_invariant_under_rotation_and_reflection`,
      gerar 100 vezes uma matriz `D` simétrica válida e uma permutação `r`,
      sortear `k` aleatório e asserir
      `np.isclose(route_distance(r, D), route_distance(np.roll(r, k), D))`
      e `np.isclose(route_distance(r, D), route_distance(r[::-1], D))`

  - [ ] 2.5 Implementar `plot_route`
    - Função gera um scatter das cidades e plota as arestas da rota
      (incluindo o fechamento da última para a primeira) com título e
      rótulos em português; cria o diretório de saída se não existir via
      `os.makedirs(..., exist_ok=True)`
    - Salvar PNG em `out_path`; fechar a figura com `plt.close(fig)` para
      evitar vazamento de memória em execuções longas
    - _Requisitos: 12.3, 12.4, 12.5, 12.6_

  - [ ]* 2.6 Testes de exemplo do `tsp_utils`
    - Criar `tests/test_tsp_utils.py` com: carregamento do CSV real,
      `FileNotFoundError` para caminho inválido, `ValueError` para CSV
      malformado (coluna ausente), seleção das 3 instâncias retornando
      tamanhos esperados, distância de uma rota conhecida (triângulo
      3-4-5 com volta), e rota degenerada com distância 0 via
      `route_distance` em permutação onde todas as cidades coincidem
    - _Requisitos: 1.1–1.4, 2.3, 2.5_

- [ ] 3. Checkpoint — garantir que `tsp_utils` está completo e testado
  - Rodar `python -m unittest discover -s tests` e garantir que todos os
    testes passam; perguntar ao usuário caso surjam dúvidas.

- [ ] 4. Implementar `neural_network.py` (RNA classificadora de arestas)
  - [ ] 4.1 Implementar a classe `EdgeClassifier` com `__init__` e utilitários
    - Definir `__init__(input_dim=6, hidden_dim=8, seed=None)` inicializando
      `rng = np.random.default_rng(seed)` e pesos `W1, b1, W2, b2` com
      `rng.uniform(-0.25, 0.25, ...)`, consistente com `artigo_sample.tex`
    - Implementar função privada `_sigmoid(x)` com
      `1/(1+np.exp(-np.clip(x, -500, 500)))` para evitar overflow
    - Inicializar `self._trained = False`
    - _Requisitos: 8.1, 8.2, 8.7, 15.6_

  - [ ] 4.2 Implementar `forward` e `predict_batch`
    - `forward(X)` realiza `z1 = X @ W1.T + b1`, `a1 = sigmoid(z1)`,
      `z2 = a1 @ W2.T + b2`, `ŷ = sigmoid(z2).ravel()`; armazena cache
      `(X, z1, a1, z2, ŷ)` para uso no backward
    - `predict_batch(X)` é um alias vetorizado do forward sem cachear
      (usado em `nn_guided_route` e `ox_crossover_rna`)
    - _Requisitos: 8.2, 8.3_

  - [ ]* 4.3 PBT: forward produz shape correto e valores em (0,1)
    - **Propriedade 8: Forward da RNA produz shape correto e valores em
      (0,1)**
    - **Valida: Requisito 8.3**
    - Em `tests/test_properties.py::test_nn_forward_shape_and_range`,
      iterar 100 vezes gerando `B ∈ [1, 64]` e `X = rng.uniform(0, 1,
      size=(B, 6))`, asserindo `out.shape == (B,)` e
      `np.all((out > 0) & (out < 1))`

  - [ ] 4.4 Implementar `train` com backprop manual (MSE, online)
    - Loop de `epochs`: embaralha índices com `self.rng`, percorre amostras
      e aplica a regra de atualização do design (outer products, gradiente
      local da sigmoid `a*(1-a)`)
    - Ao final de cada época, registra `loss_epoca = mean((ŷ - y)²)` em
      uma lista e a retorna; marca `self._trained = True`
    - _Requisitos: 8.4, 8.5_

  - [ ]* 4.5 PBT: convergência da RNA em dataset linearmente separável
    - **Propriedade 9: Treinamento da RNA converge em dataset linearmente
      separável**
    - **Valida: Requisitos 8.5, 8.8**
    - Em `tests/test_properties.py::test_nn_convergence_on_separable_dataset`,
      iterar 100 vezes gerando um hiperplano aleatório e 50 exemplos
      balanceados (via `gen_separable_dataset`) e asserir
      `losses[-1] < losses[0]` e que pelo menos 80% das transições
      `losses[t+1] <= losses[t]` são não crescentes (com `input_dim=d`
      configurado para o dataset sintético)

  - [ ] 4.6 Implementar `predict_edge` com guarda de não treinamento
    - `predict_edge(x)` lança `RuntimeError("RNA não foi treinada: chame
      .train(...) antes")` quando `self._trained` é `False`
    - Caso contrário, retorna `float(self.forward(x[None, :])[0])`
    - _Requisitos: 8.6, 15.6_

  - [ ]* 4.7 PBT: predict determinístico pós-treino
    - **Propriedade 10: Predict da RNA treinada é determinístico**
    - **Valida: Requisito 8.6**
    - Em `tests/test_properties.py::test_predict_is_deterministic`, treinar
      uma RNA breve (10 épocas) sobre 100 entradas distintas geradas e
      asserir `predict_edge(x) == predict_edge(x)` em chamadas consecutivas

  - [ ] 4.8 Implementar `edge_features` e `build_training_set`
    - `edge_features(i, j, coords, D, norm_ctx)` retorna vetor de 6
      features normalizadas: `x_i_n, y_i_n, x_j_n, y_j_n, d_ij_n,
      d_ij_rank_n` conforme design; `norm_ctx` carrega `min`/`max` do
      dataset e `D[D>0]`
    - `build_training_set(coords, D, rng)` gera N rotas pelo vizinho mais
      próximo (uma por cidade de partida) como positivos, N rotas
      aleatórias filtradas pelo critério do percentil 75 como negativos,
      balanceia via subsampling e retorna `(X, y)` embaralhados
    - _Requisitos: 9.1, 9.2, 9.3_

  - [ ]* 4.9 PBT: dataset de treino contém ambas classes e shapes
    consistentes
    - **Propriedade 12: Dataset de treino da RNA contém exemplos das duas
      classes e shapes consistentes**
    - **Valida: Requisito 9.2**
    - Em `tests/test_properties.py::test_training_set_has_both_classes_and_shapes`,
      iterar 100 vezes com `N ∈ [4, 20]` gerando coordenadas aleatórias e
      asserir `X.shape == (M, 6)`, `y.shape == (M,)`, `(y == 0).any()` e
      `(y == 1).any()`

  - [ ]* 4.10 Testes de exemplo da `neural_network`
    - Criar `tests/test_neural_network.py` com: shapes corretos de
      `W1, b1, W2, b2` após construtor, erro ao chamar `predict_edge`
      antes do treino, histórico de perda não vazio após `train(epochs=10)`,
      e smoke test do `build_training_set` sobre uma instância pequena
    - _Requisitos: 8.1, 8.2, 8.4, 15.6_

- [ ] 5. Implementar `genetic_algorithm.py` (núcleo do AG)
  - [ ] 5.1 Implementar `GAConfig`, `GAResult` e `validate_config`
    - Usar `@dataclass` para `GAConfig` (com defaults do design) e
      `GAResult` (com `best_individual`, `best_fitness`, `best_distance`,
      `history_best`, `history_mean`, `elapsed_seconds`)
    - `validate_config(config, N)` aplica as 6 validações listadas na
      Camada 2 do design, com mensagens descritivas
    - _Requisitos: 15.1, 15.2, 15.3, 15.4_

  - [ ] 5.2 Implementar `fitness` e `assert_valid_permutation`
    - `fitness(route, D)` calcula `route_distance` e retorna
      `np.finfo(float).max` quando `dist == 0.0`, senão `1.0 / dist`
    - `assert_valid_permutation(route, N, stage)` ativa quando
      `os.environ.get('TSP_DEBUG', '1') == '1'`; levanta `ValueError` com
      `stage` identificando o operador responsável
    - _Requisitos: 2.1, 2.4, 2.5, 15.5_

  - [ ] 5.3 Implementar `init_population` (ramo puramente aleatório)
    - Gerar `P` permutações via `rng.permutation(N)` e empilhar em array
      `(P, N)` de `int64`; aceitar `nn=None` como modo AG_Puro
    - _Requisitos: 3.1, 3.2, 3.3_

  - [ ] 5.4 Implementar `tournament_selection` e `roulette_selection`
    - `tournament_selection(pop, fit, K, rng)`: sorteia K índices sem
      reposição, retorna o de maior fitness (e seu índice)
    - `roulette_selection(pop, fit, rng)`: usa probabilidades proporcionais
      a `fit / fit.sum()`, com fallback para uniforme se a soma for 0
    - _Requisitos: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [ ]* 5.5 PBT: torneio retorna o melhor entre os amostrados
    - **Propriedade 5: Seleção por torneio retorna o indivíduo de maior
      fitness entre os participantes**
    - **Valida: Requisitos 4.1, 4.2, 4.5**
    - Em `tests/test_properties.py::test_tournament_returns_best_of_sampled`,
      iterar 100 vezes gerando população `(P, N)` e fitness uniforme,
      executar o torneio retornando também os índices sorteados, e asserir
      que o fitness retornado é `>=` ao de todos os outros participantes

  - [ ] 5.6 Implementar `ox_crossover` e `pmx_crossover`
    - Seguir os pseudocódigos do design: OX preenche o filho com o
      segmento `[a..b]` de `p1` e completa com `p2` na ordem; PMX usa
      mapeamento parcial para resolver conflitos fora do segmento
    - Chamar `assert_valid_permutation(filho, N, "after_ox"/"after_pmx")`
      antes de retornar
    - _Requisitos: 5.1, 5.2, 5.3, 5.4, 5.5_

  - [ ]* 5.7 PBT: crossover de pais idênticos é identidade
    - **Propriedade 4: Crossover de pais idênticos é a identidade**
    - **Valida: Requisito 5.4**
    - Em `tests/test_properties.py::test_crossover_of_identical_parents_is_identity`,
      iterar 100 vezes gerando uma permutação `p` e verificar
      `np.array_equal(ox_crossover(p, p, rng), p)` e
      `np.array_equal(pmx_crossover(p, p, rng), p)`

  - [ ] 5.8 Implementar operadores de mutação
    - Implementar `swap_mutation`, `inversion_mutation` e
      `scramble_mutation` conforme pseudocódigos; todos respeitam a
      taxa `rate` via `rng.random()` e preservam a validade da permutação
    - _Requisitos: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

  - [ ]* 5.9 PBT: mutação com taxa zero é identidade
    - **Propriedade 6: Mutação com taxa zero é a identidade**
    - **Valida: Requisito 6.5**
    - Em `tests/test_properties.py::test_mutation_with_zero_rate_is_identity`,
      parametrizar sobre os 3 operadores e iterar 100 vezes asserindo
      `np.array_equal(op(ind, rate=0.0, rng), ind)`

  - [ ]* 5.10 PBT: todos os operadores preservam a validade da permutação
    - **Propriedade 3: Todos os operadores produzem permutações válidas**
    - **Valida: Requisitos 2.2, 3.2, 5.3, 6.4, 9.6**
    - Em `tests/test_properties.py::test_all_operators_preserve_permutation_validity`,
      parametrizar sobre `{init_population, ox_crossover, pmx_crossover,
      swap_mutation, inversion_mutation, scramble_mutation}`, iterar 100
      vezes com entradas geradas e asserir
      `sorted(out.tolist()) == list(range(N))`

  - [ ] 5.11 Implementar `elitist_replacement` e `generational_replacement`
    - `elitist_replacement` preserva os `E` melhores da geração anterior e
      seleciona os `P` melhores entre a união com a nova geração
    - `generational_replacement` substitui integralmente a população pela
      nova geração (variação configurável)
    - _Requisitos: 7.1, 7.2, 7.4_

  - [ ] 5.12 Implementar `run_ga` orquestrando o ciclo evolutivo completo
    - Validar config, inicializar RNG local, chamar `init_population`,
      loop de `n_generations` com seleção → crossover (com taxa) → mutação
      → substituição, registrar `history_best`/`history_mean` por geração,
      cronometrar com `time.perf_counter`
    - Aceitar `nn=None` para AG_Puro; quando `nn` é fornecido, roteia
      inicialização e crossover para as variantes assistidas (Tarefa 6)
    - Retornar `GAResult` com melhor indivíduo, melhor fitness, melhor
      distância, históricos e tempo
    - _Requisitos: 7.3, 7.5, 7.6_

  - [ ]* 5.13 PBT: elitismo garante monotonicidade do melhor fitness
    - **Propriedade 7: Elitismo garante monotonicidade não decrescente do
      melhor fitness**
    - **Valida: Requisitos 7.1, 7.4**
    - Em `tests/test_properties.py::test_elitism_monotonicity`, iterar 100
      vezes com `N ∈ [5, 8]`, `pop_size=10`, `n_generations=20`,
      `elitism=2`, `replacement='elitist'`; asserir que
      `all(history_best[t+1] >= history_best[t]` para todo `t`)

  - [ ]* 5.14 Testes de exemplo do `genetic_algorithm`
    - Criar `tests/test_genetic_algorithm.py` com: `ValueError` para cada
      uma das 6 regras de `validate_config`, roleta retornando indivíduo
      pertencente à população, exemplo concreto de OX com segmento fixo e
      saída esperada, smoke de `run_ga` com `G=5` verificando shapes e
      comprimento de `history_best`
    - _Requisitos: 15.1–15.4, 4.3, 5.1, 7.3, 7.5_

- [ ] 6. Integração AG + RNA (pontos de injeção)
  - [ ] 6.1 Implementar `nn_guided_route` (inicialização assistida)
    - A partir de uma cidade `start`, construir a rota por vizinho mais
      próximo probabilístico, amostrando a próxima cidade com
      probabilidade proporcional a `ŷ_ij / D[i,j]` (combinando predição
      da RNA com inverso da distância); retornar permutação válida
    - _Requisitos: 3.4, 9.1, 9.4_

  - [ ] 6.2 Estender `init_population` para usar `nn_guided_route`
    - Quando `nn is not None`, gerar `int(P * frac_rna)` indivíduos via
      `nn_guided_route` e o restante via permutação aleatória; validar
      todos após geração
    - _Requisitos: 3.4, 9.4, 9.6_

  - [ ] 6.3 Implementar `ox_crossover_rna` (crossover assistido)
    - Variante de OX em que, no passo de preenchimento fora do segmento,
      as cidades candidatas de `p2` são ordenadas por `ŷ` da aresta entre
      a última cidade inserida e a candidata (RNA endossa arestas boas);
      em empate, preserva a ordem original de `p2`
    - _Requisitos: 5.6, 9.4, 9.6_

  - [ ] 6.4 Conectar variantes RNA ao `run_ga`
    - Em `run_ga`, rotear para `nn_guided_route`/`ox_crossover_rna` quando
      `nn` está presente e `config.crossover == 'ox'`; manter OX puro para
      AG_Puro; garantir que `AG_Puro` (sem `nn`) e `AG_RNA` compartilham o
      mesmo fitness objetivo `1/distancia_total`
    - _Requisitos: 9.4, 9.6, 9.7_

- [ ] 7. Checkpoint — AG completo (puro e com RNA) funcionando
  - Rodar todos os testes do pacote e executar manualmente um `run_ga`
    curto em instância pequena em ambos os modos; perguntar ao usuário
    caso surjam dúvidas.

- [ ] 8. Implementar `main.py` e o pipeline experimental
  - [ ] 8.1 Implementar CLI e parsing de argumentos
    - Usar `argparse` com os argumentos do design:
      `--sizes`, `--modes`, `--runs` (default 10), `--seed`, `--out-dir`,
      `--fig-dir`, `--generate-report`; documentar cada argumento com
      `help=` em português
    - _Requisitos: 11.8, 13.1_

  - [ ] 8.2 Implementar função `compute_stats` para agregação
    - `compute_stats(v)` retorna dict com `mean`, `std`, `min`, `max`
      baseados em `numpy`; usada tanto em `runs_aggregated.csv` quanto
      no `report_generator`
    - _Requisitos: 11.4, 11.5_

  - [ ]* 8.3 PBT: estatísticas agregadas coincidem com referência NumPy
    - **Propriedade 13: Estatísticas agregadas coincidem com referência
      NumPy**
    - **Valida: Requisito 11.4**
    - Em `tests/test_properties.py::test_aggregate_stats_match_numpy`,
      iterar 100 vezes gerando `v = rng.normal(size=rng.integers(1, 200))`
      e asserir `np.allclose` entre `compute_stats(v)` e as referências
      `np.mean/std/min/max`

  - [ ] 8.4 Implementar o loop de experimentos
    - Para cada `size × mode × run`, carregar/construir instância e
      matriz `D`, treinar a RNA uma única vez por `(size, mode='AG_RNA')`,
      derivar `run_seed` determinístico a partir de `master_rng`, chamar
      `run_ga` e acumular métricas por execução em uma lista de dicts
    - _Requisitos: 11.1, 11.2, 11.3, 11.7, 13.2_

  - [ ] 8.5 Persistir histórico e métricas em `results/`
    - Salvar um CSV por execução em
      `results/history/{size}_{mode}_{run}.csv` com colunas
      `generation, best_fitness, mean_fitness`
    - Salvar `results/runs_raw.csv` (uma linha por execução) e
      `results/runs_aggregated.csv` (agregado por `(size, mode)` usando
      `compute_stats`) com os schemas do design
    - _Requisitos: 11.2, 11.3, 11.4, 11.5, 11.6_

  - [ ] 8.6 Registrar versões das bibliotecas e a semente utilizada
    - Ao final da execução, imprimir e salvar em
      `results/run_metadata.txt` as versões de `numpy`, `pandas`,
      `matplotlib` (via `__version__`) e a `seed` utilizada
    - _Requisitos: 13.3, 13.4_

- [ ] 9. Gráficos e visualizações
  - [ ] 9.1 Implementar `plot_convergence`
    - Ler o CSV de histórico (ou receber `GAResult`) e gerar um PNG com
      evolução do melhor fitness e do fitness médio por geração, título e
      legendas em português, salvo em
      `figures/convergence_{size}_{mode}.png`
    - _Requisitos: 12.1, 12.4, 12.5, 12.6_

  - [ ] 9.2 Implementar `plot_comparison`
    - Gráfico de barras (ou box) comparando distância final média e
      desvio entre `AG_Puro` e `AG_RNA` por tamanho de instância, lendo
      `results/runs_aggregated.csv`; um arquivo por tamanho
      (`figures/comparison_{size}.png`)
    - _Requisitos: 12.2, 12.4, 12.5, 12.6_

  - [ ] 9.3 Conectar `plot_route` à execução representativa
    - Em `main.py`, após a execução `run == 0` de cada `(size, mode)`,
      chamar `plot_route` com o melhor indivíduo e salvar em
      `figures/best_route_{size}_{mode}.png`
    - _Requisitos: 12.3, 12.4, 12.5, 12.6_

- [ ] 10. Implementar `report_generator.py` (artigo LaTeX)
  - [ ] 10.1 Implementar `generate_latex(template_path, agg_df, out_path)`
    - Ler o template como string, construir um dicionário de substituições
      a partir de `agg_df` (valores formatados com 3 casas decimais),
      montar o bloco `\begin{tabular}...\end{tabular}` para a tabela de
      resultados e substituir todos os `{{CHAVE}}` presentes no template
    - Lançar `ValueError` descritivo se algum placeholder permanecer não
      resolvido após a substituição
    - _Requisitos: 14.1, 14.2, 14.4, 14.5, 14.7, 14.8_

  - [ ] 10.2 Conectar `generate_latex` ao fluxo do `main.py`
    - Quando `--generate-report` for passado, invocar `generate_latex`
      com `templates/artigo_template.tex`, o DataFrame agregado e
      `artigo.tex` na raiz do projeto
    - _Requisitos: 14.1, 14.8_

  - [ ]* 10.3 Testes do `report_generator`
    - Criar `tests/test_report_generator.py` que gera um `artigo.tex`
      temporário a partir de um DataFrame agregado sintético e verifica,
      via regex, ausência de `{{[A-Z_]+}}` remanescentes e presença de
      `\begin{document}`, `\includegraphics`, `\begin{table}`,
      `\usepackage[brazilian]{babel}`
    - _Requisitos: 14.1–14.8_

- [ ] 11. Testes transversais do pipeline
  - [ ]* 11.1 PBT: reprodutibilidade com semente (parametrizada por alvo)
    - **Propriedade 11: Reprodutibilidade dada uma semente (parametrizada
      por alvo)**
    - **Valida: Requisitos 1.8, 3.3, 8.7, 11.7, 13.1, 13.2**
    - Em `tests/test_properties.py::test_reproducibility_with_seed`,
      parametrizar sobre os alvos `{select_instance, init_population,
      EdgeClassifier.__init__, run_ga}`, iterar 100 vezes gerando seeds
      `rng.integers(0, 2**31-1)` e asserir igualdade numérica exata entre
      invocações independentes com os mesmos argumentos

  - [ ]* 11.2 Smoke test do pipeline completo
    - Criar `tests/test_pipeline_smoke.py` que invoca `main.py` via
      `subprocess` com `--runs 2 --sizes pequena --modes AG_Puro AG_RNA
      --seed 7`, em diretórios temporários para `results/` e `figures/`
    - Verificar existência e tamanho não zero de `runs_raw.csv`,
      `runs_aggregated.csv`, `convergence_*.png`, `comparison_*.png`,
      `best_route_*.png`
    - _Requisitos: 11.1, 11.6, 11.8, 12.1–12.3, 12.5, 12.6_

- [ ] 12. Validação final e geração do artigo
  - [ ] 12.1 Rodar a suíte completa de testes
    - Executar `python -m unittest discover -s tests -v` e garantir 100%
      de aprovação (incluindo PBTs opcionais que tenham sido
      implementados); corrigir quaisquer falhas antes de prosseguir
    - _Requisitos: 10.7, 11.*, 13.*, 15.*_

  - [ ] 12.2 Executar o pipeline experimental completo
    - Rodar `python src/main.py --runs 10 --sizes pequena média grande
      --modes AG_Puro AG_RNA --seed 42 --generate-report` e verificar
      geração de todos os CSVs, PNGs e `artigo.tex` na raiz do projeto
    - _Requisitos: 11.1, 11.6, 12.1–12.3, 14.1_

  - [ ] 12.3 Checkpoint final — revisão dos artefatos
    - Conferir, programaticamente via `tests/test_report_generator.py` ou
      inspeção, que `artigo.tex` contém todas as seções obrigatórias,
      inclui os gráficos gerados e a tabela de resultados, e não possui
      placeholders remanescentes. Perguntar ao usuário caso surjam
      dúvidas antes de encerrar.
    - _Requisitos: 14.1–14.8_

## Notas

- Sub-tarefas marcadas com `*` são opcionais: envolvem testes (unitários,
  integração e PBT). Podem ser puladas para um MVP rápido, mas são o
  principal mecanismo de validação dos requisitos e das 13 propriedades
  consolidadas no design.
- Cada tarefa referencia os requisitos correspondentes ao final; tarefas
  de PBT adicionalmente referenciam o número da propriedade (`Propriedade
  N`) e os requisitos que ela valida.
- Os checkpoints (tarefas 3, 7, 12.3) servem para validar incrementalmente
  o sistema antes de avançar para a próxima fase e devem ser usados como
  ponto de perguntas ao usuário caso algum comportamento observado difira
  do esperado.
- Todo o código deve respeitar a restrição de bibliotecas (apenas
  `numpy`, `pandas`, `matplotlib` e stdlib). O teste estático 1.2 é o
  guardião automático dessa restrição.
