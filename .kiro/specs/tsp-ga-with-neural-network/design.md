# Documento de Design

## Visão Geral

Este documento detalha o projeto de um sistema que resolve o Problema do Caixeiro Viajante (TSP) combinando um Algoritmo Genético (AG) clássico com uma Rede Neural Artificial (RNA) classificadora, implementado exclusivamente em Python com `numpy`, `pandas`, `matplotlib` e a biblioteca padrão. A RNA é implementada manualmente (sem `sklearn`/`tensorflow`/`pytorch`/`keras`) e atua como um classificador binário de arestas ("boa conexão" vs "má conexão"), cujas predições são injetadas em dois pontos do ciclo evolutivo: (i) na inicialização heurística da população (via vizinho mais próximo probabilístico guiado pela RNA) e (ii) no operador de cruzamento assistido (priorização de arestas boas durante OX/PMX).

O sistema é organizado em quatro módulos Python com responsabilidades claras (`tsp_utils.py`, `genetic_algorithm.py`, `neural_network.py`, `main.py`), mais um módulo auxiliar para geração do artigo LaTeX (`report_generator.py`). O pipeline experimental executa ≥10 repetições por configuração em 3 tamanhos de instância (pequena=20, média=50, grande=todas) e em 2 modos (AG_Puro, AG_RNA), totalizando ≥60 execuções, com coleta de métricas agregadas (média, desvio, min, max, tempo) salvas em CSV e gráficos em `figures/`.

### Objetivos de Design

1. **Modularidade**: cada módulo tem responsabilidade única, testável isoladamente.
2. **Reprodutibilidade**: toda aleatoriedade roteada por `np.random.default_rng(seed)`, sem uso de `np.random` global.
3. **Restrição de bibliotecas**: apenas `numpy`, `pandas`, `matplotlib` + stdlib. RNA implementada do zero.
4. **Contribuição efetiva da RNA**: integração substantiva (inicialização + crossover assistido), não decorativa.
5. **Testabilidade por propriedades**: operadores genéticos e utilidades são funções puras sobre permutações e matrizes, naturalmente validáveis por testes de propriedades (invariantes, round-trips, monotonicidade).

### Decisões-chave

| Decisão | Justificativa |
|---|---|
| Representação do indivíduo como `np.ndarray` de inteiros (permutação de `[0..N-1]`) | Operações vetorizadas com `numpy`, ocupação de memória previsível, validação trivial via `np.sort` |
| Matriz de distâncias pré-computada `D[i,j]` | Troca memória O(N²) por tempo: cálculo de distância de rota vira soma vetorizada indexada, eliminando recomputações |
| RNA como classificador binário de arestas (sigmoid + MSE) | Consistente com o artigo de referência (`artigo_sample.tex`); mantém a matemática do *backprop* simples para uma implementação manual; a restrição de libs desencoraja softmax+CE vetorizado |
| Integração em inicialização + crossover (não no fitness) | Evita distorcer a métrica objetiva (distância) usada na comparação AG_Puro vs AG_RNA; concentra o efeito da RNA na geração de bons candidatos |
| `np.random.default_rng(seed)` (novo Generator API) | Estado local, paralelismo seguro, evita poluição do estado global de `np.random` |
| Geração do artigo por template substitution | Gerar `artigo.tex` a partir de CSVs garante consistência entre números no texto e resultados experimentais |

## Arquitetura

### Diagrama de Módulos e Fluxo de Dados

```mermaid
flowchart LR
    CSV[("data/tsp_dataset.csv")] --> UTILS[tsp_utils.py]
    UTILS -->|"matriz D, cidades"| NN[neural_network.py]
    UTILS -->|"matriz D, cidades"| GA[genetic_algorithm.py]
    NN -.->|"predict_edge(i,j)"| GA
    GA -->|"histórico, melhor rota"| MAIN[main.py]
    UTILS -->|"plot_route"| MAIN
    MAIN --> CSVRES[("results/*.csv")]
    MAIN --> FIGS[("figures/*.png")]
    CSVRES --> REPORT[report_generator.py]
    FIGS --> REPORT
    REPORT --> TEX[("artigo.tex")]
```

O fluxo é estritamente unidirecional: `tsp_utils` é a base (sem dependências dos demais), `neural_network` é independente do `genetic_algorithm` mas injetável nele via um contrato fino (função `predict_edge(i,j) -> float`), `main` orquestra o pipeline experimental, e `report_generator` consome apenas artefatos persistidos (CSV + figuras).


### Estrutura de Diretórios

```
.
├── data/
│   └── tsp_dataset.csv              # dataset de cidades (id, x, y)
├── results/
│   ├── runs_raw.csv                 # uma linha por execução individual
│   ├── runs_aggregated.csv          # estatísticas por (tamanho, modo)
│   └── history/
│       └── {size}_{mode}_{run}.csv  # histórico por geração (best, mean)
├── figures/
│   ├── convergence_{size}_{mode}.png
│   ├── comparison_{size}.png
│   └── best_route_{size}_{mode}.png
├── src/
│   ├── tsp_utils.py
│   ├── genetic_algorithm.py
│   ├── neural_network.py
│   ├── main.py
│   └── report_generator.py
├── tests/
│   ├── test_tsp_utils.py
│   ├── test_genetic_algorithm.py
│   ├── test_neural_network.py
│   └── test_properties.py           # testes de propriedade (unittest + geração manual)
├── templates/
│   └── artigo_template.tex          # template LaTeX com placeholders
├── artigo.tex                       # artigo gerado (saída final)
├── README.md
└── requirements.txt                 # numpy, pandas, matplotlib (versões fixas)
```

A presença física de `src/` é opcional (os módulos podem ficar na raiz); o importante é que os quatro módulos obrigatórios do Requisito 10 (`tsp_utils.py`, `genetic_algorithm.py`, `neural_network.py`, `main.py`) existam como arquivos distintos.

### Diagrama do Ciclo Evolutivo com Pontos de Injeção da RNA

```mermaid
flowchart TD
    START([Início]) --> LOAD["Carregar dataset + construir matriz D (tsp_utils)"]
    LOAD --> MODE{"Modo?"}
    MODE -->|AG_RNA| TRAIN["Treinar RNA<br/>(dataset: arestas NN + aleatórias)"]
    MODE -->|AG_Puro| INIT_R["Inicializar população<br/>(permutações aleatórias)"]
    TRAIN --> INIT_H["Inicializar população<br/>🧠 Frac. RNA: vizinho mais próximo probabilístico<br/>🎲 Restante: aleatório"]
    INIT_R --> EVAL
    INIT_H --> EVAL
    EVAL["Avaliar fitness<br/>f = 1 / dist_total"] --> STOP{"Geração == G?"}
    STOP -->|Sim| RETURN([Retornar melhor])
    STOP -->|Não| SELECT["Seleção (torneio/roleta)"]
    SELECT --> CROSS["Crossover OX/PMX<br/>🧠 AG_RNA: prioriza arestas<br/>classificadas como boas"]
    CROSS --> MUT["Mutação (swap/inversion/scramble)"]
    MUT --> REPL["Substituição (elitismo/geracional)"]
    REPL --> LOG["Registrar best/mean fitness"]
    LOG --> EVAL
```

Os pontos marcados com 🧠 são onde a RNA atua no modo `AG_RNA`; no modo `AG_Puro` esses passos degradam para as variantes clássicas.

## Componentes e Interfaces

Esta seção define os contratos públicos de cada módulo. Assinaturas de função usam anotações de tipo Python; implementações podem ignorá-las em tempo de execução mas devem ser respeitadas na documentação.

### `tsp_utils.py`

Responsabilidade: I/O do dataset, seleção de instância, matriz de distâncias, cálculo de distância de rota e visualização.

```python
def load_dataset(path: str) -> pd.DataFrame
    # Req 1.1-1.3. Carrega CSV com colunas [city_id, x, y] (nomes tolerantes a
    # variações como 'id','X','Y'). Valida existência do arquivo, tipos
    # numéricos e presença das 3 colunas. Lança FileNotFoundError ou ValueError
    # com mensagem descritiva em caso de falha.

def select_instance(df: pd.DataFrame, size: str, seed: int | None = None) -> pd.DataFrame
    # Req 1.4, 1.8. size ∈ {'pequena','média','grande'} -> {20, 50, len(df)}.
    # Para 'grande' retorna df inteiro (determinístico). Para 'pequena'/'média'
    # amostra determinística via df.sample(n=K, random_state=seed).

def build_distance_matrix(coords: np.ndarray) -> np.ndarray
    # Req 1.5-1.7. coords: shape (N,2) float. Retorna D shape (N,N) com
    # D[i,j] = sqrt((x_i-x_j)^2 + (y_i-y_j)^2). Implementação vetorizada:
    # diff = coords[:,None,:] - coords[None,:,:]; D = np.sqrt((diff**2).sum(-1)).
    # Garante simetria numérica: D = 0.5*(D + D.T); diagonal zerada com np.fill_diagonal.

def route_distance(route: np.ndarray, D: np.ndarray) -> float
    # Req 2.3. Soma vetorizada: D[route, np.roll(route,-1)].sum(). Fecha o ciclo.

def plot_route(coords: np.ndarray, route: np.ndarray, title: str, out_path: str) -> None
    # Req 12.3. Scatter das cidades + linhas das arestas (incluindo fechamento).
    # Salva PNG em out_path. Cria diretório se necessário (Req 12.6).
```

### `neural_network.py`

Responsabilidade: RNA classificadora binária de arestas, implementada manualmente com `numpy`.

**Arquitetura:**
- Entrada: vetor de 6 features por aresta `(i,j)`: `[x_i_n, y_i_n, x_j_n, y_j_n, d_ij_n, d_ij_n_rank]`, onde o sufixo `_n` indica normalização min-max para `[0,1]` e `d_ij_n_rank` é a posição relativa de `d_ij` entre as N-1 arestas incidentes em `i` (fornece sinal local "quão curta é essa aresta comparada às alternativas a partir de i").
- Camada oculta (opcional, default `hidden=8` neurônios): `h = sigmoid(W1 @ x + b1)`.
- Saída: `ŷ = sigmoid(W2 @ h + b2)`, escalar em `(0,1)`. `ŷ ≥ 0.5` ⇒ "boa aresta".
- Perda: MSE `L = mean((ŷ - y)²)`.

```python
class EdgeClassifier:
    def __init__(self, input_dim: int = 6, hidden_dim: int = 8,
                 seed: int | None = None) -> None
        # Req 8.7. rng = np.random.default_rng(seed). Pesos inicializados em
        # U(-0.25, 0.25), consistente com artigo_sample.tex.

    def forward(self, X: np.ndarray) -> np.ndarray
        # Req 8.2-8.3. X shape (B, input_dim). Armazena ativações para backward.
        # Retorna ŷ shape (B,).

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 100, lr: float = 0.01) -> list[float]
        # Req 8.4-8.5. Treino online (amostra por amostra) com MSE. Retorna
        # histórico de perda média por época. Marca self._trained = True.

    def predict_edge(self, edge_features: np.ndarray) -> float
        # Req 8.6, 15.6. Se não treinada, levanta RuntimeError. edge_features
        # shape (input_dim,). Retorna ŷ ∈ (0,1).

    def predict_batch(self, X: np.ndarray) -> np.ndarray
        # Versão vetorizada para N² arestas de uma vez.
```

**Pseudocódigo do `forward` e `backward` (online, uma amostra):**

```
forward(x):
    z1 = W1 @ x + b1          # shape (H,)
    a1 = sigmoid(z1)          # shape (H,)
    z2 = W2 @ a1 + b2         # shape (1,)
    ŷ  = sigmoid(z2)          # shape (1,)
    cache = (x, z1, a1, z2, ŷ)
    return ŷ

backward(cache, y, lr):
    (x, z1, a1, z2, ŷ) = cache
    # dL/dŷ para MSE com N=1:  2*(ŷ - y)
    dy  = 2.0 * (ŷ - y)
    dz2 = dy * ŷ * (1 - ŷ)                  # sigmoid'
    dW2 = np.outer(dz2, a1)                 # shape (1, H)
    db2 = dz2                               # shape (1,)
    da1 = W2.T @ dz2                        # shape (H,)
    dz1 = da1 * a1 * (1 - a1)
    dW1 = np.outer(dz1, x)                  # shape (H, input_dim)
    db1 = dz1
    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1
```

**Geração do dataset de treino (chamado de `build_training_set`):**

```
build_training_set(coords, D, rng):
    positivos = []   # arestas de rotas "boas"
    negativos = []   # arestas de rotas aleatórias
    # Rota boa: vizinho mais próximo a partir de cada cidade (N rotas)
    for start in range(N):
        rota = nearest_neighbor_route(start, D)
        for i in range(N):
            a, b = rota[i], rota[(i+1) % N]
            positivos.append(edge_features(a, b, coords, D))
    # Rotas aleatórias para negativos (R rotas, R = N)
    for _ in range(N):
        rota = rng.permutation(N)
        for i in range(N):
            a, b = rota[i], rota[(i+1) % N]
            # Critério de rótulo documentado: aresta é "má" se seu comprimento
            # > percentil 75 de todas as distâncias e ela não aparece em
            # nenhuma das N rotas do vizinho mais próximo.
            if D[a,b] > q75 and (a,b) not in positivos_set:
                negativos.append(edge_features(a, b, coords, D))
    balancear_e_embaralhar(positivos, negativos)
    return X, y
```

### `genetic_algorithm.py`

Responsabilidade: ciclo evolutivo completo com operadores para permutações.

```python
@dataclass
class GAConfig:
    pop_size: int = 100
    n_generations: int = 500
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    tournament_size: int = 3
    elitism: int = 2
    selection: str = 'tournament'    # 'tournament' | 'roulette'
    crossover: str = 'ox'            # 'ox' | 'pmx'
    mutation: str = 'inversion'      # 'swap' | 'inversion' | 'scramble'
    replacement: str = 'elitist'     # 'elitist' | 'generational'
    seed: int | None = None

@dataclass
class GAResult:
    best_individual: np.ndarray
    best_fitness: float
    best_distance: float
    history_best: list[float]
    history_mean: list[float]
    elapsed_seconds: float

def run_ga(D: np.ndarray, coords: np.ndarray, config: GAConfig,
           nn: EdgeClassifier | None = None,
           rna_init_fraction: float = 0.5) -> GAResult
    # Orquestra o ciclo evolutivo. nn=None ⇒ modo AG_Puro.
    # Valida config antes de começar (Req 15.1-15.4).
```

#### Fitness e validação de permutação

```python
def fitness(route, D):
    d = route_distance(route, D)
    return np.finfo(float).max if d == 0.0 else 1.0 / d   # Req 2.5

def assert_valid_permutation(route, N, stage):
    if sorted(route) != list(range(N)):                    # Req 15.5
        raise ValueError(f"Permutação inválida em {stage}: {route}")
```

#### Inicialização

```python
def init_population(N, P, rng, nn=None, coords=None, D=None, frac_rna=0.5):
    pop = []
    k_rna = int(P * frac_rna) if nn is not None else 0
    for _ in range(k_rna):
        start = rng.integers(0, N)
        pop.append(nn_guided_route(start, D, coords, nn, rng))
    for _ in range(P - k_rna):
        pop.append(rng.permutation(N))
    return np.stack(pop)
```

**Pseudocódigo `nn_guided_route` (inicialização por vizinho mais próximo probabilística, guiada pela RNA):**

```
nn_guided_route(start, D, coords, nn, rng):
    rota = [start]
    nao_visitadas = set(range(N)) - {start}
    atual = start
    while nao_visitadas:
        candidatas = list(nao_visitadas)
        features = [edge_features(atual, c, coords, D) for c in candidatas]
        scores = nn.predict_batch(features)           # ŷ ∈ (0,1)
        # Combinar score da RNA com inverso da distância
        priors = scores / D[atual, candidatas]
        probs = priors / priors.sum()
        prox = rng.choice(candidatas, p=probs)
        rota.append(prox)
        nao_visitadas.remove(prox)
        atual = prox
    return np.array(rota)
```

#### Seleção

**Pseudocódigo `tournament_selection`:**

```
tournament_selection(pop, fitnesses, K, rng):
    idx = rng.choice(len(pop), size=K, replace=False)
    return pop[idx[np.argmax(fitnesses[idx])]]
```

```python
def roulette_selection(pop, fitnesses, rng):
    probs = fitnesses / fitnesses.sum()                    # Req 4.4
    return pop[rng.choice(len(pop), p=probs)]
```

#### Crossover OX (Order Crossover)

**Pseudocódigo:**

```
ox_crossover(p1, p2, rng):
    N = len(p1)
    a, b = sorted(rng.choice(N, size=2, replace=False))
    filho = [-1] * N
    # 1. Copia segmento [a..b] de p1 para filho
    filho[a:b+1] = p1[a:b+1]
    usados = set(filho[a:b+1])
    # 2. Preenche demais posições com genes de p2 na ordem, pulando repetidos
    idx_p2 = (b + 1) % N
    idx_filho = (b + 1) % N
    while -1 in filho:
        gene = p2[idx_p2]
        if gene not in usados:
            filho[idx_filho] = gene
            usados.add(gene)
            idx_filho = (idx_filho + 1) % N
        idx_p2 = (idx_p2 + 1) % N
    return np.array(filho)
```

No modo `AG_RNA`, uma variante `ox_crossover_rna` aplica o passo 1 sobre o segmento, mas no passo 2 reordena as cidades candidatas (que restam de p2) pela predição da RNA: cidades cujas arestas com a última cidade inserida no filho têm maior `ŷ` são posicionadas mais cedo.

#### Crossover PMX (Partially Mapped Crossover)

**Pseudocódigo:**

```
pmx_crossover(p1, p2, rng):
    N = len(p1)
    a, b = sorted(rng.choice(N, size=2, replace=False))
    filho = p2.copy()
    # 1. Mapeamento: troca [a..b] com o segmento de p1
    mapeamento = {}
    for i in range(a, b+1):
        filho[i] = p1[i]
        mapeamento[p1[i]] = p2[i]
    # 2. Resolve conflitos fora do segmento
    for i in list(range(0, a)) + list(range(b+1, N)):
        gene = filho[i]
        while gene in p1[a:b+1]:
            gene = mapeamento[gene]
        filho[i] = gene
    return filho
```

#### Mutação

```python
def swap_mutation(ind, rate, rng):
    if rng.random() >= rate: return ind
    i, j = rng.choice(len(ind), size=2, replace=False)
    out = ind.copy(); out[i], out[j] = out[j], out[i]; return out

def inversion_mutation(ind, rate, rng):
    if rng.random() >= rate: return ind
    i, j = sorted(rng.choice(len(ind), size=2, replace=False))
    out = ind.copy(); out[i:j+1] = out[i:j+1][::-1]; return out

def scramble_mutation(ind, rate, rng):
    if rng.random() >= rate: return ind
    i, j = sorted(rng.choice(len(ind), size=2, replace=False))
    out = ind.copy(); seg = out[i:j+1].copy(); rng.shuffle(seg); out[i:j+1] = seg
    return out
```

#### Substituição

```python
def elitist_replacement(old_pop, old_fit, new_pop, new_fit, E):
    # Req 7.1, 7.4 (monotonicidade). Preserva E melhores da geração anterior.
    elite_idx = np.argsort(old_fit)[-E:]
    combined_pop = np.concatenate([old_pop[elite_idx], new_pop])
    combined_fit = np.concatenate([old_fit[elite_idx], new_fit])
    best_idx = np.argsort(combined_fit)[-len(new_pop):]
    return combined_pop[best_idx], combined_fit[best_idx]
```

### `main.py`

Responsabilidade: orquestrar o pipeline experimental e produzir artefatos.

CLI (argparse):

```
python main.py [--sizes pequena média grande] [--modes AG_Puro AG_RNA]
               [--runs 10] [--seed 42] [--out-dir results]
               [--fig-dir figures] [--generate-report]
```

Pseudocódigo do pipeline:

```
main():
    args = parse_args()
    master_rng = np.random.default_rng(args.seed)
    df = load_dataset("data/tsp_dataset.csv")
    runs = []
    for size in args.sizes:
        inst = select_instance(df, size, seed=args.seed)
        coords = inst[['x','y']].to_numpy(dtype=float)
        D = build_distance_matrix(coords)
        for mode in args.modes:
            nn = None
            if mode == 'AG_RNA':
                X, y = build_training_set(coords, D, master_rng)
                nn = EdgeClassifier(seed=args.seed)
                nn.train(X, y, epochs=100, lr=0.01)
            for r in range(args.runs):
                # Semente distinta por execução, determinística em args.seed
                run_seed = int(master_rng.integers(0, 2**31 - 1))
                config = GAConfig(seed=run_seed, ...)
                result = run_ga(D, coords, config, nn=nn)
                salvar_historico_csv(result, size, mode, r)
                runs.append(registrar_metricas(result, size, mode, r))
                if r == 0:
                    plot_route(coords, result.best_individual,
                               f"Melhor rota — {size}/{mode}",
                               f"figures/best_route_{size}_{mode}.png")
                    plot_convergence(result, f"figures/convergence_{size}_{mode}.png")
    df_runs = pd.DataFrame(runs); df_runs.to_csv("results/runs_raw.csv", index=False)
    df_agg  = agregar(df_runs);   df_agg.to_csv("results/runs_aggregated.csv", index=False)
    plot_comparison(df_agg, "figures/comparison_*.png")
    if args.generate_report:
        generate_latex("templates/artigo_template.tex", df_agg, "artigo.tex")
```

### `report_generator.py`

Responsabilidade: injetar valores numéricos dos CSVs em um template `artigo_template.tex` fiel à estrutura de `artigo_sample.tex`.

```python
def generate_latex(template_path: str, agg_df: pd.DataFrame,
                   out_path: str) -> None
    # Lê template, substitui placeholders ({{BEST_FITNESS_PEQUENA_AG_PURO}},
    # {{MEAN_DIST_GRANDE_AG_RNA}}, {{TABLE_RESULTS}}, etc.) por valores
    # formatados e monta a seção 'Tabela de Resultados' dinamicamente.
```

**Estratégia de substituição:** placeholders no template usam o formato `{{CHAVE}}`. Uma tabela de resultados (`\begin{tabular}...\end{tabular}`) completa é gerada a partir do DataFrame agregado e injetada no placeholder `{{TABLE_RESULTS}}`. Figuras são referenciadas via `\includegraphics{figures/...}` estáticos no template — apenas captions/valores numéricos são substituídos.

**Estrutura do template** (corresponde 1:1 à ordem de `artigo_sample.tex`): Título → Resumo → Introdução → Objetivo → Referencial Teórico (subseções: Computação Evolutiva, Algoritmos Genéticos, TSP, Redes Neurais de Classificação) → Metodologia → Experimentos → Resultados → Discussão → Conclusão → Declaração de Ética (IA Generativa) → Referências (`\begin{thebibliography}`), todos em `\usepackage[brazilian]{babel}`.

## Modelos de Dados

### Tipos e shapes

| Entidade | Tipo | Shape / Dtype | Semântica |
|---|---|---|---|
| `coords` | `np.ndarray` | `(N, 2)` `float64` | Coordenadas (x, y) por cidade |
| `D` (matriz de distâncias) | `np.ndarray` | `(N, N)` `float64` | `D[i,j]` = distância euclidiana, simétrica, diagonal=0 |
| `route` / indivíduo | `np.ndarray` | `(N,)` `int64` | Permutação de `[0..N-1]` |
| `population` | `np.ndarray` | `(P, N)` `int64` | P indivíduos |
| `fitnesses` | `np.ndarray` | `(P,)` `float64` | Fitness por indivíduo |
| `edge_features` | `np.ndarray` | `(6,)` `float64` | Features normalizadas de uma aresta `(i,j)` |
| `training_X` | `np.ndarray` | `(M, 6)` `float64` | M exemplos de arestas |
| `training_y` | `np.ndarray` | `(M,)` `float64` | Rótulo ∈ {0.0, 1.0} |
| `W1` | `np.ndarray` | `(hidden_dim, input_dim)` | Pesos camada oculta |
| `b1` | `np.ndarray` | `(hidden_dim,)` | Vieses camada oculta |
| `W2` | `np.ndarray` | `(1, hidden_dim)` | Pesos camada de saída |
| `b2` | `np.ndarray` | `(1,)` | Viés camada de saída |
| `history_best` / `history_mean` | `list[float]` | tamanho `G` | Série por geração |

### Schema `runs_raw.csv`

```
size, mode, run_id, seed, best_fitness, best_distance,
final_mean_fitness, elapsed_seconds, n_generations_effective
```

### Schema `runs_aggregated.csv`

```
size, mode, n_runs,
best_fitness_mean, best_fitness_std, best_fitness_min, best_fitness_max,
best_distance_mean, best_distance_std, best_distance_min, best_distance_max,
elapsed_mean, elapsed_std
```

## Integração AG + RNA

Esta seção consolida a estratégia de integração. O design escolhe **classificação binária de arestas** ("boa conexão" vs "má conexão") como tarefa da RNA, injetada em **dois pontos** do ciclo evolutivo, atendendo ao Req 9.1 (opção a) com superfície de contribuição clara e mensurável.

### Features de uma aresta `(i, j)` (shape 6)

| Feature | Definição | Normalização |
|---|---|---|
| `x_i_n`, `y_i_n` | Coordenadas da cidade `i` | min-max sobre bounding box do dataset |
| `x_j_n`, `y_j_n` | Coordenadas da cidade `j` | min-max sobre bounding box |
| `d_ij_n` | `D[i,j]` | min-max sobre `D[D>0]` |
| `d_ij_rank_n` | rank de `D[i,j]` entre `{D[i,k] : k ≠ i}` | dividido por `N-1` → `[0,1]` |

### Critério de rotulação (documentado, Req 9.3)

- **Rótulo 1 (boa aresta)**: aresta que aparece em pelo menos uma das **N** rotas do heurístico *vizinho mais próximo* (construídas a partir de cada cidade como ponto de partida).
- **Rótulo 0 (má aresta)**: aresta de uma rota aleatória cujo comprimento `D[i,j]` é superior ao percentil 75 das distâncias do dataset e que **não** aparece em nenhuma rota NN.
- **Balanceamento**: após a coleta, o conjunto maior é sub-amostrado para igualar o tamanho do menor (via `rng.choice(M, size=M_min, replace=False)`). Isso evita viés de classe no treinamento.

Esse critério é totalmente reprodutível dada `coords`, `D` e `rng`.

### Pontos de injeção

1. **Inicialização (`nn_guided_route`)**: uma fração `frac_rna` (default 0.5) da população inicial é construída pelo vizinho mais próximo **probabilístico**, onde a cidade seguinte é amostrada com probabilidade proporcional a `ŷ_ij / D[i,j]` (RNA endossando + aresta curta). O restante permanece aleatório para garantir diversidade (Req 3.4).
2. **Crossover assistido (`ox_crossover_rna`)**: durante o preenchimento do filho (passo 2 do OX), as cidades candidatas de `p2` são ordenadas por `ŷ` da aresta entre a última cidade inserida no filho e a candidata. Cidades que a RNA classifica como formadoras de boa conexão são inseridas primeiro, respeitando a validade da permutação (Req 5.3, 5.6).

A RNA **não** é utilizada para ajustar o fitness, mantendo a métrica comparativa (`1/distancia_total`) idêntica entre `AG_Puro` e `AG_RNA` — essa decisão é crítica para tornar a comparação experimental justa e interpretável.

## Análise de Testabilidade dos Critérios de Aceitação (Prework)

A tabela abaixo resume a classificação de testabilidade de cada critério de aceitação dos 15 requisitos. A análise completa (raciocínio passo a passo por critério) foi realizada via ferramenta `prework` e sumarizada aqui para consulta.

| Critério | Classificação | Estratégia de teste |
|---|---|---|
| 1.1–1.4 | EXAMPLE | Carregar CSV real; testar caminho inválido; testar CSV mal-formado; testar 3 tamanhos |
| 1.5 | EXAMPLE | 3-4 cidades com distâncias calculáveis à mão |
| 1.6, 1.7 | PROPERTY | **P1**: simetria + diagonal zero |
| 1.8 | PROPERTY | **P11**: reprodutibilidade |
| 2.1 | EXAMPLE | Inspeção de dtype/shape |
| 2.2 | PROPERTY | **P3**: validade de permutação |
| 2.3, 2.4 | EXAMPLE | Rota conhecida com distância calculável |
| 2.5 | EDGE_CASE | Rota degenerada (distância 0) |
| 2.6, 2.7 | PROPERTY | **P2**: invariância rotacional e reflexiva |
| 3.1 | PROPERTY | Tamanho da população (parte de **P3** / contrato) |
| 3.2 | PROPERTY | **P3** aplicada à inicialização |
| 3.3 | PROPERTY | **P11** aplicada a `init_population` |
| 3.4 | INTEGRATION | Mock da RNA; contar chamadas |
| 4.1, 4.2, 4.5 | PROPERTY | **P5**: torneio retorna o melhor |
| 4.3, 4.4 | EXAMPLE | Roleta: retorno pertence à pop (smoke) |
| 5.1–5.3 | PROPERTY | **P3** aplicada a OX e PMX |
| 5.4 | PROPERTY | **P4**: identidade do crossover |
| 5.5 | EXAMPLE | Pares concretos, inspeção |
| 5.6 | INTEGRATION | Mock da RNA |
| 6.1–6.4 | PROPERTY | **P3** aplicada aos 3 operadores de mutação |
| 6.5 | PROPERTY | **P6**: mutação com taxa 0 é identidade |
| 6.6 | EXAMPLE | Exemplo controlado com mudança esperada |
| 6.7 | INTEGRATION | Mock da RNA |
| 7.1 | PROPERTY | Subsumido por **P7** |
| 7.2 | EXAMPLE | Comportamento estrutural |
| 7.3 | EXAMPLE | `len(history_best) == G` |
| 7.4 | PROPERTY | **P7**: monotonicidade do elitismo |
| 7.5, 7.6 | EXAMPLE | Contrato estrutural |
| 8.1 | SMOKE | Inspeção estática de imports |
| 8.2, 8.4 | EXAMPLE | Inspeção de shapes / histórico |
| 8.3 | PROPERTY | **P8**: shape e range do forward |
| 8.5, 8.8 | PROPERTY | **P9**: convergência em dataset separável |
| 8.6 | PROPERTY | **P10**: determinismo do predict |
| 8.7 | PROPERTY | **P11** aplicada à RNA |
| 9.1, 9.3, 9.7 | EXAMPLE | Inspeção de código / CLI |
| 9.2 | PROPERTY | **P12**: dataset de treino tem ambas classes |
| 9.4 | INTEGRATION | Mock + contagem de chamadas |
| 9.5 | — | Não aplicável (design não usa ajuste de fitness) |
| 9.6 | PROPERTY | Subsumido por **P3** |
| 10.1–10.7 | SMOKE | Validação estática de imports |
| 11.1–11.3, 11.5, 11.6, 11.8 | EXAMPLE | Smoke do pipeline |
| 11.4 | PROPERTY | **P13**: estatísticas agregadas corretas |
| 11.7, 13.2 | PROPERTY | **P11** aplicada ao pipeline |
| 12.1–12.6 | EXAMPLE | Existência de arquivos PNG |
| 13.1, 13.3, 13.4 | EXAMPLE | Smoke / inspeção |
| 14.1–14.8 | EXAMPLE | Geração do artigo + verificação de placeholders resolvidos |
| 15.1–15.6 | EDGE_CASE / EXAMPLE | Exceções esperadas em entradas inválidas |

### Reflexão e Consolidação (*Property Reflection*)

A consolidação abaixo elimina redundâncias. Como muitos critérios expressam a **mesma propriedade** aplicada a **estágios distintos** do sistema, elas são fundidas em propriedades únicas parametrizadas pelo alvo:

- **P3 (validade de permutação)** consolida 2.2, 3.2, 5.3, 6.4 e 9.6 — é a mesma invariante aplicada a init/crossover/mutação/ciclo. 9.6 é subsumida pelas anteriores.
- **P11 (reprodutibilidade)** consolida 1.8, 3.3, 8.7, 11.7 e 13.2 — mesma propriedade de determinismo aplicada a escopos distintos (carregamento, inicialização, RNA, pipeline).
- **P1** funde 1.6 e 1.7 (propriedades sobre o mesmo objeto `D`).
- **P2** funde 2.6 e 2.7 (duas invariâncias de `route_distance`).
- **P5** subsume 4.5 (o resultado do torneio pertence à população por construção).
- **P7** subsume 7.1 (elitismo preserva melhores ⇔ monotonicidade observável).
- **P9** funde 8.5 e 8.8 (mesma propriedade de convergência expressa em linguagens distintas).

Propriedades candidatas descartadas por redundância lógica:
- "Reprodutibilidade do `run_ga` completo" — já implicada pela combinação de reprodutibilidade das etapas internas; mantida apenas como **alvo** de P11 e não como propriedade adicional.
- "População inicial tem tamanho P" — trivial e verificada como contrato em testes de exemplo, não como propriedade autônoma.

A lista final consolidada contém **13 propriedades**, apresentada na próxima seção.

## Correctness Properties

*Uma propriedade é uma característica ou comportamento que deve se manter verdadeiro em todas as execuções válidas do sistema — essencialmente, uma afirmação formal sobre o que o software deve fazer. As propriedades servem como a ponte entre especificações legíveis por humanos e garantias de correção verificáveis automaticamente.*

### Propriedade 1: Matriz de distâncias é simétrica com diagonal zero

**Para qualquer** conjunto de `N ≥ 2` coordenadas 2D (pontos distintos ou não), a matriz de distâncias `D = build_distance_matrix(coords)` deve satisfazer, simultaneamente: `D[i,j] == D[j,i]` para todo par `(i,j)` e `D[i,i] == 0` para todo `i`.

**Validates: Requisitos 1.5, 1.6, 1.7**

### Propriedade 2: Distância da rota é invariante por rotação cíclica e reflexão

**Para qualquer** rota (permutação válida) `r` de `N` cidades e qualquer matriz de distâncias simétrica `D`, `route_distance(r, D)` deve ser igual a `route_distance(np.roll(r, k), D)` para todo deslocamento inteiro `k`, e também igual a `route_distance(r[::-1], D)`.

**Validates: Requisitos 2.6, 2.7**

### Propriedade 3: Todos os operadores produzem permutações válidas

**Para quaisquer** permutações de entrada e qualquer gerador aleatório, todas as operações do AG que geram indivíduos — `init_population`, `ox_crossover`, `pmx_crossover`, `swap_mutation`, `inversion_mutation`, `scramble_mutation` — devem retornar arrays que satisfazem `sorted(saída) == list(range(N))` (permutação válida sem repetições ou omissões).

**Validates: Requisitos 2.2, 3.2, 5.3, 6.4, 9.6**

### Propriedade 4: Crossover de pais idênticos é a identidade

**Para qualquer** permutação `p` e qualquer gerador aleatório, tanto `ox_crossover(p, p, rng)` quanto `pmx_crossover(p, p, rng)` devem produzir um filho exatamente igual a `p`.

**Validates: Requisito 5.4**

### Propriedade 5: Seleção por torneio retorna o indivíduo de maior fitness entre os participantes

**Para qualquer** população `P` e vetor de fitness `f`, e qualquer tamanho de torneio `K ∈ [1, |P|]`, o indivíduo retornado por `tournament_selection(P, f, K, rng)` deve ter fitness maior ou igual a todos os outros `K-1` indivíduos sorteados no torneio (e consequentemente pertencer à população).

**Validates: Requisitos 4.1, 4.2, 4.5**

### Propriedade 6: Mutação com taxa zero é a identidade

**Para qualquer** indivíduo `ind` e qualquer gerador aleatório, cada um dos operadores `swap_mutation`, `inversion_mutation`, `scramble_mutation` chamado com `rate=0.0` deve retornar um array exatamente igual a `ind`.

**Validates: Requisito 6.5**

### Propriedade 7: Elitismo garante monotonicidade não decrescente do melhor fitness

**Para qualquer** configuração `GAConfig` com `elitism ≥ 1` e `replacement='elitist'`, e qualquer matriz de distâncias válida, a série `history_best` retornada por `run_ga` deve satisfazer `history_best[t+1] >= history_best[t]` para toda geração `t`.

**Validates: Requisitos 7.1, 7.4**

### Propriedade 8: Forward da RNA produz shape correto e valores em (0,1)

**Para qualquer** matriz de entrada `X` de shape `(B, input_dim)` com valores em `[0,1]`, `EdgeClassifier.forward(X)` deve retornar um array de shape `(B,)` com todos os valores estritamente em `(0, 1)`.

**Validates: Requisito 8.3**

### Propriedade 9: Treinamento da RNA converge em dataset linearmente separável

**Para qualquer** dataset linearmente separável gerado por um hiperplano aleatório em `[0,1]^d` (com pelo menos 50 exemplos balanceados), o histórico de perda retornado por `EdgeClassifier.train(X, y, epochs=50, lr=0.01)` deve satisfazer: (i) `loss_final < loss_inicial` e (ii) pelo menos 80% das transições entre épocas consecutivas apresentam `loss_{t+1} <= loss_t`.

**Validates: Requisitos 8.5, 8.8**

### Propriedade 10: Predict da RNA treinada é determinístico

**Para qualquer** instância `EdgeClassifier` treinada e qualquer vetor de entrada `x`, duas chamadas consecutivas de `predict_edge(x)` devem retornar o mesmo valor.

**Validates: Requisito 8.6**

### Propriedade 11: Reprodutibilidade dada uma semente (parametrizada por alvo)

**Para qualquer** seed inteira `s` e quaisquer argumentos fixos, duas invocações independentes de cada uma das operações abaixo devem produzir resultados numericamente idênticos:
- `select_instance(df, size, seed=s)`
- `init_population(N, P, rng=np.random.default_rng(s), ...)`
- `EdgeClassifier(seed=s)` (mesmos `W1, b1, W2, b2` iniciais)
- `run_ga(D, coords, GAConfig(seed=s, ...))` (mesmo `GAResult`)
- pipeline completo invocado via `main.py --seed s` (mesmo CSV agregado)

**Validates: Requisitos 1.8, 3.3, 8.7, 11.7, 13.1, 13.2**

### Propriedade 12: Dataset de treino da RNA contém exemplos das duas classes e shapes consistentes

**Para quaisquer** coordenadas 2D com `N ≥ 4` e qualquer gerador aleatório, `build_training_set(coords, D, rng)` deve retornar `(X, y)` tais que: `X.shape == (M, input_dim)`, `y.shape == (M,)`, e `y` contém pelo menos um exemplo com rótulo 0 e pelo menos um com rótulo 1.

**Validates: Requisito 9.2**

### Propriedade 13: Estatísticas agregadas coincidem com referência NumPy

**Para qualquer** vetor de floats `v` não vazio, a função agregadora `compute_stats(v)` deve retornar valores que satisfazem `np.allclose` com `np.mean(v)`, `np.std(v)`, `np.min(v)`, `np.max(v)` para as respectivas métricas.

**Validates: Requisito 11.4**

## Tratamento de Erros

O sistema implementa validações *fail-fast* em três camadas.

### Camada 1 — I/O e carregamento (`tsp_utils.py`)

| Condição | Exceção | Mensagem |
|---|---|---|
| Arquivo não encontrado (Req 1.2) | `FileNotFoundError` | `"Dataset TSP não encontrado em {path}"` |
| CSV sem colunas esperadas (Req 1.3) | `ValueError` | `"CSV malformado: coluna '{col}' ausente ou não numérica"` |
| Tamanho de instância inválido (Req 1.4) | `ValueError` | `"Tamanho '{size}' inválido; esperado 'pequena'|'média'|'grande'"` |
| Dataset menor que o pedido | `ValueError` | `"Dataset tem {n} cidades; tamanho '{size}' requer {K}"` |

### Camada 2 — Configuração e validação do AG (`genetic_algorithm.py`)

Função `validate_config(config, N)` é chamada como primeira instrução de `run_ga`:

| Condição | Exceção |
|---|---|
| `pop_size <= 1` (Req 15.1) | `ValueError("pop_size deve ser > 1")` |
| `n_generations < 1` (Req 15.2) | `ValueError("n_generations deve ser >= 1")` |
| `crossover_rate ∉ [0,1]` (Req 15.3) | `ValueError("crossover_rate fora de [0,1]")` |
| `mutation_rate ∉ [0,1]` (Req 15.3) | `ValueError("mutation_rate fora de [0,1]")` |
| `tournament_size > pop_size` (Req 15.4) | `ValueError("tournament_size > pop_size")` |
| `elitism < 0 ou > pop_size` | `ValueError("elitism inválido")` |
| `selection`/`crossover`/`mutation`/`replacement` fora do conjunto suportado | `ValueError` descritivo |

### Camada 3 — Invariantes de execução

A função `assert_valid_permutation(route, N, stage)` é chamada **após** cada operador durante o desenvolvimento (com `stage` identificando o passo: `"init"`, `"after_ox"`, `"after_pmx"`, `"after_swap"`, etc.). Em produção, pode ser desabilitada via `ENV['TSP_DEBUG']=0`.

| Condição | Exceção |
|---|---|
| `sorted(route) != list(range(N))` (Req 15.5) | `ValueError(f"Permutação inválida após {stage}: {route}")` |
| `EdgeClassifier.predict_edge` sem treino (Req 15.6) | `RuntimeError("RNA não foi treinada: chame .train(...) antes")` |

### Camada 4 — Robustez numérica

- `fitness` trata divisão por zero (Req 2.5) retornando `np.finfo(float).max` quando `distancia_total == 0.0` em vez de lançar `ZeroDivisionError`.
- Matriz de distâncias é simetrizada após o cálculo (`D = 0.5 * (D + D.T)`) para anular eventuais erros de `float64` (Req 1.6).
- Função `sigmoid` implementada como `1/(1+np.exp(-np.clip(x, -500, 500)))` para prevenir overflow.

## Estratégia de Testes

O projeto adota uma abordagem **dupla** alinhada às propriedades da seção anterior:

- **Testes de exemplo (unitários)**: casos concretos, edge cases e contratos estruturais.
- **Testes de propriedade**: verificam as 13 propriedades consolidadas sobre inputs gerados aleatoriamente.

### Ferramentas e restrições

Dado que o projeto **só pode** utilizar `numpy`, `pandas`, `matplotlib` e stdlib, não é permitido usar `hypothesis`. Os testes de propriedade são implementados com **`unittest` + geradores aleatórios do próprio `numpy`** seguindo o padrão:

```python
class PropTest(unittest.TestCase):
    N_ITERATIONS = 100
    def test_property_X(self):
        rng = np.random.default_rng(2026)
        for trial in range(self.N_ITERATIONS):
            # 1. gerar entradas aleatórias determinísticas via rng
            # 2. executar código sob teste
            # 3. assertar a propriedade universalmente quantificada
            # 4. registrar contraexemplo na mensagem em caso de falha
```

O determinismo dos geradores (uma única `rng` por teste, inicializada com seed fixa) garante **reprodutibilidade das falhas** — se um teste falha, rodá-lo novamente reproduz o contraexemplo.

### Configuração e convenções

- **Mínimo de 100 iterações** por teste de propriedade (alinhado ao Guia de PBT).
- Cada teste é **anotado com uma tag** no formato: `# Feature: tsp-ga-with-neural-network, Property N: {property_text}`.
- Um único teste de propriedade ⇔ uma única propriedade da seção Correctness Properties.
- Falhas imprimem o **contraexemplo completo**: `seed` da iteração, `N`, permutação(ões) envolvidas e matriz de distâncias (serializadas via `repr`).

### Geradores auxiliares (`tests/_generators.py`)

```python
def gen_coords(rng, n_min=2, n_max=50):
    N = int(rng.integers(n_min, n_max + 1))
    return rng.uniform(-1000, 1000, size=(N, 2))

def gen_permutation(rng, N):
    return rng.permutation(N)

def gen_population(rng, P, N):
    return np.stack([rng.permutation(N) for _ in range(P)])

def gen_separable_dataset(rng, d=2, n=100):
    w = rng.normal(size=d); b = rng.normal()
    X = rng.uniform(0, 1, size=(n, d))
    y = (X @ w + b > 0).astype(float)
    return X, y
```

### Mapeamento Propriedade → Teste

| Propriedade | Arquivo de teste | Nome do teste | Gerador |
|---|---|---|---|
| P1 | `test_properties.py` | `test_distance_matrix_symmetric_zero_diag` | `gen_coords` |
| P2 | `test_properties.py` | `test_route_distance_invariant_under_rotation_and_reflection` | `gen_coords` + `gen_permutation` |
| P3 | `test_properties.py` | `test_all_operators_preserve_permutation_validity` (parametrizado por operador) | `gen_permutation` |
| P4 | `test_properties.py` | `test_crossover_of_identical_parents_is_identity` (parametrizado OX/PMX) | `gen_permutation` |
| P5 | `test_properties.py` | `test_tournament_returns_best_of_sampled` | `gen_population` + `rng.uniform` para fitness |
| P6 | `test_properties.py` | `test_mutation_with_zero_rate_is_identity` (parametrizado) | `gen_permutation` |
| P7 | `test_properties.py` | `test_elitism_monotonicity` | `gen_coords` (N pequeno 5-8 para velocidade) |
| P8 | `test_properties.py` | `test_nn_forward_shape_and_range` | `rng.uniform` sobre entradas |
| P9 | `test_properties.py` | `test_nn_convergence_on_separable_dataset` | `gen_separable_dataset` |
| P10 | `test_properties.py` | `test_predict_is_deterministic` | `rng.uniform` |
| P11 | `test_properties.py` | `test_reproducibility_with_seed` (parametrizado por alvo) | seeds aleatórias |
| P12 | `test_properties.py` | `test_training_set_has_both_classes_and_shapes` | `gen_coords` |
| P13 | `test_properties.py` | `test_aggregate_stats_match_numpy` | `rng.normal` |

Para testes de propriedade que executam o AG completo (P7 e P11 com alvo `run_ga`), usam-se instâncias pequenas (N=5–8 cidades, P=10, G=20) para manter cada iteração na casa de milissegundos.

### Testes unitários e de integração (por módulo)

- `test_tsp_utils.py`: carregamento do CSV real, casos de erro (arquivos ausentes/malformados), seleção das 3 instâncias, cálculo de distância em rotas conhecidas, rota degenerada (Req 2.5).
- `test_genetic_algorithm.py`: validação de `GAConfig` (Req 15.1–15.4), comportamento do seletor por roleta (entrega em pop), exemplos de crossover e mutação com saídas esperadas, ciclo evolutivo curto (G=5) e inspeção do `GAResult`.
- `test_neural_network.py`: arquitetura (shapes de `W1, W2`), treino breve (10 épocas), erro quando `predict_edge` é chamado sem treino (Req 15.6), construção do dataset de treino.
- `test_properties.py`: as 13 propriedades da seção anterior.
- `test_pipeline_smoke.py`: execução do `main.py` com `--runs 2 --sizes pequena --modes AG_Puro AG_RNA` via `subprocess`; verifica existência de CSVs e PNGs (Req 11.6, 11.8, 12.1–12.3).
- `test_report_generator.py`: gera `artigo.tex` e verifica ausência de placeholders `{{...}}` não resolvidos e presença de `\begin{document}`, `\includegraphics`, `\begin{table}`, `\usepackage[brazilian]{babel}` (Req 14.1–14.8).
- `test_imports.py` (smoke): escaneia imports dos módulos permitidos e falha se encontrar imports fora do conjunto `{numpy, pandas, matplotlib, stdlib}` (Req 10.6, 10.7).

### Estratégia de cobertura para funcionalidades não cobertas por PBT

- **Gráficos (Req 12.1–12.6)**: verificação de existência de arquivo PNG e dimensões mínimas (`os.path.getsize > 0`).
- **Geração do artigo LaTeX (Req 14.*)**: verificação textual por regex (ausência de `{{[A-Z_]+}}`, presença de comandos LaTeX essenciais, contagem mínima de `\includegraphics` e `\section`).
- **Restrição de bibliotecas (Req 10.6, 10.7)**: teste estático que itera sobre os arquivos `.py` do projeto, parseia imports com `ast` e falha se qualquer módulo importar algo fora do conjunto permitido.

### Execução dos testes

```
python -m unittest discover -s tests -p "test_*.py" -v
```

Variáveis de ambiente:
- `TSP_DEBUG=1` (default): ativa `assert_valid_permutation` após cada operador.
- `TSP_PROP_ITERATIONS=100` (default): configurável para aumentar o número de iterações em CI.

Nenhum teste depende de rede, GPU ou dataset externo — toda a suíte roda em um laptop em menos de um minuto no modo padrão (N=20, P=30, G=50 para testes de pipeline smoke).

