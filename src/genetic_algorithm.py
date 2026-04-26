"""
Módulo `genetic_algorithm`: núcleo do Algoritmo Genético (AG) para o TSP.

Responsabilidades deste módulo:
- Definir as estruturas de configuração e resultado do AG (`GAConfig`,
  `GAResult`) e a validação de parâmetros de entrada (`validate_config`).
- Implementar o cálculo de `fitness` (1 / distância total) e a verificação de
  validade de permutações em cada estágio do ciclo evolutivo.
- Implementar a inicialização da população (aleatória e, opcionalmente,
  assistida por RNA).
- Implementar operadores de seleção (torneio e roleta), cruzamento (OX e PMX,
  com variante assistida por RNA) e mutação (swap, inversion, scramble).
- Implementar políticas de substituição (elitismo e geracional) e orquestrar
  o ciclo evolutivo completo via `run_ga`.

Este módulo depende de `tsp_utils` (matriz de distâncias e `route_distance`)
e opcionalmente recebe uma instância de `EdgeClassifier` do módulo
`neural_network` para habilitar o modo AG_RNA. Utiliza exclusivamente
`numpy`, `pandas`, `matplotlib` e a biblioteca padrão.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from tsp_utils import route_distance

if TYPE_CHECKING:
    # Importação apenas para tipagem estática — evita ciclo/dependência dura
    # entre os módulos em tempo de execução.
    from neural_network import EdgeClassifier  # noqa: F401

__all__ = [
    "GAConfig",
    "GAResult",
    "validate_config",
    "fitness",
    "assert_valid_permutation",
    "init_population",
    "nn_guided_route",
    "tournament_selection",
    "roulette_selection",
    "ox_crossover",
    "ox_crossover_rna",
    "pmx_crossover",
    "swap_mutation",
    "inversion_mutation",
    "scramble_mutation",
    "elitist_replacement",
    "generational_replacement",
    "run_ga",
]


# ---------------------------------------------------------------------------
# Conjuntos de opções suportadas (usados em validate_config e no dispatch)
# ---------------------------------------------------------------------------
_SELECTION_OPTIONS = ("tournament", "roulette")
_CROSSOVER_OPTIONS = ("ox", "pmx")
_MUTATION_OPTIONS = ("swap", "inversion", "scramble")
_REPLACEMENT_OPTIONS = ("elitist", "generational")


# ---------------------------------------------------------------------------
# Configuração e resultado do AG
# ---------------------------------------------------------------------------
@dataclass
class GAConfig:
    """Hiperparâmetros do Algoritmo Genético.

    Os valores default correspondem à configuração descrita no design.
    Todos os strings ``selection``/``crossover``/``mutation``/``replacement``
    são validados por :func:`validate_config` antes de ``run_ga`` iniciar o
    ciclo evolutivo.
    """

    pop_size: int = 100
    n_generations: int = 500
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    tournament_size: int = 3
    elitism: int = 2
    selection: str = "tournament"    # 'tournament' | 'roulette'
    crossover: str = "ox"            # 'ox' | 'pmx'
    mutation: str = "inversion"      # 'swap' | 'inversion' | 'scramble'
    replacement: str = "elitist"     # 'elitist' | 'generational'
    seed: int | None = None


@dataclass
class GAResult:
    """Resultado final de uma execução de ``run_ga``.

    Atributos
    ---------
    best_individual : np.ndarray
        Melhor permutação encontrada em todo o ciclo (shape ``(N,)``).
    best_fitness : float
        Fitness do melhor indivíduo.
    best_distance : float
        Distância total correspondente ao melhor indivíduo.
    history_best : list[float]
        Melhor fitness registrado em cada geração.
    history_mean : list[float]
        Fitness médio da população em cada geração.
    elapsed_seconds : float
        Tempo total (em segundos) consumido pelo ``run_ga``.
    """

    best_individual: np.ndarray
    best_fitness: float
    best_distance: float
    history_best: list[float] = field(default_factory=list)
    history_mean: list[float] = field(default_factory=list)
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Validação dos hiperparâmetros do AG (Camada 2 do design)
# ---------------------------------------------------------------------------
def validate_config(config: GAConfig, N: int) -> None:
    """Valida os hiperparâmetros antes de iniciar o ciclo evolutivo.

    Falha imediatamente com ``ValueError`` descritivo quando alguma condição
    da Camada 2 do design é violada (Requisitos 15.1–15.4 e consistência
    das opções textuais).

    Parâmetros
    ----------
    config : GAConfig
        Configuração a validar.
    N : int
        Número de cidades da instância; não é diretamente checado aqui mas
        mantido na assinatura para futuras validações dependentes da
        instância (ex.: `tournament_size > N`). Atualmente só ``pop_size``
        baseia o limite superior de ``tournament_size`` conforme o Req 15.4.
    """
    # 1. Tamanho mínimo da população (Req 15.1)
    if config.pop_size <= 1:
        raise ValueError("pop_size deve ser > 1")

    # 2. Número de gerações positivo (Req 15.2)
    if config.n_generations < 1:
        raise ValueError("n_generations deve ser >= 1")

    # 3. Taxas de cruzamento e mutação dentro de [0, 1] (Req 15.3)
    if not (0.0 <= config.crossover_rate <= 1.0):
        raise ValueError("crossover_rate fora de [0,1]")
    if not (0.0 <= config.mutation_rate <= 1.0):
        raise ValueError("mutation_rate fora de [0,1]")

    # 4. Tamanho do torneio compatível com a população (Req 15.4)
    if config.tournament_size > config.pop_size:
        raise ValueError("tournament_size > pop_size")

    # 5. Elitismo consistente com a população
    if config.elitism < 0 or config.elitism > config.pop_size:
        raise ValueError("elitism inválido")

    # 6. Strings de dispatch dentro dos conjuntos suportados
    if config.selection not in _SELECTION_OPTIONS:
        raise ValueError(
            f"selection inválido: {config.selection!r}; "
            f"opções: {_SELECTION_OPTIONS}"
        )
    if config.crossover not in _CROSSOVER_OPTIONS:
        raise ValueError(
            f"crossover inválido: {config.crossover!r}; "
            f"opções: {_CROSSOVER_OPTIONS}"
        )
    if config.mutation not in _MUTATION_OPTIONS:
        raise ValueError(
            f"mutation inválido: {config.mutation!r}; "
            f"opções: {_MUTATION_OPTIONS}"
        )
    if config.replacement not in _REPLACEMENT_OPTIONS:
        raise ValueError(
            f"replacement inválido: {config.replacement!r}; "
            f"opções: {_REPLACEMENT_OPTIONS}"
        )



# ---------------------------------------------------------------------------
# Fitness e validação estrutural de permutações
# ---------------------------------------------------------------------------
def fitness(route: np.ndarray, D: np.ndarray) -> float:
    """Calcula o fitness de uma rota como ``1 / distancia_total``.

    Quando a distância total é exatamente zero (cenário degenerado de todas
    as cidades coincidirem), retorna ``np.finfo(float).max`` para evitar
    ``ZeroDivisionError`` sem introduzir ``inf`` (Requisitos 2.4, 2.5).
    """
    dist = route_distance(route, D)
    if dist == 0.0:
        return float(np.finfo(float).max)
    return 1.0 / dist


def assert_valid_permutation(
    route: np.ndarray, N: int, stage: str
) -> None:
    """Verifica que ``route`` é uma permutação de ``[0, N)``.

    Só executa a checagem se a variável de ambiente ``TSP_DEBUG`` for
    ``'1'`` (default). Em produção é possível desabilitar definindo
    ``TSP_DEBUG=0``. O argumento ``stage`` identifica o operador
    responsável para facilitar o diagnóstico (Requisito 15.5).
    """
    if os.environ.get("TSP_DEBUG", "1") != "1":
        return
    arr = np.asarray(route)
    if arr.ndim != 1 or arr.shape[0] != N:
        raise ValueError(
            f"Permutação inválida após {stage}: shape {arr.shape!r} "
            f"(esperado ({N},))"
        )
    if sorted(arr.tolist()) != list(range(N)):
        raise ValueError(f"Permutação inválida após {stage}: {arr.tolist()}")


# ---------------------------------------------------------------------------
# Inicialização da população (ramo puramente aleatório)
# ---------------------------------------------------------------------------
def init_population(
    N: int,
    P: int,
    rng: np.random.Generator,
    nn: "EdgeClassifier | None" = None,
    coords: np.ndarray | None = None,
    D: np.ndarray | None = None,
    frac_rna: float = 0.5,
) -> np.ndarray:
    """Gera a população inicial como ``P`` permutações de ``[0, N)``.

    Suporta dois modos:

    * **AG_Puro** (``nn is None`` ou ``coords``/``D`` ausentes): todas as
      ``P`` permutações são geradas uniformemente via
      ``rng.permutation(N)``.
    * **AG_RNA** (``nn``, ``coords`` e ``D`` fornecidos): os primeiros
      ``k_rna = int(P * frac_rna)`` indivíduos são construídos via
      :func:`nn_guided_route` com cidade inicial sorteada em ``[0, N)``,
      e os ``P - k_rna`` restantes caem no ramo aleatório. Quando
      ``k_rna == 0`` (por exemplo ``frac_rna == 0`` ou ``P`` muito
      pequeno), o laço assistido é pulado e a geração é 100% aleatória.

    Todos os indivíduos passam por :func:`assert_valid_permutation` antes
    de entrar na matriz final (Requisitos 3.4, 9.4, 9.6).

    Retorna
    -------
    np.ndarray
        Array ``int64`` de shape ``(P, N)`` onde cada linha é uma
        permutação válida dos índices ``[0, N)``.
    """
    if P < 1:
        raise ValueError(f"P deve ser >= 1, recebido {P!r}.")
    if N < 1:
        raise ValueError(f"N deve ser >= 1, recebido {N!r}.")

    # Decide quantos indivíduos serão construídos via RNA. O modo
    # assistido exige que `nn`, `coords` e `D` estejam todos presentes;
    # caso contrário caímos no ramo aleatório puro.
    use_rna = nn is not None and coords is not None and D is not None
    k_rna = int(P * float(frac_rna)) if use_rna else 0
    if k_rna < 0:
        k_rna = 0
    if k_rna > P:
        k_rna = P

    pop = np.empty((P, N), dtype=np.int64)

    # Ramo assistido por RNA (pode ser pulado quando k_rna == 0).
    for i in range(k_rna):
        start = int(rng.integers(0, N))
        individual = nn_guided_route(start, D, coords, nn, rng)
        # `nn_guided_route` já valida internamente, mas revalidamos aqui
        # para homogeneizar o estágio reportado em caso de falha.
        assert_valid_permutation(individual, N, "init_rna")
        pop[i] = individual

    # Ramo aleatório — completa o restante da população.
    for i in range(k_rna, P):
        individual = rng.permutation(N).astype(np.int64, copy=False)
        assert_valid_permutation(individual, N, "init")
        pop[i] = individual

    return pop


# ---------------------------------------------------------------------------
# Inicialização assistida por RNA (vizinho mais próximo probabilístico)
# ---------------------------------------------------------------------------
def nn_guided_route(
    start: int,
    D: np.ndarray,
    coords: np.ndarray,
    nn: "EdgeClassifier",
    rng: np.random.Generator,
) -> np.ndarray:
    """Constrói uma rota por vizinho mais próximo probabilístico guiado pela RNA.

    A partir de uma cidade ``start``, a próxima cidade é amostrada com
    probabilidade proporcional a ``ŷ_ij / D[i, j]``, combinando a
    predição da RNA (``ŷ ∈ (0, 1)``) com o inverso da distância. Isso
    atende ao Requisito 3.4 / 9.4 e ao pseudocódigo do design.

    O ``norm_ctx`` de normalização das features é construído uma única
    vez por chamada (via ``build_norm_ctx``), e a predição é feita em
    batch sobre todas as candidatas de cada passo.

    Parâmetros
    ----------
    start : int
        Cidade inicial (índice em ``[0, N)``).
    D : np.ndarray
        Matriz de distâncias ``(N, N)``.
    coords : np.ndarray
        Coordenadas ``(N, 2)``.
    nn : EdgeClassifier
        Rede neural já treinada (``predict_batch`` disponível).
    rng : np.random.Generator
        Gerador aleatório local.

    Retorna
    -------
    np.ndarray
        Permutação válida ``(N,)`` de ``int64``.
    """
    # Import local para evitar ciclo de import em tempo de carga do módulo.
    from neural_network import edge_features, build_norm_ctx

    d_arr = np.asarray(D, dtype=float)
    coords_arr = np.asarray(coords, dtype=float)
    n = int(d_arr.shape[0])
    if not (0 <= int(start) < n):
        raise IndexError(f"start = {start!r} fora do intervalo [0, {n}).")
    if coords_arr.shape != (n, 2):
        raise ValueError(
            f"coords deve ter shape ({n}, 2), recebido {coords_arr.shape!r}."
        )

    norm_ctx = build_norm_ctx(coords_arr, d_arr)

    route = np.empty(n, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    current = int(start)
    route[0] = current
    visited[current] = True

    for step in range(1, n):
        # Índices das cidades ainda não visitadas.
        candidates = np.flatnonzero(~visited)
        if candidates.size == 1:
            # Último passo — só há uma opção; atalho evita divisão degenerada.
            nxt = int(candidates[0])
        else:
            # Features (batch) e predições da RNA para cada candidata.
            features = np.stack(
                [
                    edge_features(current, int(c), coords_arr, d_arr, norm_ctx)
                    for c in candidates
                ]
            )
            scores = np.asarray(nn.predict_batch(features), dtype=float)

            # Distâncias current -> candidata; guarda contra zero.
            distances = d_arr[current, candidates].astype(float, copy=True)
            safe_dists = np.where(distances > 0.0, distances, np.finfo(float).tiny)

            priors = scores / safe_dists
            total = float(priors.sum())
            if (not np.isfinite(total)) or total <= 0.0:
                # Fallback: distribuição uniforme sobre as candidatas.
                probs = np.full(candidates.size, 1.0 / candidates.size)
            else:
                probs = priors / total

            nxt = int(rng.choice(candidates, p=probs))

        route[step] = nxt
        visited[nxt] = True
        current = nxt

    assert_valid_permutation(route, n, "nn_guided_route")
    return route


# ---------------------------------------------------------------------------
# Operadores de seleção
# ---------------------------------------------------------------------------
def tournament_selection(
    pop: np.ndarray,
    fit: np.ndarray,
    K: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Seleciona um indivíduo por torneio de tamanho ``K``.

    Sorteia ``K`` índices sem reposição e retorna ``(individuo, idx)``
    onde ``idx`` é o índice do vencedor na população original. Manter o
    índice junto facilita tanto os testes de propriedade (P5) quanto o
    rastreamento da pressão seletiva.
    """
    p = len(pop)
    if K < 1 or K > p:
        raise ValueError(
            f"Tamanho de torneio K={K} inválido para população de tamanho {p}."
        )
    sampled = rng.choice(p, size=K, replace=False)
    winner = int(sampled[int(np.argmax(fit[sampled]))])
    return pop[winner], winner


def roulette_selection(
    pop: np.ndarray,
    fit: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Seleção por roleta proporcional ao fitness.

    Probabilidade de cada indivíduo é ``fit[i] / fit.sum()``. Se a soma
    for ``0`` ou não finita (por qualquer razão numérica), aplicamos um
    fallback para distribuição uniforme para garantir que a função sempre
    retorne um indivíduo pertencente à população (Requisito 4.5).
    """
    p = len(pop)
    total = float(np.sum(fit))
    if not np.isfinite(total) or total <= 0.0:
        probs = np.full(p, 1.0 / p)
    else:
        probs = np.asarray(fit, dtype=float) / total
    idx = int(rng.choice(p, p=probs))
    return pop[idx], idx


# ---------------------------------------------------------------------------
# Operadores de cruzamento
# ---------------------------------------------------------------------------
def ox_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Order Crossover (OX) para permutações.

    Sorteia ``a, b = sorted(rng.choice(N, size=2, replace=False))``, copia
    o segmento ``[a..b]`` de ``p1`` no filho e preenche as posições
    restantes com os genes de ``p2`` na ordem, começando em ``(b+1) % N``
    e pulando duplicatas. Preserva validade da permutação (Requisitos
    5.1, 5.3, 5.4, 5.5).
    """
    parent1 = np.asarray(p1, dtype=np.int64)
    parent2 = np.asarray(p2, dtype=np.int64)
    n = parent1.shape[0]
    if parent2.shape[0] != n:
        raise ValueError(
            f"OX: pais com tamanhos distintos ({n} vs {parent2.shape[0]})."
        )
    if n == 1:
        return parent1.copy()

    a, b = sorted(rng.choice(n, size=2, replace=False).tolist())

    child = np.full(n, -1, dtype=np.int64)
    segment = parent1[a : b + 1]
    child[a : b + 1] = segment
    used = set(segment.tolist())

    idx_p2 = (b + 1) % n
    idx_child = (b + 1) % n
    # Número de posições a preencher fora do segmento.
    remaining = n - (b - a + 1)
    while remaining > 0:
        gene = int(parent2[idx_p2])
        if gene not in used:
            child[idx_child] = gene
            used.add(gene)
            idx_child = (idx_child + 1) % n
            remaining -= 1
        idx_p2 = (idx_p2 + 1) % n

    assert_valid_permutation(child, n, "after_ox")
    return child


def ox_crossover_rna(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    D: np.ndarray,
    coords: np.ndarray,
    nn: "EdgeClassifier",
) -> np.ndarray:
    """Variante de OX assistida pela RNA (Requisitos 5.6, 9.4, 9.6).

    Etapas alinhadas ao design:

    1. Sorteia os cortes ``a, b = sorted(rng.choice(N, size=2, replace=False))``
       e copia o segmento ``p1[a..b]`` no filho nas posições ``[a..b]``.
    2. Constrói ``remaining_p2`` percorrendo ``p2`` a partir de
       ``(b + 1) % N``, coletando apenas os genes que não estão no
       segmento. Essa ordem natural de ``p2`` é preservada como
       **desempate** nas etapas seguintes.
    3. Constrói a lista ``positions_to_fill`` com os índices do filho
       fora do segmento, na ordem ``(b+1) % N, (b+2) % N, …``
       (``N - (b - a + 1)`` posições).
    4. Para cada posição a preencher, identifica a **última cidade
       inserida** no filho e calcula, via ``nn.predict_batch``, o score
       ``ŷ`` da aresta entre essa cidade e cada candidato restante de
       ``p2``. Ordena por score decrescente usando ``np.argsort`` com
       ``kind='stable'`` — assim, empates mantêm a ordem original de
       ``p2``. Seleciona o topo, insere no filho e remove da lista de
       candidatos.

    A assinatura casa com o contrato de ``ox_crossover`` (``p1, p2,
    rng``) estendida pelos artefatos necessários à consulta da RNA
    (``D``, ``coords``, ``nn``). O import de ``edge_features`` e
    ``build_norm_ctx`` é feito localmente para evitar ciclos em tempo
    de carga do módulo (mesma estratégia de ``nn_guided_route``).
    """
    # Import local para evitar ciclo de import em tempo de carga.
    from neural_network import edge_features, build_norm_ctx

    parent1 = np.asarray(p1, dtype=np.int64)
    parent2 = np.asarray(p2, dtype=np.int64)
    n = parent1.shape[0]
    if parent2.shape[0] != n:
        raise ValueError(
            f"OX-RNA: pais com tamanhos distintos ({n} vs {parent2.shape[0]})."
        )
    if n == 1:
        return parent1.copy()

    d_arr = np.asarray(D, dtype=float)
    coords_arr = np.asarray(coords, dtype=float)
    if d_arr.shape != (n, n):
        raise ValueError(
            f"OX-RNA: D deve ter shape ({n}, {n}), recebido {d_arr.shape!r}."
        )
    if coords_arr.shape != (n, 2):
        raise ValueError(
            f"OX-RNA: coords deve ter shape ({n}, 2), recebido {coords_arr.shape!r}."
        )

    # 1. Corte e cópia do segmento de p1.
    a, b = sorted(rng.choice(n, size=2, replace=False).tolist())
    child = np.full(n, -1, dtype=np.int64)
    segment = parent1[a : b + 1]
    child[a : b + 1] = segment
    segment_set = set(segment.tolist())

    # 2. Candidatos de p2 fora do segmento, na ordem natural de p2
    #    começando em (b + 1) % N. Essa ordem é o critério de desempate.
    remaining_p2: list[int] = []
    for k in range(n):
        gene = int(parent2[(b + 1 + k) % n])
        if gene not in segment_set:
            remaining_p2.append(gene)

    # 3. Posições do filho a preencher, na mesma ordem de OX clássico.
    num_to_fill = n - (b - a + 1)
    positions_to_fill = [(b + 1 + k) % n for k in range(num_to_fill)]

    # Contexto de normalização construído uma única vez.
    norm_ctx = build_norm_ctx(coords_arr, d_arr)

    # 4. Preenchimento guiado pela RNA, em cada passo escolhendo a
    #    candidata de maior ŷ para a aresta (last_inserted -> candidata).
    last_inserted = int(segment[-1])  # última cidade inserida até agora
    for pos in positions_to_fill:
        if len(remaining_p2) == 1:
            # Último candidato — nada a ordenar.
            chosen_idx = 0
        else:
            candidates = np.asarray(remaining_p2, dtype=np.int64)
            features = np.stack(
                [
                    edge_features(last_inserted, int(c), coords_arr, d_arr, norm_ctx)
                    for c in candidates
                ]
            )
            scores = np.asarray(nn.predict_batch(features), dtype=float)
            # `np.argsort` com `kind='stable'` mantém a ordem original em
            # empates; negamos os scores para obter ordenação decrescente.
            order = np.argsort(-scores, kind="stable")
            chosen_idx = int(order[0])

        gene = int(remaining_p2.pop(chosen_idx))
        child[pos] = gene
        last_inserted = gene

    assert_valid_permutation(child, n, "after_ox_rna")
    return child


def pmx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Partially Mapped Crossover (PMX) para permutações.

    Segue o pseudocódigo do design: copia ``p2`` no filho, sobrescreve o
    segmento ``[a..b]`` com ``p1[a..b]`` e resolve conflitos fora do
    segmento seguindo o mapeamento ``p1[i] -> p2[i]`` até encontrar um
    gene que não colida com o segmento. Preserva validade da permutação.
    """
    parent1 = np.asarray(p1, dtype=np.int64)
    parent2 = np.asarray(p2, dtype=np.int64)
    n = parent1.shape[0]
    if parent2.shape[0] != n:
        raise ValueError(
            f"PMX: pais com tamanhos distintos ({n} vs {parent2.shape[0]})."
        )
    if n == 1:
        return parent1.copy()

    a, b = sorted(rng.choice(n, size=2, replace=False).tolist())

    child = parent2.copy()
    mapping: dict[int, int] = {}
    segment_p1 = parent1[a : b + 1]
    segment_set = set(segment_p1.tolist())

    for i in range(a, b + 1):
        gene_p1 = int(parent1[i])
        gene_p2 = int(parent2[i])
        child[i] = gene_p1
        mapping[gene_p1] = gene_p2

    # Resolve conflitos fora do segmento.
    outside = list(range(0, a)) + list(range(b + 1, n))
    for i in outside:
        gene = int(child[i])
        # Segue a cadeia de mapeamento até sair do segmento.
        while gene in segment_set:
            gene = mapping[gene]
        child[i] = gene

    assert_valid_permutation(child, n, "after_pmx")
    return child



# ---------------------------------------------------------------------------
# Operadores de mutação
# ---------------------------------------------------------------------------
def swap_mutation(
    ind: np.ndarray,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação por troca: com probabilidade ``rate``, permuta 2 posições.

    Com ``rate=0.0`` retorna sempre ``ind.copy()`` (``rng.random() >= 0.0``
    é sempre verdadeiro) — atende à Propriedade 6.
    """
    arr = np.asarray(ind, dtype=np.int64)
    n = arr.shape[0]
    if rng.random() >= rate or n < 2:
        return arr.copy()
    i, j = rng.choice(n, size=2, replace=False).tolist()
    out = arr.copy()
    out[i], out[j] = out[j], out[i]
    assert_valid_permutation(out, n, "after_swap")
    return out


def inversion_mutation(
    ind: np.ndarray,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação por inversão: reverte um segmento ``[i..j]`` com prob. ``rate``."""
    arr = np.asarray(ind, dtype=np.int64)
    n = arr.shape[0]
    if rng.random() >= rate or n < 2:
        return arr.copy()
    i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
    out = arr.copy()
    out[i : j + 1] = out[i : j + 1][::-1]
    assert_valid_permutation(out, n, "after_inversion")
    return out


def scramble_mutation(
    ind: np.ndarray,
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação por embaralhamento: shuffle do segmento ``[i..j]``."""
    arr = np.asarray(ind, dtype=np.int64)
    n = arr.shape[0]
    if rng.random() >= rate or n < 2:
        return arr.copy()
    i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
    out = arr.copy()
    segment = out[i : j + 1].copy()
    rng.shuffle(segment)
    out[i : j + 1] = segment
    assert_valid_permutation(out, n, "after_scramble")
    return out


# ---------------------------------------------------------------------------
# Políticas de substituição
# ---------------------------------------------------------------------------
def elitist_replacement(
    old_pop: np.ndarray,
    old_fit: np.ndarray,
    new_pop: np.ndarray,
    new_fit: np.ndarray,
    E: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Substituição com elitismo: preserva os ``E`` melhores da geração anterior.

    Concatena os ``E`` melhores da população anterior com a nova população
    gerada e seleciona, entre esses ``E + P`` indivíduos, os ``P`` de
    maior fitness (onde ``P = len(new_pop)``). Isso implementa a
    Propriedade 7 (monotonicidade do melhor fitness ao longo das gerações).

    Para ``E == 0`` degenera para substituição geracional.
    """
    p = len(new_pop)
    if E <= 0:
        return new_pop.copy(), new_fit.copy()

    e = min(E, len(old_pop))
    elite_idx = np.argsort(old_fit)[-e:]
    combined_pop = np.concatenate([old_pop[elite_idx], new_pop], axis=0)
    combined_fit = np.concatenate([old_fit[elite_idx], new_fit], axis=0)

    top_idx = np.argsort(combined_fit)[-p:]
    return combined_pop[top_idx], combined_fit[top_idx]


def generational_replacement(
    old_pop: np.ndarray,
    old_fit: np.ndarray,
    new_pop: np.ndarray,
    new_fit: np.ndarray,
    E: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Substituição geracional: descarta integralmente a geração anterior.

    Assinatura uniforme com ``elitist_replacement`` para simplificar o
    dispatch em ``run_ga``; o parâmetro ``E`` é ignorado aqui por
    definição da política geracional (Requisito 7.2).
    """
    _ = (old_pop, old_fit, E)
    return new_pop.copy(), new_fit.copy()


# ---------------------------------------------------------------------------
# Orquestração do ciclo evolutivo
# ---------------------------------------------------------------------------
def _evaluate_population(pop: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Avalia o fitness de toda a população linha a linha."""
    return np.array([fitness(ind, D) for ind in pop], dtype=float)


def run_ga(
    D: np.ndarray,
    coords: np.ndarray,
    config: GAConfig,
    nn: "EdgeClassifier | None" = None,
    rna_init_fraction: float = 0.5,
) -> GAResult:
    """Executa o ciclo evolutivo completo e retorna um ``GAResult``.

    Passos (alinhados ao design):

    1. ``validate_config(config, N)`` onde ``N = D.shape[0]``.
    2. Cria o ``rng`` local com ``np.random.default_rng(config.seed)`` para
       garantir reprodutibilidade (Propriedade 11).
    3. Cronometra via ``time.perf_counter``.
    4. Inicializa a população (ramo aleatório em AG_Puro; quando ``nn``
       é fornecido junto com ``coords`` e ``D``, uma fração
       ``rna_init_fraction`` dos indivíduos é semeada por
       :func:`nn_guided_route`).
    5. Loop de ``n_generations``: seleção → (cruzamento com taxa) →
       mutação → avaliação → substituição → registro de histórico.
    6. Mantém um melhor global (``best_individual``/``best_fitness``)
       atualizado a cada geração.

    Quando ``nn`` é fornecido e ``config.crossover == 'ox'``, o cruzamento
    é roteado para :func:`ox_crossover_rna`. Para PMX mantemos o operador
    puro em ambos os modos. O fitness objetivo (``1 / distancia_total``)
    permanece idêntico entre AG_Puro e AG_RNA, de forma que a comparação
    experimental compara exclusivamente a influência da RNA nos
    operadores de inicialização e cruzamento (Requisitos 9.4, 9.6, 9.7).
    """
    # 1. Validação dos hiperparâmetros.
    N = int(np.asarray(D).shape[0])
    validate_config(config, N)

    # 2. RNG local e cronômetro.
    rng = np.random.default_rng(config.seed)
    t0 = time.perf_counter()

    # 3. Dispatch dos operadores com base nas strings da config.
    selection_op = config.selection
    crossover_op = config.crossover
    mutation_op = config.mutation
    replacement_op = config.replacement

    mutation_fn_map = {
        "swap": swap_mutation,
        "inversion": inversion_mutation,
        "scramble": scramble_mutation,
    }
    replacement_fn_map = {
        "elitist": elitist_replacement,
        "generational": generational_replacement,
    }
    mutation_fn = mutation_fn_map[mutation_op]
    replacement_fn = replacement_fn_map[replacement_op]

    # Quando `nn` está presente e o crossover configurado é OX, o design
    # roteia o operador para a variante assistida `ox_crossover_rna`
    # (Requisitos 9.4, 9.6). Para PMX mantemos o operador puro em ambos os
    # modos — o design só especifica uma variante assistida para OX. O
    # fitness objetivo (`1 / distancia_total`) permanece idêntico em
    # AG_Puro e AG_RNA, mantendo a comparação experimental justa
    # (Requisito 9.7).
    use_rna_crossover = nn is not None and crossover_op == "ox"

    # 4. Inicialização da população e avaliação.
    population = init_population(
        N,
        config.pop_size,
        rng,
        nn=nn,
        coords=coords,
        D=D,
        frac_rna=rna_init_fraction,
    )
    fit_values = _evaluate_population(population, D)

    # Melhor global (robusto mesmo sem elitismo).
    best_idx = int(np.argmax(fit_values))
    best_individual = population[best_idx].copy()
    best_fitness = float(fit_values[best_idx])

    history_best: list[float] = []
    history_mean: list[float] = []

    # 5. Ciclo evolutivo.
    for _gen in range(config.n_generations):
        # Constrói a nova população de `pop_size` filhos.
        new_population = np.empty_like(population)
        for i in range(config.pop_size):
            # -- Seleção de dois pais --
            if selection_op == "tournament":
                parent_a, _ = tournament_selection(
                    population, fit_values, config.tournament_size, rng
                )
                parent_b, _ = tournament_selection(
                    population, fit_values, config.tournament_size, rng
                )
            else:  # 'roulette'
                parent_a, _ = roulette_selection(population, fit_values, rng)
                parent_b, _ = roulette_selection(population, fit_values, rng)

            # -- Cruzamento com taxa --
            if rng.random() < config.crossover_rate:
                if crossover_op == "ox":
                    if use_rna_crossover:
                        child = ox_crossover_rna(
                            parent_a, parent_b, rng, D, coords, nn
                        )
                    else:
                        child = ox_crossover(parent_a, parent_b, rng)
                else:  # 'pmx'
                    child = pmx_crossover(parent_a, parent_b, rng)
            else:
                child = parent_a.copy()

            # -- Mutação --
            child = mutation_fn(child, config.mutation_rate, rng)

            new_population[i] = child

        # Avaliação da nova geração.
        new_fit = _evaluate_population(new_population, D)

        # Substituição.
        population, fit_values = replacement_fn(
            population, fit_values, new_population, new_fit, config.elitism
        )

        # Registro de histórico e atualização do melhor global.
        gen_best = float(np.max(fit_values))
        gen_mean = float(np.mean(fit_values))
        history_best.append(gen_best)
        history_mean.append(gen_mean)

        if gen_best > best_fitness:
            best_idx = int(np.argmax(fit_values))
            best_fitness = gen_best
            best_individual = population[best_idx].copy()

    elapsed = time.perf_counter() - t0

    # 6. Distância correspondente ao melhor fitness.
    if best_fitness > 0 and np.isfinite(best_fitness):
        best_distance = 1.0 / best_fitness
    else:
        best_distance = 0.0

    return GAResult(
        best_individual=best_individual,
        best_fitness=best_fitness,
        best_distance=best_distance,
        history_best=history_best,
        history_mean=history_mean,
        elapsed_seconds=float(elapsed),
    )
