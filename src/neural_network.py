"""
Módulo `neural_network`: Rede Neural Artificial classificadora de arestas.

Responsabilidades deste módulo:
- Implementar, do zero e utilizando apenas `numpy`, uma Rede Neural de uma
  camada oculta com ativação sigmoid que classifica arestas do TSP como
  "boa conexão" vs "má conexão" (`EdgeClassifier`).
- Expor `forward` e `predict_batch` para propagação direta vetorizada.
- Implementar o treinamento por gradiente descendente (backpropagation
  manual) com perda MSE e taxa de aprendizado configurável (`train`).
- Fornecer `predict_edge` com proteção contra uso antes do treinamento.
- Construir o dataset de treino (arestas positivas via vizinho mais próximo
  e arestas negativas via rotas aleatórias filtradas por percentil) e a
  extração de features normalizadas por aresta (`edge_features`,
  `build_training_set`).

Este módulo é independente do `genetic_algorithm` e é injetado nele via um
contrato fino (a função `predict_edge`). Utiliza exclusivamente `numpy`,
`pandas`, `matplotlib` e a biblioteca padrão.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "EdgeClassifier",
    "edge_features",
    "build_norm_ctx",
    "build_training_set",
]


# ---------------------------------------------------------------------------
# Sigmoid estável (clipping do argumento para evitar overflow em np.exp)
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid elemento a elemento com clipping para estabilidade numérica.

    O ``np.clip(x, -500, 500)`` evita `overflow` em `np.exp(-x)` para
    valores extremos, sem alterar o resultado útil (saturação em 0 ou 1
    acontece muito antes de |x| = 500).
    """
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


# ---------------------------------------------------------------------------
# Classificador de arestas
# ---------------------------------------------------------------------------
class EdgeClassifier:
    """Rede Neural de uma camada oculta para classificar arestas do TSP.

    Arquitetura:
        entrada (``input_dim``) -> camada oculta (``hidden_dim``) com
        ativação sigmoid -> saída escalar com ativação sigmoid.

    A inicialização dos pesos em ``U(-0.25, 0.25)`` é consistente com a
    referência em ``artigo_sample.tex``. Toda aleatoriedade passa por
    ``self.rng = np.random.default_rng(seed)`` para garantir
    reprodutibilidade (Requisito 8.7).

    Parâmetros
    ----------
    input_dim : int
        Dimensão do vetor de features por aresta (default 6).
    hidden_dim : int
        Número de neurônios na camada oculta (default 8).
    seed : int | None
        Semente para o ``Generator`` interno; ``None`` produz pesos
        não determinísticos.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 8,
        seed: int | None = None,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.rng = np.random.default_rng(seed)

        # Pesos iniciais em U(-0.25, 0.25), seguindo o artigo de referência.
        self.W1 = self.rng.uniform(-0.25, 0.25, size=(self.hidden_dim, self.input_dim))
        self.b1 = self.rng.uniform(-0.25, 0.25, size=(self.hidden_dim,))
        self.W2 = self.rng.uniform(-0.25, 0.25, size=(1, self.hidden_dim))
        self.b2 = self.rng.uniform(-0.25, 0.25, size=(1,))

        # Cache das ativações do último forward (usado pelo backward).
        self._cache: tuple[np.ndarray, ...] | None = None
        # Flag de treinamento — `predict_edge` a consulta para guardar o
        # uso prematuro da rede (Requisito 15.6).
        self._trained: bool = False

    # ------------------------------------------------------------------
    # Forward / predict
    # ------------------------------------------------------------------
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Propagação direta com cache das ativações para o backward.

        Parâmetros
        ----------
        X : np.ndarray
            Entrada de shape ``(B, input_dim)``.

        Retorna
        -------
        np.ndarray
            Saída de shape ``(B,)`` com valores em ``(0, 1)``.
        """
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"X deve ter shape (B, {self.input_dim}), recebido {x.shape!r}."
            )

        z1 = x @ self.W1.T + self.b1          # (B, H)
        a1 = _sigmoid(z1)                     # (B, H)
        z2 = a1 @ self.W2.T + self.b2         # (B, 1)
        y_hat = _sigmoid(z2).ravel()          # (B,)

        self._cache = (x, z1, a1, z2, y_hat)
        return y_hat

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Forward vetorizado sem cachear ativações.

        Usado pelos consumidores (`nn_guided_route`, `ox_crossover_rna`)
        para avaliar várias arestas de uma só vez sem interferir com o
        estado interno do `forward`/`train`.
        """
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"X deve ter shape (B, {self.input_dim}), recebido {x.shape!r}."
            )
        z1 = x @ self.W1.T + self.b1
        a1 = _sigmoid(z1)
        z2 = a1 @ self.W2.T + self.b2
        return _sigmoid(z2).ravel()

    # ------------------------------------------------------------------
    # Treinamento (gradiente descendente online, perda MSE)
    # ------------------------------------------------------------------
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        lr: float = 0.01,
    ) -> list[float]:
        """Treina a rede via backprop manual (modo online, perda MSE).

        A cada época as amostras são embaralhadas com ``self.rng`` e
        percorridas uma a uma. Os gradientes seguem o pseudocódigo do
        documento de design: ``dy = 2*(ŷ - y)``,
        ``dz2 = dy * ŷ * (1 - ŷ)``, ``dW2 = np.outer(dz2, a1)``, etc.
        Ao final de cada época registra-se a perda MSE sobre o lote
        completo usando `predict_batch`.

        Parâmetros
        ----------
        X : np.ndarray
            Matriz de features, shape ``(M, input_dim)``.
        y : np.ndarray
            Rótulos em ``{0.0, 1.0}``, shape ``(M,)``.
        epochs : int
            Número de épocas de treinamento (default 100).
        lr : float
            Taxa de aprendizado (default 0.01).

        Retorna
        -------
        list[float]
            Histórico da perda média por época (tamanho ``epochs``).
        """
        x_all = np.asarray(X, dtype=float)
        y_all = np.asarray(y, dtype=float).ravel()
        if x_all.ndim != 2 or x_all.shape[1] != self.input_dim:
            raise ValueError(
                f"X deve ter shape (M, {self.input_dim}), recebido {x_all.shape!r}."
            )
        if y_all.shape[0] != x_all.shape[0]:
            raise ValueError(
                f"y deve ter shape (M,), recebido {y_all.shape!r} "
                f"(M = {x_all.shape[0]})."
            )
        if epochs < 1:
            raise ValueError(f"epochs deve ser >= 1, recebido {epochs!r}.")

        m = x_all.shape[0]
        losses: list[float] = []

        for _ in range(int(epochs)):
            indices = self.rng.permutation(m)
            for idx in indices:
                x_i = x_all[idx]                      # (input_dim,)
                y_i = float(y_all[idx])

                # Forward (uma amostra, mas mantemos shape 2D para cachear).
                z1 = x_i @ self.W1.T + self.b1         # (H,)
                a1 = _sigmoid(z1)                      # (H,)
                z2 = a1 @ self.W2.T + self.b2          # (1,)
                y_hat = _sigmoid(z2)                   # (1,)

                # Backward (MSE com N=1, derivadas seguindo o design).
                dy = 2.0 * (y_hat - y_i)               # (1,)
                dz2 = dy * y_hat * (1.0 - y_hat)       # (1,)
                dW2 = np.outer(dz2, a1)                # (1, H)
                db2 = dz2                              # (1,)
                da1 = self.W2.T @ dz2                  # (H,)
                dz1 = da1 * a1 * (1.0 - a1)            # (H,)
                dW1 = np.outer(dz1, x_i)               # (H, input_dim)
                db1 = dz1                              # (H,)

                # Atualização dos parâmetros.
                self.W2 -= lr * dW2
                self.b2 -= lr * db2
                self.W1 -= lr * dW1
                self.b1 -= lr * db1

            # Perda média da época, calculada em batch para estabilidade.
            y_pred = self.predict_batch(x_all)
            loss_epoca = float(np.mean((y_pred - y_all) ** 2))
            losses.append(loss_epoca)

        self._trained = True
        return losses

    # ------------------------------------------------------------------
    # Predição individual com guarda de não-treinamento
    # ------------------------------------------------------------------
    def predict_edge(self, x: np.ndarray) -> float:
        """Retorna ``ŷ ∈ (0, 1)`` para um vetor de features de uma aresta.

        Levanta ``RuntimeError`` se a rede ainda não foi treinada
        (Requisito 15.6), evitando que consumidores usem saídas
        derivadas de pesos aleatórios.
        """
        if not self._trained:
            raise RuntimeError(
                "RNA não foi treinada: chame .train(...) antes"
            )
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim != 1 or x_arr.shape[0] != self.input_dim:
            raise ValueError(
                f"x deve ter shape ({self.input_dim},), recebido {x_arr.shape!r}."
            )
        return float(self.forward(x_arr[None, :])[0])


# ---------------------------------------------------------------------------
# Features por aresta e construção do dataset de treino
# ---------------------------------------------------------------------------
def build_norm_ctx(coords: np.ndarray, D: np.ndarray) -> dict:
    """Constrói o contexto de normalização para `edge_features`.

    O dicionário retornado carrega os valores mínimos e máximos das
    coordenadas (para normalizar ``x_i``, ``y_i``, ``x_j``, ``y_j`` via
    min-max sobre o bounding box), os extremos de ``D[D > 0]`` (para
    ``d_ij_n``) e o número total de cidades ``N`` (utilizado no cálculo
    de ``d_ij_rank_n``).
    """
    coords_arr = np.asarray(coords, dtype=float)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError(
            f"coords deve ter shape (N, 2), recebido {coords_arr.shape!r}."
        )
    d_arr = np.asarray(D, dtype=float)
    n = coords_arr.shape[0]
    if d_arr.shape != (n, n):
        raise ValueError(
            f"D deve ter shape (N, N) = ({n}, {n}), recebido {d_arr.shape!r}."
        )

    x_min, y_min = coords_arr.min(axis=0)
    x_max, y_max = coords_arr.max(axis=0)

    positive_distances = d_arr[d_arr > 0]
    if positive_distances.size == 0:
        # Degenerescência: todas as cidades coincidem.
        d_min, d_max = 0.0, 0.0
    else:
        d_min = float(positive_distances.min())
        d_max = float(positive_distances.max())

    return {
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "d_min": d_min,
        "d_max": d_max,
        "N": int(n),
    }


def _minmax(value: float, lo: float, hi: float) -> float:
    """Normalização min-max robusta a ``hi == lo`` (retorna 0.5 nesse caso)."""
    if hi <= lo:
        return 0.5
    return (float(value) - lo) / (hi - lo)


def edge_features(
    i: int,
    j: int,
    coords: np.ndarray,
    D: np.ndarray,
    norm_ctx: dict,
) -> np.ndarray:
    """Gera o vetor de 6 features normalizadas para a aresta ``(i, j)``.

    Componentes (todos em ``[0, 1]``):

    1. ``x_i_n`` — coordenada X da cidade ``i`` normalizada pelo bounding
       box do dataset.
    2. ``y_i_n`` — coordenada Y de ``i``, idem.
    3. ``x_j_n`` — coordenada X da cidade ``j``.
    4. ``y_j_n`` — coordenada Y de ``j``.
    5. ``d_ij_n`` — distância ``D[i, j]`` normalizada por min-max sobre
       ``D[D > 0]``.
    6. ``d_ij_rank_n`` — rank de ``D[i, j]`` entre ``{D[i, k] : k != i}``
       dividido por ``N - 1``. Fornece um sinal local de "quão curta é a
       aresta comparada às alternativas a partir de ``i``".
    """
    coords_arr = np.asarray(coords, dtype=float)
    d_arr = np.asarray(D, dtype=float)
    n = int(norm_ctx["N"])
    if not (0 <= i < n and 0 <= j < n):
        raise IndexError(
            f"Índices (i, j) = ({i}, {j}) fora do intervalo [0, {n})."
        )

    x_i, y_i = coords_arr[i]
    x_j, y_j = coords_arr[j]
    d_ij = float(d_arr[i, j])

    x_i_n = _minmax(x_i, norm_ctx["x_min"], norm_ctx["x_max"])
    y_i_n = _minmax(y_i, norm_ctx["y_min"], norm_ctx["y_max"])
    x_j_n = _minmax(x_j, norm_ctx["x_min"], norm_ctx["x_max"])
    y_j_n = _minmax(y_j, norm_ctx["y_min"], norm_ctx["y_max"])
    d_ij_n = _minmax(d_ij, norm_ctx["d_min"], norm_ctx["d_max"])

    # Rank de D[i, j] entre as N-1 arestas incidentes em i.
    if n <= 1:
        d_ij_rank_n = 0.0
    else:
        incident = np.delete(d_arr[i], i)                     # (N-1,)
        # Posição de `d_ij` na ordenação crescente (0 = mais curta).
        rank = int(np.sum(incident < d_ij))
        d_ij_rank_n = rank / (n - 1)

    return np.array(
        [x_i_n, y_i_n, x_j_n, y_j_n, d_ij_n, d_ij_rank_n],
        dtype=float,
    )


def _nearest_neighbor_route(start: int, D: np.ndarray) -> np.ndarray:
    """Constrói uma rota pelo vizinho mais próximo a partir de ``start``.

    Retorna uma permutação ``(N,)`` com as cidades na ordem de visita. A
    rota é fechada implicitamente pelos consumidores (a aresta de retorno
    é ``(rota[-1], rota[0])``).
    """
    d_arr = np.asarray(D, dtype=float)
    n = d_arr.shape[0]
    if not (0 <= start < n):
        raise IndexError(f"start = {start!r} fora do intervalo [0, {n}).")

    visited = np.zeros(n, dtype=bool)
    route = np.empty(n, dtype=np.int64)
    current = int(start)
    route[0] = current
    visited[current] = True

    for step in range(1, n):
        # Distâncias da cidade atual, mascarando as já visitadas.
        distances = d_arr[current].copy()
        distances[visited] = np.inf
        nxt = int(np.argmin(distances))
        route[step] = nxt
        visited[nxt] = True
        current = nxt

    return route


def build_training_set(
    coords: np.ndarray,
    D: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Gera o dataset balanceado de treino da RNA classificadora.

    Estratégia (consistente com o Requisito 9.2 e o design):

    - **Positivos** (rótulo ``1.0``): para cada cidade ``s`` em
      ``range(N)``, constrói a rota do vizinho mais próximo começando em
      ``s``; cada aresta ``(rota[k], rota[(k+1) % N])`` é um exemplo
      positivo. As arestas são representadas como ``frozenset({a, b})``
      para tratar o grafo como não direcionado na checagem de pertinência.
    - **Negativos** (rótulo ``0.0``): para cada cidade ``s``, gera uma
      rota aleatória via ``rng.permutation(N)``; uma aresta ``(a, b)``
      vira candidato negativo se ``D[a, b] > percentil_75(D[D > 0])`` e
      ``{a, b}`` não pertence ao conjunto de arestas positivas.
    - **Balanceamento**: a classe maior é sub-amostrada (sem reposição)
      até igualar o tamanho da menor, via ``rng.choice``.
    - **Embaralhamento final**: concatena positivos e negativos e aplica
      uma única permutação via ``rng`` antes de retornar.

    Retorna
    -------
    (X, y) : tuple[np.ndarray, np.ndarray]
        ``X`` tem shape ``(M, 6)`` e ``y`` shape ``(M,)``.
    """
    coords_arr = np.asarray(coords, dtype=float)
    d_arr = np.asarray(D, dtype=float)
    n = coords_arr.shape[0]
    if d_arr.shape != (n, n):
        raise ValueError(
            f"D deve ter shape (N, N) = ({n}, {n}), recebido {d_arr.shape!r}."
        )
    if n < 2:
        raise ValueError(
            f"N deve ser >= 2 para construir o dataset; recebido N = {n}."
        )

    norm_ctx = build_norm_ctx(coords_arr, d_arr)

    # -------- Coleta de positivos via vizinho mais próximo (N rotas) --------
    positive_edges: set[frozenset[int]] = set()
    positive_features: list[np.ndarray] = []
    for start in range(n):
        route = _nearest_neighbor_route(start, d_arr)
        for k in range(n):
            a = int(route[k])
            b = int(route[(k + 1) % n])
            key = frozenset((a, b))
            if key in positive_edges:
                # Evita duplicar a mesma aresta não direcionada.
                continue
            positive_edges.add(key)
            positive_features.append(edge_features(a, b, coords_arr, d_arr, norm_ctx))

    # -------- Limiar de percentil 75 das distâncias positivas do grafo ------
    positive_distances = d_arr[d_arr > 0]
    if positive_distances.size == 0:
        # Grafo degenerado (todas as distâncias zero) — sem negativos possíveis.
        q75 = np.inf
    else:
        q75 = float(np.percentile(positive_distances, 75))

    # -------- Coleta de negativos via rotas aleatórias (N rotas) ------------
    negative_seen: set[frozenset[int]] = set()
    negative_features: list[np.ndarray] = []
    for _ in range(n):
        route = rng.permutation(n)
        for k in range(n):
            a = int(route[k])
            b = int(route[(k + 1) % n])
            key = frozenset((a, b))
            if key in positive_edges or key in negative_seen:
                continue
            if d_arr[a, b] <= q75:
                continue
            negative_seen.add(key)
            negative_features.append(edge_features(a, b, coords_arr, d_arr, norm_ctx))

    if not positive_features or not negative_features:
        # Caso patológico: uma das classes ficou vazia. Devolvemos os exemplos
        # disponíveis sem balancear para manter o contrato de shapes.
        feats = positive_features + negative_features
        labels = (
            [1.0] * len(positive_features)
            + [0.0] * len(negative_features)
        )
        if not feats:
            return (
                np.empty((0, 6), dtype=float),
                np.empty((0,), dtype=float),
            )
        X = np.stack(feats)
        y = np.asarray(labels, dtype=float)
        perm = rng.permutation(X.shape[0])
        return X[perm], y[perm]

    # -------- Balanceamento por sub-amostragem da classe maior --------------
    pos_arr = np.stack(positive_features)
    neg_arr = np.stack(negative_features)
    m_pos, m_neg = pos_arr.shape[0], neg_arr.shape[0]
    m_min = min(m_pos, m_neg)

    if m_pos > m_min:
        keep = rng.choice(m_pos, size=m_min, replace=False)
        pos_arr = pos_arr[keep]
    if m_neg > m_min:
        keep = rng.choice(m_neg, size=m_min, replace=False)
        neg_arr = neg_arr[keep]

    X = np.concatenate([pos_arr, neg_arr], axis=0)
    y = np.concatenate(
        [np.ones(pos_arr.shape[0], dtype=float), np.zeros(neg_arr.shape[0], dtype=float)]
    )

    # Shuffle final para não entregar positivos antes de negativos.
    perm = rng.permutation(X.shape[0])
    return X[perm], y[perm]
