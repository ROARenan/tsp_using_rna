"""
Módulo `tsp_utils`: utilitários para o Problema do Caixeiro Viajante (TSP).

Responsabilidades deste módulo:
- Carregar o dataset de cidades a partir de um arquivo CSV (`load_dataset`).
- Selecionar instâncias de tamanhos fixos (pequena, média, grande) de forma
  determinística (`select_instance`).
- Construir a matriz de distâncias euclidianas simétrica com diagonal zero
  (`build_distance_matrix`).
- Calcular a distância total de uma rota fechada (`route_distance`).
- Gerar visualizações 2D da rota em PNG (`plot_route`).

Este módulo é a base do sistema: não depende dos demais módulos do pacote e é
importado tanto por `genetic_algorithm` quanto por `neural_network` e `main`.
Utiliza exclusivamente `numpy`, `pandas`, `matplotlib` e a biblioteca padrão
(restrição de bibliotecas do projeto).
"""

from __future__ import annotations

import ast
import os
from typing import Iterable

import matplotlib

# Backend não interativo: necessário para execuções em lote / servidores sem
# display, evitando que `plt.figure()` abra janelas durante o pipeline.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

__all__ = [
    "load_dataset",
    "select_instance",
    "build_distance_matrix",
    "route_distance",
    "plot_route",
    "plot_convergence",
    "plot_comparison",
]


# ---------------------------------------------------------------------------
# Aliases tolerantes para nomes de colunas no formato canônico [city_id, x, y]
# ---------------------------------------------------------------------------
_CITY_ID_ALIASES = {"city_id", "id", "cityid", "city"}
_X_ALIASES = {"x", "coord_x", "coordx", "pos_x"}
_Y_ALIASES = {"y", "coord_y", "coordy", "pos_y"}


def _canonical_column(name: str) -> str | None:
    """Retorna o nome canônico (`city_id`, `x`, `y`) para um alias reconhecido.

    A comparação é feita em minúsculas e sem espaços extras para tolerar
    variações como `City_ID`, `X `, `Y`.
    """
    key = name.strip().lower()
    if key in _CITY_ID_ALIASES:
        return "city_id"
    if key in _X_ALIASES:
        return "x"
    if key in _Y_ALIASES:
        return "y"
    return None


def _try_canonical_format(df: pd.DataFrame) -> pd.DataFrame | None:
    """Tenta interpretar `df` como o formato canônico `[city_id, x, y]`.

    Retorna o DataFrame normalizado (colunas `city_id`, `x`, `y` numéricas) se
    o mapeamento for bem sucedido, ou `None` caso contrário.
    """
    mapping: dict[str, str] = {}
    for col in df.columns:
        canonical = _canonical_column(str(col))
        if canonical is not None and canonical not in mapping.values():
            mapping[col] = canonical

    if set(mapping.values()) != {"city_id", "x", "y"}:
        return None

    renamed = df.rename(columns=mapping)[["city_id", "x", "y"]].copy()
    # Coerção numérica: qualquer célula não numérica vira NaN -> inválido.
    for col in ("city_id", "x", "y"):
        renamed[col] = pd.to_numeric(renamed[col], errors="coerce")
    if renamed[["city_id", "x", "y"]].isna().any().any():
        return None
    return renamed.reset_index(drop=True)


def _try_city_coordinates_format(df: pd.DataFrame) -> pd.DataFrame | None:
    """Tenta interpretar `df` como o formato alternativo com `city_coordinates`.

    Neste formato, cada linha representa uma instância TSP completa e a coluna
    ``city_coordinates`` contém uma string do tipo ``"[[x0, y0], [x1, y1], ...]"``.
    Usa-se ``ast.literal_eval`` na primeira linha para recuperar a lista de
    coordenadas e construir um DataFrame canônico ``[city_id, x, y]``, com
    ``city_id`` derivado do índice.
    """
    coord_col: str | None = None
    for col in df.columns:
        if str(col).strip().lower() == "city_coordinates":
            coord_col = col
            break
    if coord_col is None or len(df) == 0:
        return None

    raw = df.iloc[0][coord_col]
    try:
        parsed = ast.literal_eval(raw) if isinstance(raw, str) else raw
    except (ValueError, SyntaxError):
        return None

    try:
        coords = np.asarray(parsed, dtype=float)
    except (TypeError, ValueError):
        return None
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        return None

    n = coords.shape[0]
    return pd.DataFrame(
        {
            "city_id": np.arange(n, dtype=np.int64),
            "x": coords[:, 0],
            "y": coords[:, 1],
        }
    )


def load_dataset(path: str) -> pd.DataFrame:
    """Carrega o dataset TSP de um arquivo CSV, retornando `[city_id, x, y]`.

    Dois formatos são aceitos, em ordem de prioridade:

    1. **Formato canônico** (uma cidade por linha): colunas ``city_id``, ``x``,
       ``y`` — com aliases tolerantes para variações como ``id``, ``X``, ``Y``.
    2. **Formato alternativo** (uma instância TSP por linha, como em
       ``data/tsp_dataset.csv``): colunas do tipo
       ``instance_id, num_cities, city_coordinates, distance_matrix, best_route,
       total_distance``. Nesse caso, a primeira linha é desempacotada via
       ``ast.literal_eval`` sobre ``city_coordinates`` (string com uma lista de
       pares ``[x, y]``) e convertida para o formato canônico; ``city_id``
       passa a ser o índice da coordenada.

    Parâmetros
    ----------
    path : str
        Caminho para o arquivo CSV.

    Retorna
    -------
    pandas.DataFrame
        DataFrame com exatamente as colunas ``city_id`` (inteiro), ``x`` e
        ``y`` (floats), uma cidade por linha.

    Levanta
    -------
    FileNotFoundError
        Se `path` não existir.
    ValueError
        Se o CSV não puder ser interpretado em nenhum dos dois formatos ou se
        alguma coluna essencial estiver ausente ou não for numérica.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Dataset não encontrado no caminho fornecido: {path!r}"
        )

    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # pandas pode levantar várias classes distintas
        raise ValueError(
            f"Não foi possível ler o CSV em {path!r}: {exc}"
        ) from exc

    if raw.shape[1] == 0 or len(raw) == 0:
        raise ValueError(f"CSV em {path!r} está vazio ou sem colunas.")

    # Tentativa 1: formato canônico [city_id, x, y] com aliases tolerantes.
    canonical = _try_canonical_format(raw)
    if canonical is not None:
        return canonical

    # Tentativa 2: formato alternativo com `city_coordinates` (uma linha = uma
    # instância). Presente em `data/tsp_dataset.csv` deste projeto.
    alt = _try_city_coordinates_format(raw)
    if alt is not None:
        return alt

    raise ValueError(
        "CSV inválido: esperava-se colunas 'city_id', 'x', 'y' (com aliases "
        "tolerantes) ou uma coluna 'city_coordinates' contendo uma lista "
        f"stringificada de pares [x, y]. Colunas encontradas: {list(raw.columns)}"
    )


# ---------------------------------------------------------------------------
# Seleção de instâncias (pequena / média / grande)
# ---------------------------------------------------------------------------
# Tamanhos fixos conforme Requisito 1.4. Aceita-se tanto 'média' (com acento)
# quanto 'media' (sem acento) para robustez a variações de encoding/CLI.
_SIZE_MAP = {
    "pequena": 20,
    "média": 50,
    "media": 50,
    "grande": None,  # None significa "use todas as cidades do dataset".
}


def select_instance(
    df: pd.DataFrame, size: str, seed: int | None = None
) -> pd.DataFrame:
    """Seleciona uma instância do TSP de tamanho pré-definido.

    Parâmetros
    ----------
    df : pandas.DataFrame
        DataFrame retornado por `load_dataset`.
    size : str
        Um de ``'pequena'`` (20 cidades), ``'média'`` (50) ou ``'grande'``
        (todas as cidades).
    seed : int | None
        Semente para a amostragem determinística via `df.sample`.

    Retorna
    -------
    pandas.DataFrame
        Subconjunto de `df` com ``K`` cidades, índice resetado.
    """
    if size not in _SIZE_MAP:
        opcoes = sorted({k for k in _SIZE_MAP})
        raise ValueError(
            f"Tamanho de instância inválido: {size!r}. Use um de {opcoes}."
        )

    k = _SIZE_MAP[size]
    if k is None or k >= len(df):
        # Para 'grande' (ou quando o dataset é menor que o alvo), devolvemos
        # todas as cidades na ordem natural — determinístico por definição.
        return df.reset_index(drop=True).copy()

    return (
        df.sample(n=k, random_state=seed)
        .reset_index(drop=True)
        .copy()
    )


# ---------------------------------------------------------------------------
# Matriz de distâncias e distância de rota (vetorizados)
# ---------------------------------------------------------------------------
def build_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Constrói a matriz de distâncias euclidianas simétrica com diagonal zero.

    Implementação vetorizada via broadcasting:
    ``diff = coords[:, None, :] - coords[None, :, :]``. Em seguida aplicamos
    ``D = 0.5 * (D + D.T)`` para neutralizar qualquer assimetria numérica
    residual e ``np.fill_diagonal(D, 0.0)`` para garantir ``D[i, i] = 0``.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"coords deve ter shape (N, 2), recebido {arr.shape!r}."
        )

    diff = arr[:, None, :] - arr[None, :, :]
    d = np.sqrt((diff * diff).sum(axis=-1))
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def route_distance(route: np.ndarray, D: np.ndarray) -> float:
    """Calcula a distância total da rota fechada via soma vetorizada.

    ``D[route, np.roll(route, -1)].sum()`` encadeia automaticamente o retorno
    da última cidade para a primeira, fechando o ciclo numa única operação.
    """
    r = np.asarray(route)
    if r.ndim != 1:
        raise ValueError(f"route deve ter shape (N,), recebido {r.shape!r}.")
    return float(D[r, np.roll(r, -1)].sum())


# ---------------------------------------------------------------------------
# Visualização
# ---------------------------------------------------------------------------
def plot_route(
    coords: np.ndarray,
    route: Iterable[int] | np.ndarray,
    title: str,
    out_path: str,
) -> None:
    """Salva um PNG com o scatter das cidades e as arestas da rota.

    A última aresta fecha o ciclo (última cidade -> primeira). Cria o
    diretório de saída se ainda não existir e fecha explicitamente a figura
    com `plt.close(fig)` para evitar vazamentos de memória em execuções
    longas (pipeline com múltiplos gráficos).
    """
    coords_arr = np.asarray(coords, dtype=float)
    route_arr = np.asarray(route, dtype=int)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError(
            f"coords deve ter shape (N, 2), recebido {coords_arr.shape!r}."
        )
    if route_arr.ndim != 1:
        raise ValueError(
            f"route deve ter shape (N,), recebido {route_arr.shape!r}."
        )

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Coordenadas ordenadas pela rota, com o ponto inicial repetido no final
    # para desenhar o fechamento do ciclo.
    ordered = coords_arr[route_arr]
    closed = np.vstack([ordered, ordered[0:1]])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(closed[:, 0], closed[:, 1], "-", color="steelblue", linewidth=1.2,
            label="Rota")
    ax.scatter(coords_arr[:, 0], coords_arr[:, 1], s=30, color="crimson",
               zorder=3, label="Cidades")
    # Destaca a cidade de partida.
    start = ordered[0]
    ax.scatter([start[0]], [start[1]], s=90, facecolors="none",
               edgecolors="black", linewidths=1.5, zorder=4,
               label="Cidade inicial")

    ax.set_title(title)
    ax.set_xlabel("Coordenada X")
    ax.set_ylabel("Coordenada Y")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_convergence(
    history_best: list[float] | np.ndarray,
    history_mean: list[float] | np.ndarray,
    title: str,
    out_path: str,
) -> None:
    """Salva um PNG com a evolução do melhor fitness e do fitness médio.

    Lê os históricos por geração (listas ou arrays) e plota duas curvas no
    mesmo eixo: ``"Melhor fitness"`` (valor máximo da geração) e
    ``"Fitness médio"`` (média da população). Usa ``Geração`` como eixo X e
    ``Fitness`` como eixo Y, com título, rótulos e legendas em português.

    A assinatura é desacoplada de ``GAResult`` (o módulo `tsp_utils` não
    depende do `genetic_algorithm`) e também aceita arrays lidos diretamente
    dos CSVs em ``results/history/``.

    Parâmetros
    ----------
    history_best : list[float] | numpy.ndarray
        Série temporal do melhor fitness por geração.
    history_mean : list[float] | numpy.ndarray
        Série temporal do fitness médio por geração.
    title : str
        Título exibido no topo do gráfico.
    out_path : str
        Caminho do PNG a gravar. O diretório pai é criado se ainda não existir.

    Raises
    ------
    ValueError
        Se os vetores forem vazios ou tiverem comprimentos distintos.
    """
    best_arr = np.asarray(history_best, dtype=float)
    mean_arr = np.asarray(history_mean, dtype=float)
    if best_arr.ndim != 1 or mean_arr.ndim != 1:
        raise ValueError(
            "history_best e history_mean devem ser vetores 1D; recebidos "
            f"shapes {best_arr.shape!r} e {mean_arr.shape!r}."
        )
    if best_arr.size == 0 or mean_arr.size == 0:
        raise ValueError(
            "history_best e history_mean não podem ser vazios."
        )
    if best_arr.size != mean_arr.size:
        raise ValueError(
            "history_best e history_mean devem ter o mesmo comprimento; "
            f"recebidos {best_arr.size} e {mean_arr.size}."
        )

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    generations = np.arange(best_arr.size, dtype=int)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        generations,
        best_arr,
        "-",
        color="steelblue",
        linewidth=1.6,
        label="Melhor fitness",
    )
    ax.plot(
        generations,
        mean_arr,
        "--",
        color="darkorange",
        linewidth=1.2,
        label="Fitness médio",
    )

    ax.set_title(title)
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness")
    ax.legend(loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(
    agg: "pd.DataFrame | str",
    size: str,
    out_path: str,
) -> None:
    """Gera um PNG comparando ``AG_Puro`` × ``AG_RNA`` para um dado tamanho.

    Lê o arquivo agregado ``results/runs_aggregated.csv`` (ou recebe o
    ``DataFrame`` diretamente), filtra as linhas do ``size`` solicitado e
    produz um gráfico de barras com a distância final média de cada modo,
    acompanhada de barras de erro correspondentes ao desvio padrão
    (``best_distance_std``). Um arquivo é gerado por tamanho de instância
    em ``figures/comparison_{size}.png``.

    Parâmetros
    ----------
    agg : pandas.DataFrame | str
        DataFrame já carregado ou caminho para o CSV agregado.
    size : str
        Tamanho da instância a filtrar (ex.: ``'pequena'``, ``'média'``,
        ``'grande'``). A string é usada literalmente — o chamador é
        responsável por alinhar com os valores escritos no CSV.
    out_path : str
        Caminho do PNG de saída. O diretório pai é criado se não existir.

    Raises
    ------
    ValueError
        Se o DataFrame não tiver as colunas esperadas ou se não houver
        linhas para o ``size`` informado.
    """
    if isinstance(agg, str):
        df = pd.read_csv(agg)
    else:
        df = agg.copy()

    required = {"size", "mode", "best_distance_mean", "best_distance_std"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"plot_comparison: colunas ausentes no agregado: {sorted(missing)}"
        )

    subset = df[df["size"] == size]
    if subset.empty:
        raise ValueError(
            f"plot_comparison: nenhuma linha para size={size!r} no agregado."
        )

    # Ordena os modos com AG_Puro à esquerda e AG_RNA à direita (quando
    # ambos estão presentes), preservando a ordem original para modos
    # extras/inesperados.
    mode_order = ["AG_Puro", "AG_RNA"]
    present = [m for m in mode_order if m in subset["mode"].tolist()]
    extras = [m for m in subset["mode"].tolist() if m not in mode_order]
    ordered_modes = present + extras
    subset = (
        subset.set_index("mode")
        .loc[ordered_modes]
        .reset_index()
    )

    modes = subset["mode"].tolist()
    means = subset["best_distance_mean"].to_numpy(dtype=float)
    stds = subset["best_distance_std"].to_numpy(dtype=float)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    colors = {"AG_Puro": "steelblue", "AG_RNA": "darkorange"}
    bar_colors = [colors.get(m, "gray") for m in modes]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(modes))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=8,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
        alpha=0.85,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_title(f"Comparação de distância final — instância {size}")
    ax.set_xlabel("Modo")
    ax.set_ylabel("Distância final (média ± desvio)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Anota o valor numérico da média no topo de cada barra para facilitar
    # a leitura nos PNGs que entram no artigo.
    for xi, mean, std in zip(x, means, stds):
        ax.text(
            xi,
            mean + (std if np.isfinite(std) else 0.0),
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
