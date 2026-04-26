"""
Módulo `main`: orquestração do pipeline experimental do projeto TSP + AG + RNA.

Responsabilidades deste módulo:
- Expor uma CLI (`argparse`) com os argumentos `--sizes`, `--modes`, `--runs`,
  `--seed`, `--out-dir`, `--fig-dir` e `--generate-report` para configurar a
  execução dos experimentos.
- Carregar o dataset, construir a matriz de distâncias e, nos modos AG_RNA,
  treinar a RNA uma única vez por `(tamanho, modo)`.
- Executar múltiplas repetições (≥ 10 por padrão) do `run_ga` para cada
  combinação `(tamanho, modo)` com sementes derivadas deterministicamente
  da semente mestra, coletando métricas por execução.
- Persistir históricos por geração e métricas agregadas em `results/` e
  produzir os gráficos de convergência, comparação e melhor rota em
  `figures/`.
- Registrar versões de bibliotecas e a semente utilizada para garantir
  reprodutibilidade experimental e, opcionalmente, acionar a geração do
  artigo LaTeX via `report_generator.generate_latex`.

Utiliza exclusivamente `numpy`, `pandas`, `matplotlib` e a biblioteca padrão.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# Garante que `src/` esteja no sys.path quando este arquivo é invocado
# diretamente (`python src/main.py`), permitindo os imports relativos dos
# módulos-irmãos sem precisar configurar PYTHONPATH externamente.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tsp_utils import (  # noqa: E402  (import após ajuste de sys.path)
    build_distance_matrix,
    load_dataset,
    plot_comparison,
    plot_convergence,
    plot_route,
    select_instance,
)
from genetic_algorithm import GAConfig, run_ga  # noqa: E402
from neural_network import EdgeClassifier, build_training_set  # noqa: E402
from report_generator import generate_latex  # noqa: E402


# Caminho absoluto para o dataset, robusto à invocação a partir da raiz do
# repositório (`python src/main.py`) ou de dentro de `src/`.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "tsp_dataset.csv"


__all__: list[str] = [
    "compute_stats",
    "parse_args",
    "main",
    "persist_results",
    "plot_best_route_figures",
    "plot_comparison_figures",
    "plot_convergence_figures",
    "write_run_metadata",
    "DEFAULT_DATASET_PATH",
]


def compute_stats(v: "np.ndarray | list[float]") -> dict[str, float]:
    """Agrega um vetor de floats em estatísticas descritivas via NumPy.

    Calcula média, desvio padrão, mínimo e máximo usando as funções de
    referência do NumPy (``np.mean``, ``np.std``, ``np.min``, ``np.max``),
    o que garante consistência entre ``results/runs_aggregated.csv`` e as
    tabelas produzidas pelo ``report_generator``.

    Parameters
    ----------
    v:
        Vetor de valores numéricos (``numpy.ndarray`` ou lista de floats)
        sobre o qual as estatísticas serão calculadas. Deve ser não vazio.

    Returns
    -------
    dict[str, float]
        Dicionário com exatamente as chaves ``"mean"``, ``"std"``,
        ``"min"`` e ``"max"``, todas convertidas para ``float`` nativo do
        Python.

    Raises
    ------
    ValueError
        Se ``v`` for vazio, pois estatísticas descritivas não são
        definidas sobre uma amostra de tamanho zero.
    """
    arr = np.asarray(v, dtype=float)
    if arr.size == 0:
        raise ValueError("compute_stats: v vazio")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _slug_size(size: str) -> str:
    """Mapeia um tamanho de instância para um slug ASCII seguro p/ filesystem.

    Mantém nomes sem acentos inalterados e substitui ``'média'`` por
    ``'media'`` para evitar inconsistências de codificação (latin1/utf8)
    em nomes de arquivo.

    Parameters
    ----------
    size:
        Tamanho da instância (``'pequena'``, ``'média'``, ``'media'`` ou
        ``'grande'``).

    Returns
    -------
    str
        Slug ASCII seguro para uso em caminhos de arquivo.
    """
    return "media" if size == "média" else size


def persist_results(payload: dict, out_dir: str | Path) -> dict[str, Path]:
    """Persiste histórico por execução e métricas agregadas em ``out_dir``.

    Três tipos de artefatos são escritos:

    1. **Histórico por execução** em ``{out_dir}/history/{size}_{mode}_{run}.csv``
       com colunas ``generation, best_fitness, mean_fitness`` (geração
       0-indexada em ``0..n_gen-1``).
    2. **Métricas brutas** em ``{out_dir}/runs_raw.csv`` — uma linha por
       execução, seguindo o schema do design.
    3. **Métricas agregadas** em ``{out_dir}/runs_aggregated.csv`` —
       agregado por ``(size, mode)`` via :func:`compute_stats`.

    Parameters
    ----------
    payload:
        Dicionário retornado por :func:`_run_experiments`, contendo as
        chaves ``runs_raw`` (lista de dicts) e ``results_payload`` (lista
        de dicts com ``GAResult`` por execução).
    out_dir:
        Diretório de saída. Criado recursivamente se não existir.

    Returns
    -------
    dict[str, Path]
        Mapa com as chaves ``'runs_raw'``, ``'runs_aggregated'`` e
        ``'history_dir'`` apontando para os arquivos/diretórios escritos.
    """
    out_path = Path(out_dir)
    history_dir = out_path / "history"
    out_path.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    # (1) Histórico por execução ---------------------------------------
    history_files: list[Path] = []
    for entry in payload["results_payload"]:
        size = entry["size"]
        mode = entry["mode"]
        run_id = entry["run_id"]
        result = entry["result"]
        history_best = list(result.history_best)
        history_mean = list(result.history_mean)
        n_gen = len(history_best)
        hist_df = pd.DataFrame(
            {
                "generation": np.arange(n_gen, dtype=int),
                "best_fitness": history_best,
                "mean_fitness": history_mean,
            }
        )
        hist_path = history_dir / f"{_slug_size(size)}_{mode}_{run_id}.csv"
        hist_df.to_csv(hist_path, index=False)
        history_files.append(hist_path)

    # (2) Métricas brutas ----------------------------------------------
    raw_columns = [
        "size",
        "mode",
        "run_id",
        "seed",
        "best_fitness",
        "best_distance",
        "final_mean_fitness",
        "elapsed_seconds",
        "n_generations_effective",
    ]
    raw_df = pd.DataFrame(payload["runs_raw"], columns=raw_columns)
    raw_path = out_path / "runs_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    # (3) Métricas agregadas por (size, mode) --------------------------
    agg_columns = [
        "size",
        "mode",
        "n_runs",
        "best_fitness_mean",
        "best_fitness_std",
        "best_fitness_min",
        "best_fitness_max",
        "best_distance_mean",
        "best_distance_std",
        "best_distance_min",
        "best_distance_max",
        "elapsed_mean",
        "elapsed_std",
    ]
    agg_rows: list[dict] = []
    if not raw_df.empty:
        for (size, mode), group in raw_df.groupby(
            ["size", "mode"], sort=False
        ):
            fit_stats = compute_stats(group["best_fitness"].to_numpy())
            dist_stats = compute_stats(group["best_distance"].to_numpy())
            elapsed_stats = compute_stats(group["elapsed_seconds"].to_numpy())
            agg_rows.append(
                {
                    "size": size,
                    "mode": mode,
                    "n_runs": int(len(group)),
                    "best_fitness_mean": fit_stats["mean"],
                    "best_fitness_std": fit_stats["std"],
                    "best_fitness_min": fit_stats["min"],
                    "best_fitness_max": fit_stats["max"],
                    "best_distance_mean": dist_stats["mean"],
                    "best_distance_std": dist_stats["std"],
                    "best_distance_min": dist_stats["min"],
                    "best_distance_max": dist_stats["max"],
                    "elapsed_mean": elapsed_stats["mean"],
                    "elapsed_std": elapsed_stats["std"],
                }
            )
    agg_df = pd.DataFrame(agg_rows, columns=agg_columns)
    agg_path = out_path / "runs_aggregated.csv"
    agg_df.to_csv(agg_path, index=False)

    print()
    print(f"Artefatos persistidos em '{out_path}':")
    print(f"  - {raw_path} ({len(raw_df)} execuções)")
    print(f"  - {agg_path} ({len(agg_df)} combinações size × mode)")
    print(
        f"  - {history_dir}/ ({len(history_files)} arquivos de histórico)"
    )

    return {
        "runs_raw": raw_path,
        "runs_aggregated": agg_path,
        "history_dir": history_dir,
    }


def plot_convergence_figures(
    payload: dict, fig_dir: str | Path
) -> list[Path]:
    """Gera os PNGs de convergência para cada ``(size, mode)`` do pipeline.

    Para cada combinação ``(size, mode)`` presente em ``payload``, escolhe a
    execução ``run_id == 0`` (primeira repetição — representativa e
    reprodutível dada a semente mestra) e plota a evolução de
    ``history_best`` e ``history_mean`` via
    :func:`tsp_utils.plot_convergence`. Os arquivos são gravados em
    ``{fig_dir}/convergence_{slug_size}_{mode}.png``.

    Parameters
    ----------
    payload:
        Dicionário retornado por :func:`_run_experiments`, contendo a chave
        ``results_payload`` com os ``GAResult`` de cada execução.
    fig_dir:
        Diretório de saída para os PNGs (criado recursivamente se necessário).

    Returns
    -------
    list[pathlib.Path]
        Caminhos dos arquivos PNG efetivamente gravados, na ordem de geração.
    """
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for entry in payload["results_payload"]:
        if entry["run_id"] != 0:
            continue
        size = entry["size"]
        mode = entry["mode"]
        result = entry["result"]
        title = f"Convergência — {size} / {mode}"
        out_path = fig_path / f"convergence_{_slug_size(size)}_{mode}.png"
        plot_convergence(
            result.history_best, result.history_mean, title, str(out_path)
        )
        written.append(out_path)

    if written:
        print()
        print(f"Gráficos de convergência salvos em '{fig_path}':")
        for p in written:
            print(f"  - {p}")

    return written


def plot_best_route_figures(
    payload: dict, fig_dir: str | Path
) -> list[Path]:
    """Gera os PNGs da melhor rota para cada ``(size, mode)`` do pipeline.

    Para cada combinação ``(size, mode)`` presente em ``payload``, usa a
    execução ``run_id == 0`` (primeira repetição — representativa e
    reprodutível dada a semente mestra) e salva um scatter da instância
    com a rota do melhor indivíduo via :func:`tsp_utils.plot_route`. Os
    arquivos são gravados em
    ``{fig_dir}/best_route_{slug_size}_{mode}.png`` (Requisitos 12.3, 12.4,
    12.5 e 12.6).

    Parameters
    ----------
    payload:
        Dicionário retornado por :func:`_run_experiments`, contendo a chave
        ``results_payload`` com ``coords`` e ``GAResult`` de cada execução.
    fig_dir:
        Diretório de saída para os PNGs (criado recursivamente se necessário).

    Returns
    -------
    list[pathlib.Path]
        Caminhos dos arquivos PNG efetivamente gravados, na ordem de geração.
    """
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for entry in payload["results_payload"]:
        if entry["run_id"] != 0:
            continue
        size = entry["size"]
        mode = entry["mode"]
        coords = entry["coords"]
        result = entry["result"]
        title = f"Melhor rota — {size} / {mode}"
        out_path = fig_path / f"best_route_{_slug_size(size)}_{mode}.png"
        plot_route(coords, result.best_individual, title, str(out_path))
        written.append(out_path)

    if written:
        print()
        print(f"Gráficos da melhor rota salvos em '{fig_path}':")
        for p in written:
            print(f"  - {p}")

    return written


def plot_comparison_figures(
    agg_csv_path: str | Path, sizes: list[str], fig_dir: str | Path
) -> list[Path]:
    """Gera um PNG comparativo ``AG_Puro`` × ``AG_RNA`` por tamanho.

    Lê ``runs_aggregated.csv`` e, para cada ``size`` listado, invoca
    :func:`tsp_utils.plot_comparison` com o DataFrame filtrado,
    gravando ``{fig_dir}/comparison_{slug_size}.png`` (Requisitos 12.2,
    12.4, 12.5 e 12.6).

    Sizes sem linhas no agregado são silenciosamente ignorados (útil em
    smoke tests que rodam apenas um subconjunto de tamanhos). Quando o
    agregado contém uma combinação que não é ``AG_Puro`` nem ``AG_RNA``
    (ou apenas um dos dois), o gráfico ainda é produzido com as barras
    disponíveis — o :func:`plot_comparison` cuida da ordenação.

    Parameters
    ----------
    agg_csv_path:
        Caminho para ``results/runs_aggregated.csv`` (ou equivalente).
    sizes:
        Lista de tamanhos a gerar. Aceita ``'média'``/``'media'`` sem
        distinção (o slug ASCII é aplicado apenas ao nome do arquivo).
    fig_dir:
        Diretório de saída para os PNGs (criado recursivamente se necessário).

    Returns
    -------
    list[pathlib.Path]
        Caminhos dos arquivos PNG gravados, na ordem dos ``sizes`` fornecidos.
    """
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    agg_df = pd.read_csv(agg_csv_path)
    if agg_df.empty:
        return []

    written: list[Path] = []
    for size in sizes:
        subset = agg_df[agg_df["size"] == size]
        if subset.empty:
            continue
        out_path = fig_path / f"comparison_{_slug_size(size)}.png"
        plot_comparison(agg_df, size, str(out_path))
        written.append(out_path)

    if written:
        print()
        print(f"Gráficos de comparação salvos em '{fig_path}':")
        for p in written:
            print(f"  - {p}")

    return written


def write_run_metadata(seed: int, out_dir: str | Path) -> Path:
    """Registra versões de bibliotecas e semente utilizada ao final da execução.

    Imprime no stdout e salva em ``{out_dir}/run_metadata.txt`` um bloco
    de metadados no formato chave=valor com as versões de ``numpy``,
    ``pandas`` e ``matplotlib`` (via ``__version__``), a semente mestra
    utilizada e um timestamp ISO-8601 com precisão de segundos.

    Garante a reprodutibilidade experimental (Requisitos 13.3 e 13.4)
    ao deixar registrado, junto dos artefatos da execução, o ambiente
    numérico exato e o valor da semente global.

    Parameters
    ----------
    seed:
        Semente aleatória global utilizada no pipeline experimental.
    out_dir:
        Diretório de saída. Criado recursivamente se não existir.

    Returns
    -------
    pathlib.Path
        Caminho absoluto para o arquivo ``run_metadata.txt`` gravado.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metadata_lines = [
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
        f"matplotlib={matplotlib.__version__}",
        f"seed={seed}",
        f"timestamp={datetime.now().isoformat(timespec='seconds')}",
    ]
    content = "\n".join(metadata_lines) + "\n"

    metadata_path = out_path / "run_metadata.txt"
    metadata_path.write_text(content, encoding="utf-8")

    print()
    print("Metadados da execução:")
    for line in metadata_lines:
        print(f"  {line}")
    print(f"  (salvos em {metadata_path})")

    return metadata_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Constrói o parser da CLI e retorna os argumentos parseados.

    Argumentos suportados (todos com `help=` em português):
        --sizes: tamanhos das instâncias a executar
            (``pequena``/``média``/``grande``; ``media`` aceito como
            sinônimo sem acento).
        --modes: modos de execução (``AG_Puro``/``AG_RNA``).
        --runs: número de execuções independentes por configuração.
        --seed: semente aleatória global para reprodutibilidade.
        --out-dir: diretório de saída dos CSVs de métricas.
        --fig-dir: diretório de saída dos gráficos PNG.
        --generate-report: flag que, quando presente, aciona a geração do
            artigo LaTeX em ``artigo.tex``.

    Parameters
    ----------
    argv:
        Lista opcional de argumentos; quando ``None``, ``argparse`` usa
        ``sys.argv[1:]`` (comportamento padrão da CLI).

    Returns
    -------
    argparse.Namespace
        Namespace com os argumentos parseados.
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Pipeline experimental para resolver o TSP com Algoritmo Genético "
            "(AG) integrado a uma Rede Neural Artificial (RNA) classificadora "
            "de arestas. Executa múltiplas repetições por configuração e "
            "produz métricas agregadas, gráficos e, opcionalmente, o artigo "
            "em LaTeX."
        ),
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        choices=["pequena", "média", "media", "grande"],
        default=["pequena", "média", "grande"],
        help=(
            "Tamanhos das instâncias a executar. Valores aceitos: "
            "'pequena' (20 cidades), 'média'/'media' (50 cidades) e "
            "'grande' (todas as cidades do dataset). Pode receber mais de "
            "um valor separado por espaço. Padrão: pequena, média e grande."
        ),
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["AG_Puro", "AG_RNA"],
        default=["AG_Puro", "AG_RNA"],
        help=(
            "Modos de execução do algoritmo genético. 'AG_Puro' executa o AG "
            "clássico sem rede neural; 'AG_RNA' executa o AG com a RNA "
            "auxiliando na inicialização e no crossover. Pode receber os "
            "dois valores para rodar ambos os modos na mesma invocação. "
            "Padrão: AG_Puro e AG_RNA."
        ),
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help=(
            "Número de execuções independentes por configuração "
            "(tamanho × modo). Recomenda-se no mínimo 10 para obter "
            "relevância estatística nas métricas agregadas. Padrão: 10."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Semente aleatória global utilizada para garantir a "
            "reprodutibilidade da seleção de instância, da inicialização da "
            "RNA e das sementes derivadas de cada execução do AG. "
            "Padrão: 42."
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help=(
            "Diretório de saída para os arquivos CSV com as métricas "
            "(histórico por execução, linhas brutas e métricas agregadas). "
            "Será criado automaticamente se não existir. Padrão: 'results'."
        ),
    )

    parser.add_argument(
        "--fig-dir",
        type=str,
        default="figures",
        help=(
            "Diretório de saída para os gráficos em PNG (convergência, "
            "comparação entre modos e melhor rota). Será criado "
            "automaticamente se não existir. Padrão: 'figures'."
        ),
    )

    parser.add_argument(
        "--generate-report",
        action="store_true",
        help=(
            "Quando presente, gera o artigo científico em LaTeX "
            "('artigo.tex') na raiz do projeto a partir do template e das "
            "métricas agregadas. Requer que o pipeline experimental tenha "
            "sido executado com sucesso."
        ),
    )

    return parser.parse_args(argv)


def _run_experiments(
    args: argparse.Namespace,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
) -> dict:
    """Executa o loop principal do pipeline experimental.

    Para cada combinação ``size × mode × run``:

    1. Carrega o dataset e seleciona a instância do tamanho corrente
       (determinístico dado ``args.seed``).
    2. Constrói a matriz de distâncias ``D`` (uma vez por tamanho,
       reaproveitada entre modos e execuções).
    3. Se o modo for ``'AG_RNA'``, treina a RNA uma única vez por
       ``(size, mode)``: gera o dataset de treino via
       ``build_training_set(coords, D, master_rng)``, constrói um
       ``EdgeClassifier(seed=args.seed)`` e treina com ``epochs=100`` e
       ``lr=0.01``.
    4. Para cada repetição ``r`` de ``0`` a ``args.runs - 1``, deriva
       ``run_seed = int(master_rng.integers(0, 2**31 - 1))`` a partir da
       RNG mestra (reprodutível dada ``args.seed``), monta uma
       ``GAConfig(seed=run_seed)`` com os defaults do design e invoca
       ``run_ga(D, coords, config, nn=nn)``.
    5. Acumula uma linha por execução em ``runs_raw`` (lista de dicts
       seguindo o schema de ``results/runs_raw.csv``) e guarda o
       ``GAResult`` junto com metadados em ``results_payload`` para
       consumo nas tasks 8.5 e 9.x (persistência e plotagem), evitando
       reexecutar o AG.

    Este método implementa exclusivamente a task 8.4 — não escreve CSVs
    nem gera gráficos. A persistência em disco e a geração de figuras
    ficam a cargo das próximas tasks.

    Returns
    -------
    dict
        Dicionário com as seguintes chaves:

        - ``runs_raw`` : ``list[dict]`` — uma entrada por execução,
          pronta para ser convertida em ``pandas.DataFrame`` (task 8.5).
        - ``results_payload`` : ``list[dict]`` — para cada execução, um
          dict contendo ``size``, ``mode``, ``run_id``, ``seed``,
          ``coords``, ``result`` (o ``GAResult`` completo) e, no modo
          ``AG_RNA``, a instância ``nn`` compartilhada do
          ``(size, mode)``. Suficiente para plots e persistência.
        - ``seed`` : ``int`` — a semente mestra efetivamente utilizada.
    """
    master_rng = np.random.default_rng(args.seed)
    df = load_dataset(str(dataset_path))

    runs_raw: list[dict] = []
    results_payload: list[dict] = []
    total_combos = len(args.sizes) * len(args.modes) * args.runs
    combo_idx = 0

    for size in args.sizes:
        inst = select_instance(df, size, seed=args.seed)
        coords = inst[["x", "y"]].to_numpy(dtype=float)
        D = build_distance_matrix(coords)
        n_cities = coords.shape[0]

        for mode in args.modes:
            nn: EdgeClassifier | None = None
            if mode == "AG_RNA":
                # Dataset de treino e RNA treinados uma única vez por
                # (size, mode): todas as execuções `r` desta combinação
                # reutilizam a mesma rede (Requisito 11.2, 11.7).
                X_train, y_train = build_training_set(coords, D, master_rng)
                nn = EdgeClassifier(seed=args.seed)
                nn.train(X_train, y_train, epochs=100, lr=0.01)

            for r in range(args.runs):
                combo_idx += 1
                # Semente por execução derivada da RNG mestra; idêntica
                # sequência dado o mesmo `args.seed` (Propriedade 11).
                run_seed = int(master_rng.integers(0, 2**31 - 1))
                config = GAConfig(seed=run_seed)
                result = run_ga(D, coords, config, nn=nn)

                final_mean_fitness = (
                    float(result.history_mean[-1])
                    if result.history_mean
                    else float("nan")
                )

                record = {
                    "size": size,
                    "mode": mode,
                    "run_id": r,
                    "seed": run_seed,
                    "best_fitness": float(result.best_fitness),
                    "best_distance": float(result.best_distance),
                    "final_mean_fitness": final_mean_fitness,
                    "elapsed_seconds": float(result.elapsed_seconds),
                    "n_generations_effective": int(config.n_generations),
                }
                runs_raw.append(record)

                results_payload.append(
                    {
                        "size": size,
                        "mode": mode,
                        "run_id": r,
                        "seed": run_seed,
                        "coords": coords,
                        "result": result,
                        "nn": nn,
                    }
                )

                print(
                    f"[{combo_idx}/{total_combos}] size={size} mode={mode} "
                    f"run={r + 1}/{args.runs} N={n_cities} "
                    f"best_distance={result.best_distance:.4f} "
                    f"elapsed={result.elapsed_seconds:.2f}s"
                )

    return {
        "runs_raw": runs_raw,
        "results_payload": results_payload,
        "seed": args.seed,
    }


def main(argv: list[str] | None = None) -> dict:
    """Ponto de entrada da CLI.

    Parseia argumentos, executa o loop experimental da task 8.4 e retorna
    um dicionário com as métricas brutas (``runs_raw``) e os resultados
    completos (``results_payload``) para que tasks subsequentes (8.5 —
    persistência de CSVs, 9.x — geração de gráficos, 10.x — artigo
    LaTeX) possam estender o pipeline sem reexecutar o AG.

    Returns
    -------
    dict
        Mesmo payload retornado por :func:`_run_experiments`.
    """
    args = parse_args(argv)
    payload = _run_experiments(args)

    # Persiste histórico por execução e métricas (task 8.5).
    persist_paths = persist_results(payload, args.out_dir)

    # Gera gráficos de convergência para cada (size, mode) (task 9.1).
    plot_convergence_figures(payload, args.fig_dir)

    # Gera PNGs da melhor rota para run==0 de cada (size, mode) (task 9.3).
    plot_best_route_figures(payload, args.fig_dir)

    # Gera PNGs comparativos AG_Puro × AG_RNA por tamanho (task 9.2).
    plot_comparison_figures(
        persist_paths["runs_aggregated"], list(args.sizes), args.fig_dir
    )

    # Registra versões de bibliotecas e semente utilizada (task 8.6).
    write_run_metadata(payload["seed"], args.out_dir)

    # Gera o artigo LaTeX quando solicitado via --generate-report (task 10.2).
    if args.generate_report:
        template_path = REPO_ROOT / "templates" / "artigo_template.tex"
        agg_df = pd.read_csv(persist_paths["runs_aggregated"])
        artigo_path = REPO_ROOT / "artigo.tex"
        generate_latex(template_path, agg_df, artigo_path)
        print()
        print(f"Artigo LaTeX gerado em '{artigo_path}'.")

    # Sumário compacto por (size, mode) para inspeção rápida em stdout.
    print()
    print("Resumo por configuração (média da distância final):")
    print(f"  semente mestra: {payload['seed']}")
    runs_raw = payload["runs_raw"]
    if runs_raw:
        combos: dict[tuple[str, str], list[float]] = {}
        for record in runs_raw:
            key = (record["size"], record["mode"])
            combos.setdefault(key, []).append(record["best_distance"])
        for (size, mode), distances in combos.items():
            stats = compute_stats(distances)
            print(
                f"  size={size:<8} mode={mode:<7} n_runs={len(distances):>3} "
                f"best_distance mean={stats['mean']:.4f} "
                f"std={stats['std']:.4f} min={stats['min']:.4f} "
                f"max={stats['max']:.4f}"
            )

    return payload


if __name__ == "__main__":
    main()
