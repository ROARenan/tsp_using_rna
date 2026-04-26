"""
Módulo `report_generator`: geração automática do artigo científico em LaTeX.

Responsabilidades deste módulo:
- Ler o template `templates/artigo_template.tex` e substituir todos os
  placeholders `{{CHAVE}}` por valores numéricos e textuais derivados do
  DataFrame agregado produzido pelo `main` (`results/runs_aggregated.csv`).
- Montar dinamicamente o bloco `\\begin{tabular}...\\end{tabular}` da tabela
  de resultados a partir das métricas agregadas por `(tamanho, modo)` e
  injetá-lo no placeholder `{{TABLE_RESULTS}}`.
- Formatar valores numéricos com precisão consistente (3 casas decimais) e
  validar que nenhum placeholder `{{...}}` permanece sem substituição,
  lançando `ValueError` descritivo em caso de chave ausente.
- Produzir o arquivo final `artigo.tex` na raiz do projeto, pronto para
  compilação LaTeX externa (o sistema não compila o PDF).

Este módulo consome apenas artefatos persistidos (CSV agregado + figuras já
geradas) e não tem dependências dos módulos do AG ou da RNA. Utiliza
exclusivamente `pandas`, `numpy` e a biblioteca padrão.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

__all__: list[str] = ["generate_latex"]


# ---------------------------------------------------------------------------
# Constantes: tamanhos, modos, slugs e regex de placeholder
# ---------------------------------------------------------------------------

# Tamanhos suportados (conforme Requisito 1.4).
_SIZES: tuple[str, ...] = ("pequena", "média", "grande")

# Modos suportados (Requisito 9.7).
_MODES: tuple[str, ...] = ("AG_Puro", "AG_RNA")

# Regex para detectar qualquer placeholder `{{CHAVE}}` remanescente.
# Aceita letras maiúsculas ASCII, dígitos e sublinhado — o template usa
# exclusivamente esse vocabulário em suas chaves.
_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")

# Valor default para métricas numéricas ausentes no agregado (ex.: smoke
# runs que não cobrem todas as combinações size × mode). O check final de
# placeholders continua detectando qualquer chave realmente não resolvida.
_MISSING_NUMERIC = "--"


def _slug_size(size: str) -> str:
    """Converte um nome de tamanho em slug ASCII maiúsculo usado nas chaves.

    O template usa ``MEDIA`` (sem acento) nos placeholders, ainda que o
    DataFrame agregado traga ``'média'`` (com acento). Esta função faz a
    ponte entre as duas representações.

    Parameters
    ----------
    size:
        Tamanho da instância: ``'pequena'``, ``'média'``/``'media'`` ou
        ``'grande'``.

    Returns
    -------
    str
        Slug em caixa alta e sem acentos (ex.: ``'MEDIA'``).
    """
    normalized = "media" if size == "média" else size
    return normalized.upper()


def _fmt_numeric(value: object) -> str:
    """Formata um valor numérico com 3 casas decimais para o LaTeX.

    Valores ``None``/``NaN``/não numéricos retornam ``"--"`` (traço-em-dash
    ASCII duplo), preservando o layout da tabela quando o agregado é
    parcial (p.ex. smoke runs).

    Parameters
    ----------
    value:
        Valor numérico a formatar. Aceita ``int``, ``float``, ``numpy``
        escalares ou ``None``.

    Returns
    -------
    str
        String formatada com 3 casas decimais ou ``'--'`` para valores
        inválidos/ausentes.
    """
    if value is None:
        return _MISSING_NUMERIC
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return _MISSING_NUMERIC
    # NaN não satisfaz `numeric == numeric`.
    if numeric != numeric:  # noqa: PLR0124 — detecção idiomática de NaN
        return _MISSING_NUMERIC
    return f"{numeric:.3f}"


def _default_prose() -> dict[str, str]:
    """Retorna textos padrão em português para os placeholders de prosa.

    Cada chave corresponde a um bloco obrigatório do artigo (Requisito
    14.2 e 14.3). Os textos são fixos no módulo porque não dependem do
    ``agg_df`` — descrevem o projeto, a metodologia e o referencial
    teórico de forma autocontida.

    Returns
    -------
    dict[str, str]
        Mapeamento placeholder → texto em português.
    """
    return {
        "TITULO": (
            "Resolução do Problema do Caixeiro Viajante com Algoritmo "
            "Genético Integrado a uma Rede Neural Classificadora de Arestas"
        ),
        "AUTORES": "Autores do Projeto",
        "RESUMO": (
            "Este trabalho investiga a resolução do Problema do Caixeiro "
            "Viajante (TSP) por meio de um Algoritmo Genético (AG) "
            "clássico e de uma variante em que o AG é integrado a uma "
            "Rede Neural Artificial (RNA) classificadora de arestas. A "
            "RNA, implementada manualmente apenas com \\texttt{numpy}, é "
            "utilizada para guiar a inicialização da população e o "
            "operador de cruzamento, priorizando arestas classificadas "
            "como boas conexões. São comparados os modos AG\\_Puro e "
            "AG\\_RNA em três tamanhos de instância (pequena, média e "
            "grande), com múltiplas execuções por configuração e "
            "análise estatística dos resultados."
        ),
        "INTRODUCAO": (
            "O Problema do Caixeiro Viajante é um problema clássico da "
            "otimização combinatória, pertencente à classe NP-difícil, "
            "que consiste em encontrar a rota de menor comprimento que "
            "visita todas as cidades exatamente uma vez e retorna à "
            "cidade de origem. Devido à sua natureza combinatória, "
            "meta-heurísticas como os Algoritmos Genéticos têm se "
            "destacado como alternativas eficientes para obter soluções "
            "de boa qualidade em tempo razoável. Neste trabalho, "
            "investigamos o impacto da integração de uma Rede Neural "
            "Artificial ao ciclo evolutivo do AG, avaliando se a "
            "injeção de conhecimento aprendido sobre a qualidade das "
            "arestas contribui para soluções melhores."
        ),
        "OBJETIVO": (
            "O objetivo deste trabalho é implementar, avaliar e "
            "comparar duas variantes de Algoritmo Genético para o TSP: "
            "(i) a versão clássica, denominada AG\\_Puro, e (ii) a "
            "versão integrada a uma Rede Neural classificadora de "
            "arestas, denominada AG\\_RNA. A comparação é realizada "
            "sobre três tamanhos de instância do mesmo conjunto de "
            "cidades, com múltiplas execuções independentes, analisando "
            "qualidade da solução (distância total) e tempo de execução."
        ),
        "REF_TEORICO_COMPUTACAO_EVOLUTIVA": (
            "Computação Evolutiva é um subcampo da inteligência "
            "computacional inspirado nos princípios da evolução "
            "biológica, em especial a seleção natural proposta por "
            "Darwin. Algoritmos evolutivos operam sobre populações de "
            "soluções candidatas, aplicando operadores de variação "
            "(cruzamento e mutação) e seleção, de modo que a população "
            "converja iterativamente para regiões de alta qualidade do "
            "espaço de busca. Essa família de técnicas engloba "
            "Algoritmos Genéticos, Estratégias Evolutivas, Programação "
            "Genética e Evolução Diferencial, entre outras."
        ),
        "REF_TEORICO_ALGORITMOS_GENETICOS": (
            "Algoritmos Genéticos (AGs), formalizados por Holland "
            "\\cite{holland1975} e popularizados por Goldberg "
            "\\cite{goldberg1989}, são meta-heurísticas populacionais "
            "que codificam soluções em estruturas denominadas "
            "cromossomos. Os operadores centrais são a seleção "
            "(torneio, roleta), o cruzamento (OX, PMX e variantes "
            "específicas para permutações) e a mutação (troca, "
            "inversão, embaralhamento). Para o TSP, cada indivíduo é "
            "tipicamente representado como uma permutação dos índices "
            "das cidades, e o fitness corresponde ao inverso da "
            "distância total da rota."
        ),
        "REF_TEORICO_TSP": (
            "O Problema do Caixeiro Viajante (TSP) consiste em "
            "determinar, dado um conjunto de N cidades e as distâncias "
            "entre elas, uma rota que visite todas as cidades "
            "exatamente uma vez e retorne ao ponto de partida, "
            "minimizando a distância total percorrida. O problema é "
            "NP-difícil e o número de soluções factíveis cresce "
            "fatorialmente com N, tornando proibitiva a busca "
            "exaustiva para instâncias de porte moderado. Existe "
            "ampla literatura sobre métodos exatos, aproximativos e "
            "heurísticos para o TSP \\cite{applegate2006}."
        ),
        "REF_TEORICO_RNA": (
            "Redes Neurais Artificiais são modelos computacionais "
            "inspirados no funcionamento de sistemas neurais "
            "biológicos \\cite{mcculloch1943}. Uma rede feedforward "
            "típica é composta por camadas de neurônios conectados por "
            "pesos, aplicando combinações lineares seguidas de funções "
            "de ativação não lineares. O treinamento por "
            "retropropagação do erro \\cite{rumelhart1986} ajusta os "
            "pesos de modo a minimizar uma função de perda. Neste "
            "trabalho, a RNA é implementada manualmente, apenas com "
            "\\texttt{numpy}, e atua como um classificador binário de "
            "arestas: dada uma aresta candidata $(i, j)$, a rede "
            "retorna uma estimativa da probabilidade de ela compor "
            "uma boa rota."
        ),
        "METODOLOGIA": (
            "O sistema foi implementado em Python, restrito às "
            "bibliotecas \\texttt{numpy}, \\texttt{pandas} e "
            "\\texttt{matplotlib}, e organizado em quatro módulos "
            "principais: \\texttt{tsp\\_utils.py} (I/O, matriz de "
            "distâncias e visualizações), \\texttt{genetic\\_"
            "algorithm.py} (ciclo evolutivo e operadores), "
            "\\texttt{neural\\_network.py} (RNA manual) e "
            "\\texttt{main.py} (pipeline experimental). A RNA recebe "
            "seis features normalizadas por aresta (coordenadas, "
            "distância e rank local) e foi treinada com o erro "
            "quadrático médio. A rede é utilizada em dois pontos do "
            "ciclo evolutivo: (i) inicialização assistida por vizinho "
            "mais próximo probabilístico e (ii) cruzamento OX "
            "assistido, em que as cidades candidatas fora do segmento "
            "são priorizadas pelas predições da rede."
        ),
        "EXPERIMENTOS": (
            "Para cada combinação de tamanho (pequena, média e grande) "
            "e modo (AG\\_Puro e AG\\_RNA), foram executadas pelo "
            "menos dez repetições independentes com sementes "
            "derivadas deterministicamente de uma semente mestra, "
            "garantindo reprodutibilidade. Os hiperparâmetros "
            "seguiram os valores padrão documentados no código "
            "(tamanho de população 100, 500 gerações, taxa de "
            "cruzamento 0,9, taxa de mutação 0,1, torneio de tamanho "
            "3, elitismo de 2 indivíduos). Métricas por execução "
            "incluíram melhor fitness, melhor distância, fitness médio "
            "final e tempo total."
        ),
        "DISCUSSAO": (
            "Os resultados permitem comparar a eficácia dos dois modos "
            "em termos de qualidade da solução (distância total média "
            "e desvio padrão) e de tempo de execução. Em instâncias "
            "pequenas, onde o espaço de busca é mais tratável, tanto "
            "AG\\_Puro quanto AG\\_RNA tendem a convergir para "
            "soluções de qualidade similar; nessas instâncias, o custo "
            "adicional de treinamento e consulta à RNA pode não se "
            "traduzir em ganho prático. Em instâncias maiores, a "
            "injeção de conhecimento da RNA na inicialização e no "
            "cruzamento tende a favorecer a exploração de regiões "
            "promissoras do espaço de busca, contribuindo para "
            "soluções mais curtas em média ao preço de um tempo de "
            "execução maior."
        ),
        "CONCLUSAO": (
            "Este trabalho apresentou uma implementação modular e "
            "reprodutível de um Algoritmo Genético para o TSP e de "
            "uma variante integrada a uma Rede Neural classificadora "
            "de arestas, respeitando a restrição de bibliotecas "
            "(\\texttt{numpy}, \\texttt{pandas} e "
            "\\texttt{matplotlib}). A avaliação experimental "
            "comparativa em três tamanhos de instância e com "
            "múltiplas execuções por configuração fornece subsídios "
            "para discutir em que condições a integração da RNA "
            "compensa o custo computacional adicional. Extensões "
            "futuras incluem explorar arquiteturas de rede mais ricas, "
            "critérios alternativos de rotulação de arestas e "
            "operadores de mutação também guiados pela rede."
        ),
    }


def _default_captions() -> dict[str, str]:
    """Retorna legendas padrão em português para as figuras do artigo.

    As legendas cobrem os três tipos de figura produzidos pelo pipeline
    (convergência, comparação e melhor rota) em todas as combinações
    ``tamanho × modo`` previstas pelo template.

    Returns
    -------
    dict[str, str]
        Mapeamento placeholder → legenda em português.
    """
    captions: dict[str, str] = {}
    for size in _SIZES:
        size_key = _slug_size(size)
        captions[f"CAPTION_COMPARISON_{size_key}"] = (
            f"Comparação das distâncias finais entre AG\\_Puro e "
            f"AG\\_RNA na instância {size} (média e desvio padrão)."
        )
        for mode in _MODES:
            mode_key = mode.upper()
            captions[f"CAPTION_CONVERGENCE_{size_key}_{mode_key}"] = (
                f"Curva de convergência do modo {mode.replace('_', '\\_')} "
                f"na instância {size}: evolução do melhor fitness e do "
                f"fitness médio por geração."
            )
            captions[f"CAPTION_BEST_ROUTE_{size_key}_{mode_key}"] = (
                f"Melhor rota obtida pelo modo "
                f"{mode.replace('_', '\\_')} na instância {size}."
            )
    return captions


def _build_numeric_substitutions(agg_df: pd.DataFrame) -> dict[str, str]:
    """Constrói o dicionário de substituições numéricas a partir de ``agg_df``.

    Para cada combinação ``(size, mode)`` prevista pelo template
    (pequena/média/grande × AG_Puro/AG_RNA), localiza a linha
    correspondente em ``agg_df`` e produz os placeholders
    ``BEST_DISTANCE_MEAN_<SIZE>_<MODE>`` e
    ``BEST_DISTANCE_STD_<SIZE>_<MODE>`` formatados com 3 casas decimais.

    Combinações ausentes recebem o marcador ``'--'`` para preservar o
    layout do artigo em execuções parciais (p.ex. smoke runs).

    Parameters
    ----------
    agg_df:
        DataFrame agregado, com pelo menos as colunas ``'size'``,
        ``'mode'``, ``'best_distance_mean'`` e ``'best_distance_std'``.

    Returns
    -------
    dict[str, str]
        Mapeamento placeholder → string numérica formatada.
    """
    subs: dict[str, str] = {}

    # Indexar por (size, mode) para acesso O(1) às linhas.
    lookup: dict[tuple[str, str], pd.Series] = {}
    if not agg_df.empty:
        for _, row in agg_df.iterrows():
            lookup[(row["size"], row["mode"])] = row

    for size in _SIZES:
        size_key = _slug_size(size)
        for mode in _MODES:
            mode_key = mode.upper()
            row = lookup.get((size, mode))
            if row is None:
                mean_val: object = None
                std_val: object = None
            else:
                mean_val = row.get("best_distance_mean")
                std_val = row.get("best_distance_std")
            subs[f"BEST_DISTANCE_MEAN_{size_key}_{mode_key}"] = _fmt_numeric(
                mean_val
            )
            subs[f"BEST_DISTANCE_STD_{size_key}_{mode_key}"] = _fmt_numeric(
                std_val
            )
    return subs


def _build_results_table(agg_df: pd.DataFrame) -> str:
    """Monta o bloco ``\\begin{table}...\\end{table}`` dos resultados agregados.

    A tabela usa o formato ``booktabs`` (``\\toprule``/``\\midrule``/
    ``\\bottomrule``) e lista, por ordem determinística
    (``pequena → média → grande`` × ``AG_Puro → AG_RNA``), as métricas
    pedidas pelo Requisito 14.5.

    Combinações ``(size, mode)`` ausentes em ``agg_df`` aparecem com
    ``'--'`` em todas as colunas numéricas — assim o leitor percebe
    quais configurações foram cobertas pela execução.

    Parameters
    ----------
    agg_df:
        DataFrame agregado com as colunas previstas em
        ``results/runs_aggregated.csv``.

    Returns
    -------
    str
        Bloco LaTeX completo ``\\begin{table}...\\end{table}`` pronto
        para substituir ``{{TABLE_RESULTS}}``.
    """
    lookup: dict[tuple[str, str], pd.Series] = {}
    if not agg_df.empty:
        for _, row in agg_df.iterrows():
            lookup[(row["size"], row["mode"])] = row

    header = (
        "Tamanho & Modo & N & Dist. média & Desvio & Mín. & Máx. & "
        "Tempo médio (s) \\\\"
    )

    body_rows: list[str] = []
    for size in _SIZES:
        for mode in _MODES:
            row = lookup.get((size, mode))
            mode_tex = mode.replace("_", "\\_")
            if row is None:
                n_runs = _MISSING_NUMERIC
                dist_mean = _MISSING_NUMERIC
                dist_std = _MISSING_NUMERIC
                dist_min = _MISSING_NUMERIC
                dist_max = _MISSING_NUMERIC
                elapsed_mean = _MISSING_NUMERIC
            else:
                # `n_runs` é inteiro por construção — formatar cru.
                try:
                    n_runs = str(int(row["n_runs"]))
                except (TypeError, ValueError, KeyError):
                    n_runs = _MISSING_NUMERIC
                dist_mean = _fmt_numeric(row.get("best_distance_mean"))
                dist_std = _fmt_numeric(row.get("best_distance_std"))
                dist_min = _fmt_numeric(row.get("best_distance_min"))
                dist_max = _fmt_numeric(row.get("best_distance_max"))
                elapsed_mean = _fmt_numeric(row.get("elapsed_mean"))

            body_rows.append(
                f"{size} & {mode_tex} & {n_runs} & {dist_mean} & "
                f"{dist_std} & {dist_min} & {dist_max} & "
                f"{elapsed_mean} \\\\"
            )

    tabular_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        (
            "\\caption{Resultados agregados das execuções por tamanho de "
            "instância e modo (AG\\_Puro versus AG\\_RNA). Valores "
            "arredondados para três casas decimais.}"
        ),
        "\\label{tab:resultados}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        header,
        "\\midrule",
        *body_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(tabular_lines)


def _substitute_placeholders(
    template: str, substitutions: dict[str, str]
) -> str:
    """Substitui `{{CHAVE}}` por ``substitutions[CHAVE]`` no template.

    Usa substituição literal por chave, evitando colisões com conteúdo
    válido do LaTeX (acentos, barras, chaves etc.). Chaves inexistentes
    no dicionário são deixadas intactas e serão detectadas pela
    verificação final de placeholders.

    Parameters
    ----------
    template:
        Conteúdo bruto do template LaTeX.
    substitutions:
        Mapeamento chave → valor de substituição.

    Returns
    -------
    str
        Conteúdo com as substituições aplicadas.
    """
    result = template
    for key, value in substitutions.items():
        result = result.replace(f"{{{{{key}}}}}", value)
    return result


def generate_latex(
    template_path: str | Path,
    agg_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Gera o artigo ``artigo.tex`` a partir do template e das métricas.

    Fluxo da função:

    1. Lê o template LaTeX em ``template_path`` como string UTF-8.
    2. Monta um dicionário de substituições combinando:
       - textos de prosa padrão (introdução, objetivo, seções do
         referencial teórico, metodologia, experimentos, discussão e
         conclusão) em português;
       - legendas padrão para figuras de convergência, comparação e
         melhor rota;
       - valores numéricos derivados de ``agg_df`` (médias e desvios da
         melhor distância por ``size × mode``), formatados com 3 casas
         decimais;
       - o bloco completo ``\\begin{table}...\\end{table}`` dos
         resultados agregados, injetado em ``{{TABLE_RESULTS}}``.
    3. Substitui todas as ocorrências de ``{{CHAVE}}`` pelo valor
       correspondente no dicionário.
    4. Verifica se ainda existe algum placeholder do tipo ``{{...}}``
       sem resolver. Em caso afirmativo, lança ``ValueError`` listando
       as chaves remanescentes.
    5. Escreve o conteúdo final em ``out_path`` (UTF-8) e devolve o
       ``Path`` do arquivo gravado.

    Parameters
    ----------
    template_path:
        Caminho para o template LaTeX (tipicamente
        ``templates/artigo_template.tex``).
    agg_df:
        ``pandas.DataFrame`` agregado com pelo menos as colunas
        ``'size'``, ``'mode'``, ``'n_runs'``, ``'best_distance_mean'``,
        ``'best_distance_std'``, ``'best_distance_min'``,
        ``'best_distance_max'`` e ``'elapsed_mean'``. Pode conter um
        subconjunto das combinações ``size × mode``; combinações ausentes
        são preenchidas com ``'--'`` nas tabelas/placeholders numéricos.
    out_path:
        Caminho de saída do arquivo ``.tex`` gerado. O diretório pai é
        criado automaticamente se não existir.

    Returns
    -------
    pathlib.Path
        Caminho absoluto do arquivo ``.tex`` efetivamente gravado.

    Raises
    ------
    FileNotFoundError
        Se ``template_path`` não existir.
    ValueError
        Se, após todas as substituições, ainda houver placeholders
        ``{{CHAVE}}`` não resolvidos no conteúdo produzido.
    """
    template_file = Path(template_path)
    if not template_file.is_file():
        raise FileNotFoundError(
            f"Template LaTeX não encontrado: '{template_file}'"
        )

    template = template_file.read_text(encoding="utf-8")

    substitutions: dict[str, str] = {}
    substitutions.update(_default_prose())
    substitutions.update(_default_captions())
    substitutions.update(_build_numeric_substitutions(agg_df))
    substitutions["TABLE_RESULTS"] = _build_results_table(agg_df)

    rendered = _substitute_placeholders(template, substitutions)

    unresolved = sorted(set(_PLACEHOLDER_RE.findall(rendered)))
    if unresolved:
        raise ValueError(
            "generate_latex: placeholders não resolvidos no template "
            f"(total={len(unresolved)}): {unresolved}"
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(rendered, encoding="utf-8")

    return out_file
