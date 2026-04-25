# TSP com AG + RNA — Computação Evolutiva e Conexionista (UFABC)

Trabalho acadêmico da disciplina de **Computação Evolutiva e Conexionista**
(UFABC) cujo objetivo é resolver o **Problema do Caixeiro Viajante** (TSP -
*Traveling Salesman Problem*) utilizando um **Algoritmo Genético** (AG)
integrado a uma **Rede Neural Artificial** (RNA) classificadora de arestas,
implementado exclusivamente em Python.

## Restrição de bibliotecas

Este projeto utiliza **apenas** `numpy`, `pandas`, `matplotlib` e a
biblioteca padrão do Python. A Rede Neural é implementada manualmente, sem
nenhuma biblioteca de aprendizado de máquina (sem `sklearn`, `tensorflow`,
`pytorch`, `keras`, etc.).

## Instalação das dependências

Crie um ambiente virtual (recomendado) e instale as dependências com
versões fixadas:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## Execução do pipeline experimental

A orquestração dos experimentos é feita pelo módulo `src/main.py`, que
expõe a seguinte CLI:

```bash
python src/main.py \
    --sizes pequena média grande \
    --modes AG_Puro AG_RNA \
    --runs 10 \
    --seed 42 \
    --out-dir results \
    --fig-dir figures \
    --generate-report
```

Argumentos disponíveis:

- `--sizes`: tamanhos das instâncias a executar (`pequena`=20 cidades,
  `média`=50 cidades, `grande`=dataset completo).
- `--modes`: modos de execução (`AG_Puro` sem RNA, `AG_RNA` com RNA).
- `--runs`: número de execuções independentes por configuração
  (padrão: 10, mínimo recomendado para relevância estatística).
- `--seed`: semente aleatória global para reprodutibilidade.
- `--out-dir`: diretório de saída para CSVs de métricas
  (padrão: `results/`).
- `--fig-dir`: diretório de saída para figuras PNG
  (padrão: `figures/`).
- `--generate-report`: quando presente, gera o artigo LaTeX em
  `artigo.tex` a partir do template em `templates/artigo_template.tex`.

## Estrutura do projeto

```
.
├── data/
│   └── tsp_dataset.csv              # dataset de cidades (id, x, y)
├── src/
│   ├── tsp_utils.py                 # I/O, matriz de distâncias, visualização
│   ├── genetic_algorithm.py         # núcleo do AG
│   ├── neural_network.py            # RNA classificadora de arestas
│   ├── main.py                      # orquestração do pipeline experimental
│   └── report_generator.py          # geração do artigo LaTeX
├── tests/                           # testes unitários e de propriedade
├── templates/
│   └── artigo_template.tex          # template LaTeX com placeholders
├── results/                         # CSVs de métricas (agregadas e por execução)
│   └── history/                     # histórico por geração de cada execução
├── figures/                         # gráficos PNG (convergência, comparação, rota)
├── artigo_sample.tex                # artigo de referência (disciplina)
├── requirements.txt
└── README.md
```

## Reprodutibilidade

Fornecendo a mesma semente (`--seed`), o mesmo dataset e os mesmos
hiperparâmetros, o sistema produz resultados numericamente idênticos em
execuções distintas. As versões das bibliotecas e a semente utilizada são
registradas ao final de cada execução em `results/run_metadata.txt`.
