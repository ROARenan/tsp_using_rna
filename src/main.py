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

__all__: list[str] = []
