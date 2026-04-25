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

__all__: list[str] = []
