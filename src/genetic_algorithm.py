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

__all__: list[str] = []
