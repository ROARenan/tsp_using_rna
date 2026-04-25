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

__all__: list[str] = []
