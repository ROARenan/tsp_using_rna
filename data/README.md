# Dataset

Este diretório contém o conjunto de dados utilizado pelo pipeline
experimental. O arquivo principal é `tsp_dataset.csv`, que **não é
versionado no Git** por exceder o limite de 100 MB imposto pelo GitHub
(aproximadamente 216 MB).

## Formato esperado

Cada linha do CSV representa uma instância completa do TSP, com as
seguintes colunas:

```
instance_id, num_cities, city_coordinates, distance_matrix, best_route, total_distance
```

- `instance_id`: identificador único da instância.
- `num_cities`: número `N` de cidades.
- `city_coordinates`: lista de `N` pares `[x, y]` das coordenadas
  euclidianas, serializada como string.
- `distance_matrix`: matriz `N x N` de distâncias entre pares de
  cidades, serializada como string.
- `best_route`: rota de referência (quando disponível).
- `total_distance`: distância total da `best_route`.

Formatos alternativos canônicos `(id, x, y)` também são aceitos pelo
loader em `src/tsp_utils.py::load_dataset`.

## Como obter

O arquivo original foi produzido para o trabalho prático da disciplina
de Computação Evolutiva e Conexionista (UFABC, 2026). Para reproduzir
os experimentos:

1. Obtenha o arquivo `tsp_dataset.csv` diretamente com os autores do
   projeto ou a partir do Moodle da disciplina.
2. Coloque-o em `data/tsp_dataset.csv` na raiz do repositório.
3. Execute o pipeline:

   ```bash
   python src/main.py --sizes pequena média grande --modes AG_Puro AG_RNA --runs 10 --seed 42
   ```

O loader aceita também datasets alternativos no formato canônico
`(id, x, y)` — basta substituir o arquivo mantendo o mesmo caminho.
