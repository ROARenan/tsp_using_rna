# Documento de Requisitos

## Introdução

Este documento especifica os requisitos para o projeto acadêmico da disciplina de Computação Evolutiva (UFABC), cujo objetivo é resolver o Problema do Caixeiro Viajante (TSP - *Traveling Salesman Problem*) utilizando um Algoritmo Genético (AG) integrado a uma Rede Neural Artificial (RNA) de classificação. O sistema deve ser implementado exclusivamente em Python, utilizando apenas as bibliotecas `numpy`, `pandas` e `matplotlib`. A Rede Neural deve ser implementada manualmente (sem uso de bibliotecas de ML) e deve contribuir de forma efetiva para o processo evolutivo. Como entregável final, o projeto deve produzir código-fonte modular, gráficos de análise e um artigo científico em LaTeX seguindo o modelo `artigo_sample.tex`.

## Glossário

- **TSP** (*Traveling Salesman Problem*): Problema combinatório NP-difícil que consiste em encontrar a rota de menor custo que visita todas as cidades exatamente uma vez e retorna à cidade de origem.
- **AG** (Algoritmo Genético): Meta-heurística bioinspirada baseada em seleção natural, composta por representação, função de fitness, seleção, cruzamento, mutação e substituição.
- **RNA** (Rede Neural Artificial): Modelo computacional inspirado em redes neurais biológicas, implementado manualmente com `numpy` no contexto deste trabalho.
- **Indivíduo**: Uma solução candidata do TSP, representada como uma permutação das cidades.
- **Genótipo**: Vetor de inteiros de tamanho N representando a ordem de visita das cidades (permutação).
- **Fenótipo**: Rota 2D fechada no plano cartesiano correspondente ao genótipo.
- **Fitness**: Valor numérico que mede a qualidade de um indivíduo. Neste trabalho definido como `fitness = 1 / distancia_total`.
- **Distância Total**: Soma das distâncias euclidianas entre cidades consecutivas da rota, incluindo o retorno à cidade inicial.
- **População**: Conjunto de indivíduos em uma determinada geração.
- **Geração**: Iteração do ciclo evolutivo do AG.
- **OX** (*Order Crossover*): Operador de cruzamento específico para permutações que preserva a ordem relativa das cidades.
- **PMX** (*Partially Mapped Crossover*): Operador de cruzamento específico para permutações baseado em mapeamento parcial.
- **Elitismo**: Política de substituição que preserva os melhores indivíduos entre gerações.
- **AG_Puro**: Variante do algoritmo genético que não utiliza a Rede Neural.
- **AG_RNA**: Variante do algoritmo genético integrada à Rede Neural classificadora.
- **Matriz de Distâncias**: Matriz N×N que armazena a distância euclidiana entre todos os pares de cidades.
- **Instância**: Um conjunto específico de cidades com tamanho determinado (pequena, média ou grande).
- **Dataset_TSP**: Arquivo CSV localizado em `data/tsp_dataset.csv` contendo colunas de identificador da cidade, coordenada X e coordenada Y.
- **Pipeline_Experimental**: Conjunto de execuções repetidas do AG para coleta de métricas estatisticamente relevantes.
- **Sistema**: O software completo composto pelos módulos `tsp_utils.py`, `genetic_algorithm.py`, `neural_network.py` e `main.py`.
- **Artigo_LaTeX**: Documento final em formato `.tex` descrevendo o trabalho, seguindo a estrutura de `artigo_sample.tex`.

## Requisitos

### Requisito 1: Carregamento e Preparação dos Dados do TSP

**User Story:** Como pesquisador, quero carregar o dataset de cidades a partir de um arquivo CSV e gerar a matriz de distâncias, para que o AG possa operar sobre instâncias de diferentes tamanhos.

#### Critérios de Aceitação

1. WHEN o caminho para o arquivo `data/tsp_dataset.csv` é fornecido, THE Sistema SHALL carregar os dados em um `pandas.DataFrame` contendo as colunas de identificador da cidade, coordenada X e coordenada Y.
2. IF o arquivo CSV não existir ou não puder ser lido, THEN THE Sistema SHALL lançar uma exceção com mensagem descritiva indicando o caminho inválido.
3. IF o CSV não contiver exatamente as colunas de identificador, coordenada X e coordenada Y em formato numérico, THEN THE Sistema SHALL lançar uma exceção descritiva indicando a coluna ausente ou malformada.
4. WHEN o parâmetro de tamanho da instância é fornecido como "pequena", "média" ou "grande", THE Sistema SHALL retornar um subconjunto determinístico de cidades com tamanhos fixos (pequena = 20 cidades, média = 50 cidades, grande = todas as cidades do dataset).
5. WHEN a lista de cidades carregada contém N cidades, THE Sistema SHALL construir uma matriz de distâncias euclidianas de dimensão N×N.
6. THE Matriz_de_Distâncias SHALL ser simétrica: para quaisquer índices i e j válidos, o valor na posição (i,j) SHALL ser igual ao valor na posição (j,i).
7. THE Matriz_de_Distâncias SHALL ter diagonal principal igual a zero para todas as posições (i,i).
8. WHEN uma semente aleatória (seed) é fornecida ao carregamento de uma instância, THE Sistema SHALL produzir a mesma seleção de cidades em execuções distintas.

### Requisito 2: Representação de Indivíduos e Cálculo de Fitness

**User Story:** Como desenvolvedor do AG, quero representar soluções do TSP como permutações de cidades e calcular sua aptidão de forma consistente, para que o processo evolutivo seja matematicamente correto.

#### Critérios de Aceitação

1. THE Sistema SHALL representar cada indivíduo como um vetor `numpy` de inteiros de tamanho N contendo uma permutação dos índices das cidades de 0 a N-1.
2. FOR ALL indivíduos gerados pelo Sistema, o genótipo SHALL conter cada índice de cidade exatamente uma vez (propriedade de permutação válida).
3. WHEN um indivíduo é fornecido para avaliação, THE Sistema SHALL calcular a distância total como a soma das distâncias euclidianas entre cidades consecutivas mais a distância de retorno da última cidade à primeira.
4. WHEN um indivíduo é fornecido para avaliação, THE Sistema SHALL calcular o fitness como `1 / distancia_total`.
5. IF a distância total de um indivíduo é igual a zero, THEN THE Sistema SHALL retornar um fitness tratado (por exemplo, `+inf` ou valor máximo representável) sem lançar erro de divisão por zero.
6. FOR ALL permutações equivalentes por rotação cíclica (mesma rota começando em cidade diferente), THE Sistema SHALL calcular a mesma distância total (propriedade de invariância rotacional).
7. FOR ALL permutações equivalentes por reflexão (mesma rota percorrida em sentido inverso), THE Sistema SHALL calcular a mesma distância total (propriedade de invariância por reflexão).

### Requisito 3: Inicialização da População

**User Story:** Como desenvolvedor do AG, quero inicializar uma população diversificada de soluções candidatas, para que o AG explore adequadamente o espaço de busca desde a primeira geração.

#### Critérios de Aceitação

1. WHEN o tamanho da população P e o número de cidades N são fornecidos, THE Sistema SHALL gerar uma população com exatamente P indivíduos.
2. FOR ALL indivíduos da população inicial, o genótipo SHALL ser uma permutação válida dos N índices de cidades.
3. WHEN uma semente aleatória é fornecida, THE Sistema SHALL gerar a mesma população inicial em execuções distintas (reprodutibilidade).
4. WHERE a estratégia de inicialização assistida por RNA está habilitada, THE Sistema SHALL utilizar as predições da Rede Neural para influenciar a escolha de cidades vizinhas em pelo menos uma fração configurável da população inicial.

### Requisito 4: Operador de Seleção

**User Story:** Como desenvolvedor do AG, quero selecionar indivíduos para reprodução com base em sua aptidão, para que indivíduos mais aptos tenham maior probabilidade de gerar descendentes.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar o operador de seleção por torneio com tamanho de torneio K configurável.
2. WHEN a seleção por torneio é executada com tamanho K, THE Sistema SHALL escolher K indivíduos aleatórios da população e retornar o de maior fitness.
3. THE Sistema SHALL implementar o operador de seleção por roleta proporcional ao fitness como alternativa configurável.
4. WHEN a seleção por roleta é executada, THE Sistema SHALL atribuir a cada indivíduo uma probabilidade de seleção proporcional à razão entre seu fitness e a soma dos fitness da população.
5. FOR ALL execuções do operador de seleção, o indivíduo retornado SHALL pertencer à população de entrada.

### Requisito 5: Operador de Cruzamento para Permutações

**User Story:** Como desenvolvedor do AG, quero combinar o material genético de dois pais para gerar descendentes válidos, para que a busca evolutiva preserve a estrutura de permutação do TSP.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar o operador de cruzamento OX (*Order Crossover*) para indivíduos representados como permutações.
2. THE Sistema SHALL implementar o operador de cruzamento PMX (*Partially Mapped Crossover*) como alternativa configurável.
3. FOR ALL filhos produzidos pelos operadores de cruzamento OX ou PMX, o genótipo resultante SHALL ser uma permutação válida dos N índices de cidades (sem repetições ou omissões).
4. WHEN o cruzamento é aplicado a dois pais idênticos, THE Sistema SHALL produzir filhos idênticos aos pais.
5. WHEN dois pais distintos são fornecidos, THE Sistema SHALL produzir dois filhos cujos genes herdem material genético dos dois pais.
6. WHERE o cruzamento assistido por RNA está habilitado, THE Sistema SHALL utilizar as predições da Rede Neural para priorizar arestas classificadas como "boas conexões" durante a composição dos filhos.

### Requisito 6: Operador de Mutação para Permutações

**User Story:** Como desenvolvedor do AG, quero introduzir variabilidade genética na população, para que o AG escape de ótimos locais e explore o espaço de busca.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar o operador de mutação por troca (*swap*), que escolhe duas posições aleatórias e permuta seus valores.
2. THE Sistema SHALL implementar o operador de mutação por inversão (*inversion*), que inverte a ordem dos genes em um intervalo aleatório do indivíduo.
3. THE Sistema SHALL implementar o operador de mutação por embaralhamento (*scramble*), que embaralha os genes em um intervalo aleatório do indivíduo.
4. FOR ALL indivíduos resultantes da aplicação de qualquer operador de mutação, o genótipo SHALL permanecer uma permutação válida dos N índices de cidades.
5. WHEN a taxa de mutação é 0.0, THE Sistema SHALL retornar o indivíduo sem alterações.
6. WHEN a taxa de mutação é 1.0, THE Sistema SHALL aplicar a mutação a todos os indivíduos submetidos ao operador.
7. WHERE a mutação assistida por RNA está habilitada, THE Sistema SHALL utilizar as predições da Rede Neural para direcionar a escolha de posições a serem mutadas.

### Requisito 7: Política de Substituição e Ciclo Evolutivo

**User Story:** Como desenvolvedor do AG, quero executar o ciclo evolutivo completo com uma política de substituição clara, para que o AG progrida consistentemente em direção a soluções de melhor qualidade.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar a política de substituição com elitismo, preservando os E melhores indivíduos da geração anterior (E configurável).
2. THE Sistema SHALL implementar a política de substituição geracional como alternativa configurável, onde a nova geração substitui integralmente a anterior.
3. WHEN o número máximo de gerações G é atingido, THE Sistema SHALL encerrar a execução e retornar o melhor indivíduo encontrado em todas as gerações.
4. FOR ALL gerações, o melhor fitness da geração atual SHALL ser maior ou igual ao melhor fitness da geração anterior quando o elitismo está habilitado (propriedade de monotonicidade do elitismo).
5. FOR ALL gerações, THE Sistema SHALL registrar o melhor fitness e o fitness médio da população.
6. THE Sistema SHALL retornar como saída o melhor indivíduo, seu fitness, o histórico por geração de melhor fitness e fitness médio, e o tempo total de execução.

### Requisito 8: Implementação da Rede Neural Artificial

**User Story:** Como pesquisador, quero implementar uma Rede Neural de classificação manualmente, para que eu domine os fundamentos matemáticos e atenda à restrição de uso exclusivo de `numpy`, `pandas` e `matplotlib`.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar uma Rede Neural utilizando apenas `numpy` para operações matriciais (sem `sklearn`, `tensorflow`, `pytorch`, `keras` ou equivalentes).
2. THE Rede_Neural SHALL possuir uma camada de entrada, pelo menos uma camada de saída, e utilizar uma função de ativação não linear (por exemplo, *sigmoid*).
3. THE Rede_Neural SHALL implementar a propagação direta (*forward pass*) como produto matricial seguido pela aplicação elemento a elemento da função de ativação.
4. THE Rede_Neural SHALL implementar o treinamento por gradiente descendente com taxa de aprendizado configurável e número de épocas configurável.
5. WHEN um dataset de treinamento com vetores de entrada e rótulos é fornecido, THE Rede_Neural SHALL ajustar seus pesos para minimizar uma função de perda explicitamente definida (por exemplo, MSE).
6. WHEN a Rede_Neural recebe um vetor de entrada após o treinamento, THE Rede_Neural SHALL retornar uma predição determinística no formato definido pela tarefa de classificação.
7. WHEN uma semente aleatória é fornecida para a inicialização dos pesos, THE Rede_Neural SHALL produzir os mesmos pesos iniciais em execuções distintas (reprodutibilidade).
8. FOR ALL operações de treinamento da Rede_Neural, o valor da perda média ao longo das épocas SHALL apresentar tendência decrescente em pelo menos 80% das épocas quando aplicada a um dataset linearmente separável de teste (propriedade de convergência).

### Requisito 9: Integração da Rede Neural ao Processo Evolutivo

**User Story:** Como pesquisador, quero integrar a Rede Neural ao Algoritmo Genético de forma significativa, para que a RNA contribua substancialmente para a qualidade das soluções e não apenas de forma decorativa.

#### Critérios de Aceitação

1. THE Sistema SHALL implementar pelo menos uma das seguintes formas de integração da RNA ao AG: (a) classificação de pares de cidades como "boa conexão" ou "má conexão"; (b) predição da probabilidade de uma cidade ser a próxima na rota dado um contexto; (c) ajuste do fitness com bônus/penalidades baseados em predições.
2. THE Sistema SHALL gerar o dataset de treinamento da RNA a partir de soluções do TSP (por exemplo, rotas de boa qualidade obtidas por heurísticas construtivas como vizinho mais próximo, ou a partir de execuções iniciais do AG).
3. THE Dataset_de_Treinamento da RNA SHALL conter rótulos explicitamente definidos (por exemplo, "boa aresta" vs "má aresta" com critério documentado).
4. WHEN a integração AG_RNA é executada, THE Sistema SHALL utilizar as predições da RNA em pelo menos um dos operadores do AG (inicialização, seleção, cruzamento, mutação ou avaliação) durante todo o ciclo evolutivo.
5. WHERE o ajuste de fitness com RNA está habilitado, THE Sistema SHALL calcular o fitness ajustado como uma combinação explícita e reprodutível entre o fitness base `1/distancia_total` e o sinal fornecido pela RNA.
6. FOR ALL indivíduos avaliados pelo AG_RNA, a permutação resultante SHALL continuar válida (todas as cidades visitadas exatamente uma vez).
7. THE Sistema SHALL permitir configurar a execução no modo AG_Puro (sem RNA) e no modo AG_RNA (com RNA) por meio de um parâmetro de configuração.

### Requisito 10: Organização Modular do Código

**User Story:** Como avaliador do trabalho, quero que o código seja organizado em módulos com responsabilidades bem definidas, para facilitar a leitura, manutenção e verificação dos critérios de avaliação.

#### Critérios de Aceitação

1. THE Sistema SHALL ser organizado em pelo menos os módulos: `tsp_utils.py`, `genetic_algorithm.py`, `neural_network.py` e `main.py`.
2. THE módulo `tsp_utils.py` SHALL conter as funções de carregamento do dataset, seleção de instâncias, construção da matriz de distâncias, cálculo de distância de rota e visualização de rotas.
3. THE módulo `genetic_algorithm.py` SHALL conter a implementação do AG, incluindo inicialização, seleção, cruzamento, mutação, substituição e ciclo evolutivo.
4. THE módulo `neural_network.py` SHALL conter a implementação da Rede Neural (arquitetura, forward, treinamento e predição).
5. THE módulo `main.py` SHALL orquestrar a execução dos experimentos e produzir os artefatos de saída (métricas e gráficos).
6. THE Sistema SHALL utilizar apenas as bibliotecas `numpy`, `pandas`, `matplotlib` e módulos da biblioteca padrão do Python (por exemplo, `random`, `time`, `os`, `argparse`).
7. IF qualquer módulo importar uma biblioteca fora do conjunto permitido, THEN THE validação SHALL falhar (violação da restrição de bibliotecas).

### Requisito 11: Pipeline Experimental e Coleta de Métricas

**User Story:** Como pesquisador, quero executar múltiplas simulações e coletar métricas de forma sistemática, para garantir relevância estatística e permitir comparações objetivas entre AG_Puro e AG_RNA.

#### Critérios de Aceitação

1. WHEN o pipeline experimental é executado, THE Sistema SHALL realizar no mínimo 10 execuções independentes para cada configuração (AG_Puro e AG_RNA) em cada tamanho de instância (pequena, média e grande).
2. FOR ALL execuções, THE Sistema SHALL registrar o histórico por geração do melhor fitness e do fitness médio.
3. FOR ALL execuções, THE Sistema SHALL registrar o tempo de execução em segundos.
4. WHEN o pipeline experimental é concluído, THE Sistema SHALL calcular, para cada configuração, as seguintes estatísticas sobre as execuções: média, desvio padrão, melhor e pior valor do fitness final e da distância total final.
5. WHEN o pipeline experimental é concluído, THE Sistema SHALL calcular o tempo médio de execução por configuração.
6. THE Sistema SHALL salvar os resultados agregados em arquivo(s) estruturado(s) (por exemplo, CSV em `results/`) para posterior consulta e geração de tabelas.
7. WHEN sementes aleatórias explícitas são fornecidas ao pipeline, THE Sistema SHALL produzir os mesmos resultados em execuções distintas (reprodutibilidade experimental).
8. THE Sistema SHALL permitir a execução completa do pipeline experimental por meio de uma única invocação de `main.py` com argumentos de linha de comando documentados.

### Requisito 12: Geração de Gráficos e Visualizações

**User Story:** Como autor do artigo, quero gerar automaticamente os gráficos exigidos pela avaliação, para incluí-los no artigo em LaTeX sem retrabalho manual.

#### Critérios de Aceitação

1. WHEN o pipeline experimental é concluído, THE Sistema SHALL gerar um gráfico de convergência mostrando a evolução do melhor fitness e do fitness médio por geração para cada configuração (AG_Puro e AG_RNA).
2. WHEN o pipeline experimental é concluído, THE Sistema SHALL gerar um gráfico comparativo do fitness final (ou distância final) entre AG_Puro e AG_RNA para cada tamanho de instância, indicando média e desvio padrão entre execuções.
3. WHEN o pipeline experimental é concluído, THE Sistema SHALL gerar um gráfico 2D da melhor rota encontrada para cada configuração e tamanho de instância, traçando as cidades como pontos e as arestas da rota como linhas conectando-as.
4. FOR ALL gráficos gerados, THE Sistema SHALL incluir título, rótulos de eixos e legendas em português.
5. THE Sistema SHALL salvar todos os gráficos em formato compatível com `\includegraphics` do LaTeX (por exemplo, `.png` ou `.pdf`) em um diretório de saída dedicado (por exemplo, `figures/`).
6. IF um diretório de saída para gráficos não existir, THEN THE Sistema SHALL criá-lo automaticamente antes de salvar os arquivos.

### Requisito 13: Reprodutibilidade da Execução

**User Story:** Como avaliador do trabalho, quero reproduzir exatamente os resultados apresentados no artigo, para verificar a correção da implementação e dos experimentos.

#### Critérios de Aceitação

1. THE Sistema SHALL aceitar uma semente aleatória global via argumento de linha de comando ou arquivo de configuração.
2. WHEN a mesma semente aleatória, o mesmo dataset e os mesmos hiperparâmetros são fornecidos, THE Sistema SHALL produzir resultados numericamente idênticos em execuções distintas.
3. THE Sistema SHALL documentar no `README.md` ou em um arquivo de configuração todos os hiperparâmetros necessários para reproduzir os experimentos do artigo (tamanho de população, número de gerações, taxas de cruzamento e mutação, tamanho de torneio, política de substituição, arquitetura e hiperparâmetros da RNA).
4. THE Sistema SHALL registrar, ao final da execução, as versões das bibliotecas utilizadas (`numpy`, `pandas`, `matplotlib`) e a semente utilizada.

### Requisito 14: Geração do Artigo Científico em LaTeX

**User Story:** Como autor do trabalho, quero produzir um artigo científico em LaTeX seguindo estritamente o modelo fornecido, para atender aos critérios de avaliação do relatório (50% da nota).

#### Critérios de Aceitação

1. THE Sistema SHALL produzir um arquivo `.tex` (por exemplo, `artigo.tex`) seguindo a estrutura do arquivo `artigo_sample.tex`, incluindo os mesmos pacotes LaTeX e o mesmo padrão de página de título.
2. THE Artigo_LaTeX SHALL conter, no mínimo, as seções: Título, Resumo, Introdução, Objetivo, Referencial Teórico, Metodologia, Experimentos, Resultados, Discussão, Conclusão e Referências.
3. THE seção Referencial Teórico do Artigo_LaTeX SHALL abordar: Computação Evolutiva, Algoritmos Genéticos, Problema do Caixeiro Viajante e Redes Neurais de Classificação.
4. THE Artigo_LaTeX SHALL incluir os gráficos gerados pelo Requisito 12 por meio de comandos `\includegraphics`, com rótulos `\label` e legendas `\caption`.
5. THE Artigo_LaTeX SHALL incluir pelo menos uma tabela de resultados com as métricas agregadas produzidas pelo Requisito 11, utilizando o ambiente `table` do LaTeX.
6. THE Artigo_LaTeX SHALL ser escrito em português brasileiro (`\usepackage[brazilian]{babel}`), em conformidade com o modelo.
7. FOR ALL referências bibliográficas citadas no texto, THE Artigo_LaTeX SHALL apresentar a entrada correspondente na seção Referências.
8. THE Artigo_LaTeX SHALL ser entregue como código-fonte `.tex` (não é exigida a compilação ou o PDF final).

### Requisito 15: Tratamento de Erros e Validações

**User Story:** Como usuário do Sistema, quero receber mensagens de erro claras quando as entradas forem inválidas, para corrigir rapidamente problemas de configuração ou dados.

#### Critérios de Aceitação

1. IF o tamanho da população for menor ou igual a 1, THEN THE Sistema SHALL lançar uma exceção descritiva antes de iniciar o ciclo evolutivo.
2. IF o número de gerações for menor que 1, THEN THE Sistema SHALL lançar uma exceção descritiva antes de iniciar o ciclo evolutivo.
3. IF a taxa de mutação ou a taxa de cruzamento estiverem fora do intervalo [0, 1], THEN THE Sistema SHALL lançar uma exceção descritiva antes de iniciar o ciclo evolutivo.
4. IF o tamanho do torneio for maior que o tamanho da população, THEN THE Sistema SHALL lançar uma exceção descritiva antes de iniciar o ciclo evolutivo.
5. IF um indivíduo inválido (permutação com repetições ou omissões) for detectado em qualquer etapa do AG, THEN THE Sistema SHALL lançar uma exceção descritiva indicando a etapa em que o indivíduo inválido foi gerado.
6. IF a Rede Neural for utilizada antes de ter sido treinada, THEN THE Sistema SHALL lançar uma exceção descritiva indicando que a RNA não está treinada.
