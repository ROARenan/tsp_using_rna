Trabalho Prático: Otimização Evolutiva
em Problemas Complexos
0. Informações Gerais

● Modalidade: Trabalho em grupo (máximo de 3 alunos).
● Tema Central: Redes Neurais Artificiais de Classificação.
● Forma de Entrega: Arquivo .zip submetido exclusivamente via plataforma Moodle.
● Data de Limite de Entrega: 28/04/

1. Introdução e Objetivo

O objetivo deste trabalho é aplicar os conceitos de Computação Evolutiva (CE) para a
resolução de problemas computacionais complexos, especificamente aqueles pertencentes
à classe de complexidade NP-difícil (NP-Hard) ou NP-completo.
Os alunos deverão projetar, implementar e analisar um Algoritmo Genético (AG) ou uma
Estratégia Evolutiva (EE) capaz de encontrar soluções aproximadas de alta qualidade para
problemas onde a busca exaustiva é inviável em tempo polinomial.
2. Formação dos Grupos e Entrega

● Formação: Grupos de até 03 (três) alunos.
● Prazo: 28/04/2026 até às 23:59h.
● Formato: Arquivo único .zip contendo:

    Código-fonte (.py).
    Relatório técnico em PDF.
    ● Plataforma: Submissão via Moodle.

3. Etapas do Projeto
Etapa 1: Seleção do Problema e Base de Dados

O grupo deve selecionar um problema de otimização combinatória clássico. A escolha da
base de dados (instâncias do problema) é livre, mas deve-se priorizar problemas com
complexidade matemática comprovada.
Sugestões de problemas:
● Caixeiro Viajante (TSP - Traveling Salesman Problem ).
● Problema da Mochila (Knapsack Problem).
● Problema de Escalonamento de Tarefas (Job Shop Scheduling).

● Coloração de Grafos.
● Problema de Alocação de Facilidades.
Requisito: A base de dados deve conter instâncias de diferentes tamanhos (ex:
instâncias pequenas, médias e grandes) para permitir uma análise de
escalabilidade do algoritmo.

Etapa 2: Implementação e Execução

A implementação deve ser realizada obrigatoriamente em Python.
● Restrições de Bibliotecas: Para o núcleo do algoritmo evolutivo, é permitido
apenas o uso de:
○ numpy: Para operações matemáticas e manipulação de arrays.
○ pandas: Para organização de dados e leitura de bases.
○ matplotlib: Para visualização de resultados e gráficos.
● O Algoritmo: O código deve contemplar os pilares da CE: representação
(genótipo/fenótipo), função de fitness, mecanismos de seleção (roleta, torneio, etc.),
operadores de crossover e mutação, e política de substituição (elitismo, geracional).
Etapa 3: Avaliação de Desempenho

Os alunos devem submeter o algoritmo a várias execuções para garantir relevância
estatística. Devem ser coletadas e discutidas as seguintes métricas:

    Convergência: Evolução do best fitness e average fitness ao longo das gerações.
    Tempo de Execução: Tempo médio para atingir o critério de parada.
    Custo Computacional: Observação do consumo de memória e uso de CPU
    (especialmente em instâncias maiores).
    Qualidade da Solução: Comparação com o ótimo conhecido (se disponível) ou
    análise do gap de melhora.

5. Critérios de Avaliação

● Implementação (50%): Correção matemática do algoritmo, uso exclusivo das
bibliotecas permitidas, organização, clareza e comentários no código Python.
● Relatório e Análise (50%): Estrutura do texto científico, qualidade da análise crítica
dos resultados, correta interpretação das métricas de classificação e apresentação
visual (gráficos).

Bom trabalho a todos!