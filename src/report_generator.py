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

__all__: list[str] = []
