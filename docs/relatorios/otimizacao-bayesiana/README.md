# Otimização bayesiana para LLM-as-judge

[Baixe o relatório em PDF](relatorio.pdf). Para ver o gráfico animado da seção 04, abra o arquivo no Adobe Acrobat Reader para desktop ou em outro leitor compatível com o pacote LaTeX `animate`. Se o leitor não reproduzir a animação, o primeiro quadro e a descrição dos três passos continuam disponíveis.

Para recompilar a partir deste diretório, instale LuaLaTeX (pacote `texlive-luatex` no Ubuntu), fontes Latin Modern, `latexmk` e os pacotes TeX Live de LaTeX e figuras (incluindo `animate` e PGFPlots):

```bash
latexmk -lualatex -halt-on-error -interaction=nonstopmode relatorio.tex
```

O relatório usa gráficos sintéticos para explicar a busca. Não inclui dados da planilha, resultados executados ou código de produção.
