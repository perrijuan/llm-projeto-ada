# Otimização bayesiana para LLM-as-judge

[Baixe o relatório em PDF](relatorio.pdf). Para ver o gráfico animado da seção 04, abra o arquivo no Adobe Acrobat Reader para desktop ou em outro leitor compatível com o pacote LaTeX `animate`. Se o leitor não reproduzir a animação, o primeiro quadro e a descrição dos três passos continuam disponíveis.

Para recompilar a partir deste diretório, instale LuaLaTeX (pacote `texlive-luatex` no Ubuntu), fontes Latin Modern, `latexmk` e os pacotes TeX Live de LaTeX e figuras (incluindo `animate` e PGFPlots):

```bash
latexmk -lualatex -halt-on-error -interaction=nonstopmode relatorio.tex
```

O ponto de partida é o estudo existente na branch [`optuna-judge` (70f1636)](https://github.com/perrijuan/llm-projeto-ada/tree/70f1636); a `main` é citada como contraste. O relatório usa gráficos sintéticos e não inclui dados da planilha, resultados de experimentos ou código de produção.
