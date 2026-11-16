# Como contribuir

O projeto é pequeno e não tem processo formal: não há `CONTRIBUTING.md`, CI, template de PR nem CODEOWNERS. Os commits até agora foram feitos direto no `main` do GitHub.

## Definição de pronto

Na falta de regra escrita, o que o código já pratica:

1. `python3 -m unittest discover -s tests -v` passa (hoje há 1 falha conhecida; veja [Testes](testing.md)).
2. `python3 -m compileall -q llm_ada` não reclama.
3. Comandos e arquivos de saída novos estão no `README.md` e, se for o caso, em `docs/LISTA_DE_CODIGOS.md`.
4. O `--dry-run` continua funcionando sem GPU.
5. Nenhum resultado existente é sobrescrito.

## Páginas desta seção

- [Fluxo de desenvolvimento](development-workflow.md)
- [Testes](testing.md)
- [Depuração](debugging.md)
- [Padrões e convenções](patterns-and-conventions.md)
- [Ferramentas](tooling.md)
