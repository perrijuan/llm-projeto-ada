# Como avaliar com rigor: 9B × 4B e a nota do juiz como métrica de otimização

**Ideia em uma frase:** três coisas podem mudar a nota: *quais perguntas* caíram na amostra, *qual seed* treinou o modelo e *como o juiz pontuou*. Meça essa variação antes de concluir que um modelo é melhor.

## 1. Estado atual do comparativo 9B × 4B (experimento-4x8)
- Compara só `final_eval_loss` (+ tempo e VRAM), sem juiz ou BERTScore (`experimento_4x8.py:146–159,297–314`).
- Por padrão, 12 tentativas Optuna por modelo, **uma única seed (42)** e nenhuma réplica (`experimento_4x8.py:55–68,90–112`). O número concluído depende do estudo.
- Mesmo split 90/10 para os dois modelos; a loss exportada é agregada, não uma loss por pergunta.
- **Consequência:** há apenas uma seed por modelo. Não dá para medir a variação do resultado entre seeds nesse desenho, e loss menor não demonstra melhor qualidade das respostas.

## 2. Protocolo para comparar 9B × 4B
1. **Congelar o protocolo:** mesmo conjunto de teste (fora do HPO), mesmo prompt e decodificação (`do_sample=False`, 160 tokens), mesmo juiz (digest do Ollama, `temperature=0`, `seed=42`) e mesma rubrica.
2. **Definir o que comparar:** hiperparâmetros iguais medem o efeito de trocar o modelo sob uma configuração fixa; HPO independente com o mesmo orçamento compara a qualidade dos dois fluxos ajustados. Não trate essas perguntas como equivalentes.
3. **Réplicas de seed:** retreinar as configurações finais com **ao menos 3 seeds pareadas**, idealmente 5 ou mais, mantendo o split fixo.
4. **Teste pareado por pergunta:** para cada pergunta *i*, d_i = nota_9B,i − nota_4B,i (média das seeds).
   - Estimativa: média de d com **IC 95% por bootstrap pareado** (10.000 reamostragens das perguntas).
   - Como complemento, use **Wilcoxon signed-rank** se a distribuição das diferenças for aproximadamente simétrica; com forte assimetria, o teste de sinais responde se há mais vitórias do que derrotas, sem testar a diferença média.
   - Reportar também vitórias/empates/derrotas por pergunta.
5. **Bootstrap cruzado:** reamostrar as seeds pareadas e as perguntas independentemente, aplicando o mesmo sorteio de perguntas a todas as seeds reamostradas. Isso respeita o desenho em que todas as seeds usam o mesmo teste. Com 3 seeds, trate o IC como exploratório e mostre também o delta por seed.
6. **Custo:** reportar delta de qualidade × tempo/VRAM como frente de Pareto, sem um "vencedor" único.
7. **Nada de olhar o teste várias vezes:** o teste final é avaliado uma vez por candidato final.

## 3. A nota do juiz como objetivo do Optuna
**Riscos estatísticos:**
- **Ruído por trial:** a média de N=40 perguntas tem erro padrão ≈ sd/√40. Com sd entre perguntas de ~2,5, o EP fica em ~0,4 ponto. O TPE pode "perseguir" diferenças menores que isso e escolher um vencedor por sorte (*winner's curse*).
- **Diferença mínima detectável (pareada):** MDD ≈ 2,8 · sd_d / √N. Com sd_d=1,5 e N=40, MDD ≈ 0,7 ponto. Para detectar 0,3 ponto seriam necessárias ~200 perguntas.
- **Desvio-padrão logado** (`llm_judge_std`) é a variação entre perguntas, não a variação do juiz nem entre seeds.
- **Zeros de falha** (erro de API/parse virando 0 na `main`) puxam a média para baixo sem relação com qualidade. Separe zeros semânticos de falhas antes de qualquer teste.

**Confiabilidade do juiz (fazer uma vez, antes do estudo):**
1. **Teste-reteste:** julgar as mesmas ~50 respostas 3× para estimar a variação das notas e a concordância absoluta (por exemplo, ICC). Repetir com o juiz fixo mede estabilidade operacional, não correção clínica.
2. **Concordância com humanos:** ~50–100 respostas estratificadas e avaliadas às cegas por especialistas, com dois avaliadores em uma parte da amostra. Compare concordância humano–humano e juiz–humano (Spearman para ranking, kappa ponderado para as notas) e audite separadamente os erros clínicos graves.
3. **Viés de verbosidade:** Spearman entre nota e comprimento da resposta, controlando a correção humana. Correlação forte indica que o juiz premia texto longo.
4. **Consistência com BERTScore F1:** correlação positiva moderada é esperada. Discordâncias grandes são os casos para auditar à mão.
5. **Ordem/posição:** não se aplica, porque o juiz vê uma resposta por vez (pointwise).

**Como usar no Optuna:**
- Objetivo: `llm_judge_mean` em split de tuning fixo e deduplicado, **separado** do teste final.
- Fixar as mesmas N perguntas em todos os trials. Assim a comparação entre trials fica pareada e o ruído de amostragem de perguntas é o mesmo para todos.
- A branch `optuna-judge` configura `n_startup_trials=5` (`llm_ada/hpo/optuna_judge.py:258–262`), não o valor padrão da biblioteca. Com 12 tentativas, compare o TPE com `RandomSampler` sob o mesmo orçamento e em mais de uma seed de busca antes de atribuir um ganho ao sampler.
- **Reavaliação dos top-k:** retreine os melhores candidatos com seeds adicionais e selecione pelo conjunto de tuning. Depois congele as escolhas e use o teste intocado apenas para estimar o desempenho final.
- Uma diferença abaixo do MDD é difícil de detectar com a amostra atual, não um empate demonstrado. Defina antes uma margem de ganho que justifique o custo extra.
- `final_eval_loss` fica como diagnóstico. Spearman loss × nota no fim dos trials não valida pruning; para isso seria preciso mostrar que a loss observada cedo prevê a nota final.

## 4. Checklist do relatório
N de perguntas, N de seeds, N de trials COMPLETE/FAIL, zeros por falha, média ± IC95 pareado, Wilcoxon p, vitórias/empates/derrotas, MDD, ICC do juiz e kappa juiz×humano, Spearman nota×comprimento, frente qualidade × custo.

O [analisador](analyze.py) calcula essas estatísticas para pares base × QLoRA no mesmo CSV e, quando disponíveis, as correlações nota × BERTScore, nota × comprimento e loss × nota. Não faz o pareamento 9B × 4B entre CSVs, o bootstrap cruzado por seed, nem as medições de concordância do juiz.
