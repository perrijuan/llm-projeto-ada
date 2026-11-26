"""LLM as a Judge (Selene via Ollama), compartilhado entre eval.py e o HPO.

O prompt e a escala de 0 a 10 são os mesmos do eval.py original. Foi movido
para cá para que o Optuna possa usar a mesma métrica sem importar o BERTScore.

- avaliar_pergunta(): comportamento original (erro vira nota 0 + justificativa).
- nota(): usado pelo Optuna; tenta de novo e levanta JudgeError em caso de falha,
  porque uma nota 0 falsa ensinaria o sampler errado.
"""

import json

MODELO_JUIZ = "atla/selene-mini"
# temperature 0 e seed fixo: a mesma resposta deve receber a mesma nota.
OPCOES_DETERMINISTICAS = {"temperature": 0, "seed": 42}

PROMPT = """Você é um juiz avaliando respostas médicas.
Sua tarefa é avaliar a resposta candidata comparando-a com a resposta de referência para a pergunta dada.

[Critérios de Pontuação]
Escala de 0 a 10:
- 0: Contradição ou erro essencial.
- 5: Resposta parcialmente correta com omissões relevantes.
- 10: Equivalência nos fatos essenciais.
Você pode usar valores intermediários na escala se necessário.

[Entradas]
Pergunta: {question}
Resposta de Referência: {reference}
Resposta Candidata: {prediction}

[Formato de Saída Obrigatório]
Devolva APENAS um objeto JSON válido com as seguintes chaves:
"nota": (número inteiro de 0 a 10)
"justificativa": (texto explicando a nota e apontando os trechos que sustentam o julgamento)
"""


class JudgeError(RuntimeError):
    """O juiz não devolveu uma nota válida."""


class LLMJudge:
    nome = 'llm_as_a_judge'
    escopo = 'pergunta'

    def __init__(self, model_name=MODELO_JUIZ, options=None, client=None):
        self.model_name = model_name
        self.options = options
        self._client = client  # injetável nos testes; padrão: módulo ollama

    @property
    def client(self):
        if self._client is None:
            import ollama  # import tardio: --dry-run e testes não precisam do Ollama
            self._client = ollama
        return self._client

    def _julgar(self, row):
        kwargs = {"options": self.options} if self.options else {}
        response = self.client.chat(model=self.model_name, messages=[
            {'role': 'system', 'content': 'Você é um avaliador rigoroso que retorna estritamente JSON válido.'},
            {'role': 'user', 'content': PROMPT.format(
                question=row.get('question', ''), reference=row.get('reference', ''),
                prediction=row.get('prediction', ''))},
        ], format='json', **kwargs)
        resultado = json.loads(response['message']['content'])
        nota = int(resultado['nota'])
        if not 0 <= nota <= 10:
            raise ValueError(f"nota fora da escala: {nota}")
        return {'llm_score': nota,
                'llm_justificativa': resultado.get('justificativa', 'Sem justificativa gerada.')}

    def avaliar_pergunta(self, row):
        """Comportamento original do eval.py."""
        prediction, reference = row.get('prediction') or '', row.get('reference') or ''
        if not prediction.strip() or not reference.strip():
            return {'llm_score': 0, 'llm_justificativa': 'Resposta ou referência vazia.'}
        try:
            return self._julgar(row)
        except Exception as e:
            return {'llm_score': 0, 'llm_justificativa': f'Erro na chamada do Ollama: {str(e)}'}

    def nota(self, row, tentativas=3):
        """Versão estrita para o Optuna: resposta vazia vale 0; falha do juiz é erro."""
        if not (row.get('prediction') or '').strip():
            return {'llm_score': 0, 'llm_justificativa': 'Resposta vazia.'}
        ultimo_erro = None
        for _ in range(tentativas):
            try:
                return self._julgar(row)
            except Exception as error:  # JSON inválido, Ollama fora do ar, nota ausente...
                ultimo_erro = error
        raise JudgeError(f"Juiz falhou após {tentativas} tentativas: {ultimo_erro}")

    def descarregar(self):
        """Libera a VRAM do juiz antes do próximo treino (keep_alive=0 no Ollama)."""
        try:
            self.client.generate(model=self.model_name, prompt='', keep_alive=0)
        except Exception as error:
            print(f"Aviso: não foi possível descarregar o juiz do Ollama: {error}")
