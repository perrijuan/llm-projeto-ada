"""Gera respostas do modelo base em 4 bits e do modelo com o LoRA treinado e avalia com BERTScore e LLM as a Judge."""

import argparse
from contextlib import nullcontext
import csv
import gc
import json
from pathlib import Path
from bert_score import BERTScorer # <-- NOVO IMPORT
import ollama  # <-- NOVO IMPORT

from llm_ada.benchmark.benchmark import benchmark_run
from llm_ada.dados.data_clean import load_data
from llm_ada.treino.train import DATASET_PATH, EVAL_RATIO, MAX_LENGTH, OUTPUT_DIR


# === CLASSES DE AVALIAÇÃO ===

class BertScore:
    nome = 'bert_score'
    escopo = 'pergunta'

    def __init__(self, lang='pt'):
        self.scorer = BERTScorer(lang=lang)

    def avaliar_pergunta(self, row):
        prediction, reference = row.get('prediction') or '', row.get('reference') or ''
        if not prediction.strip() or not reference.strip():
            return {'bert_p': 0.0, 'bert_r': 0.0, 'bert_f1': 0.0}
        
        p, r, f1 = self.scorer.score([prediction], [reference])
        return {'bert_p': p.item(), 'bert_r': r.item(), 'bert_f1': f1.item()}

class LLMJudge:
    nome = 'llm_as_a_judge'
    escopo = 'pergunta'

    def __init__(self, model_name='atla/selene-mini'):
        self.model_name = model_name

    def avaliar_pergunta(self, row):
        question = row.get('question', '')
        reference = row.get('reference', '')
        prediction = row.get('prediction', '')

        if not prediction.strip() or not reference.strip():
            return {'llm_score': 0, 'llm_justificativa': 'Resposta ou referência vazia.'}

        prompt = f"""Você é um juiz avaliando respostas médicas.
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
        try:
            # O parâmetro format='json' força a Selene a retornar a estrutura correta
            response = ollama.chat(model=self.model_name, messages=[
                {'role': 'system', 'content': 'Você é um avaliador rigoroso que retorna estritamente JSON válido.'},
                {'role': 'user', 'content': prompt}
            ], format='json')

            resultado = json.loads(response['message']['content'])
            return {
                'llm_score': int(resultado.get('nota', 0)),
                'llm_justificativa': resultado.get('justificativa', 'Sem justificativa gerada.')
            }
        except Exception as e:
            return {'llm_score': 0, 'llm_justificativa': f'Erro na chamada do Ollama: {str(e)}'}


# === CONFIGURAÇÕES GERAIS ===

RESULTS_PATH = OUTPUT_DIR / "eval_comparisons.jsonl"
CSV_PATH = OUTPUT_DIR / "eval_comparisons.csv"
BASE_PATH = OUTPUT_DIR / "eval_base_predictions.jsonl"
EVAL_QUESTION_LIMIT = 300  
MAX_NEW_TOKENS = 160  
MODELO_JUIZ = "atla/selene-mini" 

# Atualizando as colunas do CSV para incluir as justificativas do LLM Judge
FIELDS = [
    "indice_avaliacao", "pergunta", "resposta_base",
    "resposta_qlora", "resposta_dataset",
    "seed", "modelo_base", "quantizacao_bits", "max_new_tokens",
    # <-- NOVAS COLUNAS ABAIXO
    "bert_p_base", "bert_r_base", "bert_f1_base",
    "llm_score_base", "llm_justificativa_base",
    "bert_p_qlora", "bert_r_qlora", "bert_f1_qlora",
    "llm_score_qlora", "llm_justificativa_qlora"
]


def load_remaining_examples(dataset_path: Path, model_dir: Path, eval_ratio: float):
    seed = int((model_dir / "seed.txt").read_text(encoding="utf-8").strip())
    comparisons = json.loads(
        (model_dir / "comparisons.json").read_text(encoding="utf-8")
    )
    _, eval_data = load_data(dataset_path, eval_ratio, seed)
    preview_count = len(comparisons)
    if preview_count > len(eval_data):
        raise ValueError("Há mais prévias do que exemplos de avaliação.")
    for comparison, example in zip(comparisons, eval_data):
        if (
            comparison["seed"] != seed
            or comparison["pergunta"] != example["Question"]
            or comparison["resposta_dataset"] != example["Answer"]
        ):
            raise ValueError(
                "As prévias não correspondem à divisão recuperada. "
                "Confira o dataset, EVAL_RATIO e seed.txt do treino original."
            )
    end = min(preview_count + EVAL_QUESTION_LIMIT, len(eval_data))
    return seed, preview_count, eval_data.select(range(preview_count, end))


def generate_responses(
    examples, preview_count, seed, base_model, model_dir,
    load_model, generate_answer, release_memory,
    results_path=RESULTS_PATH, csv_path=CSV_PATH, base_path=BASE_PATH,
    benchmark=None,
):
    phase = benchmark.phase if benchmark is not None else lambda name: nullcontext()
    step = (lambda: benchmark.step(samples=1)) if benchmark is not None else nullcontext
    
    print("A carregar modelo do BERTScore e iniciar o LLM Judge via Ollama...")
    bert_metric = BertScore(lang='pt')
    llm_judge = LLMJudge(model_name=MODELO_JUIZ)

    for path in (base_path, results_path, csv_path):
        if path.exists():
            raise FileExistsError(
                f"O resultado já existe: {path}. Mova-o antes de executar novamente."
            )

    with (
        base_path.open("x", encoding="utf-8") as base_output,
        results_path.open("x", encoding="utf-8") as output,
        csv_path.open("x", encoding="utf-8-sig", newline="") as csv_output,
    ):
        writer = csv.DictWriter(csv_output, fieldnames=FIELDS)
        writer.writeheader()
        csv_output.flush()
        records = []
        
        print("Rodada 1/2: modelo base quantizado em 4 bits, sem adaptador.")
        with phase("base_model_loading"):
            model, tokenizer = load_model(base_model)
        try:
            for index, example in enumerate(examples, start=1):
                with step(), phase("base_generation"):
                    prediction = generate_answer(
                        model, tokenizer, example["Question"], max_new_tokens=MAX_NEW_TOKENS
                    )
                
                # Avaliação BERTScore
                metricas_base = bert_metric.avaliar_pergunta(
                    {'prediction': prediction, 'reference': example["Answer"]}
                )
                # Avaliação LLM Judge
                llm_avaliacao = llm_judge.avaliar_pergunta(
                    {'question': example["Question"], 'prediction': prediction, 'reference': example["Answer"]}
                )

                record = {
                    "indice_avaliacao": preview_count + index,
                    "pergunta": example["Question"],
                    "resposta_base": prediction,
                    "resposta_dataset": example["Answer"],
                    "seed": seed,
                    "modelo_base": base_model,
                    "quantizacao_bits": 4,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "bert_p_base": metricas_base['bert_p'],
                    "bert_r_base": metricas_base['bert_r'],
                    "bert_f1_base": metricas_base['bert_f1'],
                    "llm_score_base": llm_avaliacao['llm_score'],
                    "llm_justificativa_base": llm_avaliacao['llm_justificativa'],
                }
                records.append(record)
                with phase("results_saving"):
                    base_output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    base_output.flush()
                print(f"[Base {index}/{len(examples)}] Resposta avaliada e salva.")
        finally:
            del model, tokenizer
            with phase("memory_release"):
                release_memory()

        print("Rodada 2/2: modelo quantizado em 4 bits com o adaptador QLoRA treinado.")
        with phase("qlora_model_loading"):
            model, tokenizer = load_model(str(model_dir))
        try:
            for index, record in enumerate(records, start=1):
                with step(), phase("qlora_generation"):
                    prediction = generate_answer(
                        model, tokenizer, record["pergunta"], max_new_tokens=MAX_NEW_TOKENS
                    )
                
                # Avaliação BERTScore
                metricas_qlora = bert_metric.avaliar_pergunta(
                    {'prediction': prediction, 'reference': record["resposta_dataset"]}
                )
                # Avaliação LLM Judge
                llm_avaliacao = llm_judge.avaliar_pergunta(
                    {'question': record["pergunta"], 'prediction': prediction, 'reference': record["resposta_dataset"]}
                )

                record["resposta_qlora"] = prediction
                record["bert_p_qlora"] = metricas_qlora['bert_p']
                record["bert_r_qlora"] = metricas_qlora['bert_r']
                record["bert_f1_qlora"] = metricas_qlora['bert_f1']
                record["llm_score_qlora"] = llm_avaliacao['llm_score']
                record["llm_justificativa_qlora"] = llm_avaliacao['llm_justificativa']

                record = {field: record[field] for field in FIELDS}
                with phase("results_saving"):
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    writer.writerow(record)
                    output.flush()
                    csv_output.flush()
                print(f"[QLoRA {index}/{len(records)}] Respostas avaliadas e salvas.")
        finally:
            del model, tokenizer
            with phase("memory_release"):
                release_memory()
                
    print(f"Respostas da primeira rodada: {base_path}")
    print(f"Respostas salvas em {results_path} e {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Confere a seleção das perguntas sem carregar o modelo nem gerar respostas.",
    )
    parser.add_argument(
        "--modelo", type=Path, default=OUTPUT_DIR,
        help=f"Pasta de saída do modelo fine-tunado (padrão: {OUTPUT_DIR}).",
    )
    args = parser.parse_args()
    if args.dry_run:
        run_evaluation(args)
    else:
        with benchmark_run("eval", args.modelo) as bench:
            run_evaluation(args, bench)


def run_evaluation(args, bench=None) -> None:
    phase = bench.phase if bench is not None else lambda name: nullcontext()
    model_dir = Path(getattr(args, "modelo", OUTPUT_DIR))
    results_path = model_dir / RESULTS_PATH.name
    csv_path = model_dir / CSV_PATH.name
    base_path = model_dir / BASE_PATH.name
    print(f"Modelo fine-tunado: {model_dir}")
    with phase("dataset_selection"):
        seed, preview_count, examples = load_remaining_examples(
            DATASET_PATH, model_dir, EVAL_RATIO
        )
    print(f"Seed do treino: {seed}")
    print(f"Prévias já realizadas: {preview_count}")
    print(f"Perguntas selecionadas por rodada (limite {EVAL_QUESTION_LIMIT}): {len(examples)}")
    if args.dry_run or not len(examples):
        return
    adapter_config = json.loads(
        (model_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    base_model = adapter_config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError("adapter_config.json não informa base_model_name_or_path.")
    for path in (base_path, results_path, csv_path):
        if path.exists():
            raise FileExistsError(
                f"O resultado já existe: {path}. Mova-o antes de executar novamente."
            )

    with phase("runtime_imports"):
        from llm_ada.modelo.qwen_core import FastLanguageModel, generate_answer
        import torch
        from transformers import set_seed

    if not (model_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adaptador treinado não encontrado em {model_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("A inferência requer uma GPU NVIDIA com CUDA.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Esta configuração requer uma GPU com suporte a BF16.")

    def load_inference_model(model_name):
        set_seed(seed)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=MAX_LENGTH,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            load_in_16bit=False,
            full_finetuning=False,
            text_only=True,
        )
        FastLanguageModel.for_inference(model)
        model.eval()
        return model, tokenizer

    def release_memory():
        gc.collect()
        torch.cuda.empty_cache()

    if bench is not None:
        bench.metadata.update(
            seed=seed, base_model=base_model, max_new_tokens=MAX_NEW_TOKENS,
            questions_per_round=len(examples), step_unit="generated response",
        )
    generate_responses(
        examples, preview_count, seed, base_model, model_dir,
        load_inference_model, generate_answer, release_memory,
        results_path=results_path, csv_path=csv_path, base_path=base_path,
        benchmark=bench,
    )

if __name__ == "__main__":
    main()
