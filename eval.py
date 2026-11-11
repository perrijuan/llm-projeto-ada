"""Gera respostas do modelo base em 4 bits e do modelo com o LoRA treinado."""

import argparse
from contextlib import nullcontext
import csv
import gc
import json
from pathlib import Path
from bert_score import BERTScorer

from benchmark import benchmark_run
from data_clean import load_data
from train import DATASET_PATH, EVAL_RATIO, MAX_LENGTH, OUTPUT_DIR


class BertScore:
    nome = 'bert_score'
    escopo = 'pergunta'

    def __init__(self, lang='pt'):
        # Inicializado em português para o dataset MedPT
        self.scorer = BERTScorer(lang=lang)

    def avaliar_pergunta(self, row):
        prediction, reference = row.get('prediction') or '', row.get('reference') or ''
        if not prediction.strip() or not reference.strip():
            # Texto vazio quebra o tokenizer em algumas versões; resposta vazia conta como 0.
            return {'bert_p': 0.0, 'bert_r': 0.0, 'bert_f1': 0.0}
        
        p, r, f1 = self.scorer.score([prediction], [reference])
        return {'bert_p': p.item(), 'bert_r': r.item(), 'bert_f1': f1.item()}


RESULTS_PATH = OUTPUT_DIR / "eval_comparisons.jsonl"
CSV_PATH = OUTPUT_DIR / "eval_comparisons.csv"
BASE_PATH = OUTPUT_DIR / "eval_base_predictions.jsonl"
EVAL_QUESTION_LIMIT = 300  # Mesmas perguntas nas duas rodadas.
MAX_NEW_TOKENS = 160  # Mesmo limite usado nas prévias do treino. posso definir se vou mudar isso 
FIELDS = [
    "indice_avaliacao", "pergunta", "resposta_base",
    "resposta_qlora", "resposta_dataset",
    "seed", "modelo_base", "quantizacao_bits", "max_new_tokens",
    "bert_p_base", "bert_r_base", "bert_f1_base",
    "bert_p_qlora", "bert_r_qlora", "bert_f1_qlora"
]


def load_remaining_examples(dataset_path: Path, model_dir: Path, eval_ratio: float):
    """Reproduz a divisão original e seleciona até 10 perguntas após as prévias."""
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
    """Executa duas rodadas completas; preserva a primeira mesmo se a segunda falhar."""
    phase = benchmark.phase if benchmark is not None else lambda name: nullcontext()
    step = (lambda: benchmark.step(samples=1)) if benchmark is not None else nullcontext
    
    print("A carregar modelo do BERTScore...")
    bert_metric = BertScore(lang='pt')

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
                
                metricas_base = bert_metric.avaliar_pergunta(
                    {'prediction': prediction, 'reference': example["Answer"]}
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
                }
                records.append(record)
                with phase("results_saving"):
                    base_output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    base_output.flush()
                print(f"[Base {index}/{len(examples)}] Resposta salva.")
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
                
                metricas_qlora = bert_metric.avaliar_pergunta(
                    {'prediction': prediction, 'reference': record["resposta_dataset"]}
                )

                record["resposta_qlora"] = prediction
                record["bert_p_qlora"] = metricas_qlora['bert_p']
                record["bert_r_qlora"] = metricas_qlora['bert_r']
                record["bert_f1_qlora"] = metricas_qlora['bert_f1']

                record = {field: record[field] for field in FIELDS}
                with phase("results_saving"):
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    writer.writerow(record)
                    output.flush()
                    csv_output.flush()
                print(f"[QLoRA {index}/{len(records)}] Respostas salvas.")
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
    args = parser.parse_args()
    if args.dry_run:
        run_evaluation(args)
    else:
        with benchmark_run("eval", OUTPUT_DIR) as bench:
            run_evaluation(args, bench)


def run_evaluation(args, bench=None) -> None:
    phase = bench.phase if bench is not None else lambda name: nullcontext()
    with phase("dataset_selection"):
        seed, preview_count, examples = load_remaining_examples(
            DATASET_PATH, OUTPUT_DIR, EVAL_RATIO
        )
    print(f"Seed do treino: {seed}")
    print(f"Prévias já realizadas: {preview_count}")
    print(f"Perguntas selecionadas por rodada (limite {EVAL_QUESTION_LIMIT}): {len(examples)}")
    if args.dry_run or not len(examples):
        return
    adapter_config = json.loads(
        (OUTPUT_DIR / "adapter_config.json").read_text(encoding="utf-8")
    )
    base_model = adapter_config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError("adapter_config.json não informa base_model_name_or_path.")
    for path in (BASE_PATH, RESULTS_PATH, CSV_PATH):
        if path.exists():
            raise FileExistsError(
                f"O resultado já existe: {path}. Mova-o antes de executar novamente."
            )

    with phase("runtime_imports"):
        # Importa Unsloth antes de torch/transformers, como no treino.
        from qwen_core import FastLanguageModel, generate_answer
        import torch
        from transformers import set_seed

    if not (OUTPUT_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adaptador treinado não encontrado em {OUTPUT_DIR}")
    if not torch.cuda.is_available():
        raise RuntimeError("A inferência requer uma GPU NVIDIA com CUDA.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Esta configuração requer uma GPU com suporte a BF16.")

    def load_inference_model(model_name):
        # Na primeira rodada, não chama get_peft_model nem carrega o adaptador.
        # Na segunda, o Unsloth recupera o base e aplica os pesos LoRA salvos.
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
        examples, preview_count, seed, base_model, OUTPUT_DIR,
        load_inference_model, generate_answer, release_memory, benchmark=bench,
    )


if __name__ == "__main__":
    main()
