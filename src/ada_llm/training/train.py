"""Fine-tuning textual do Qwen 3.5 4B com o dataset Excel local."""

import json
from pathlib import Path
import secrets

from ada_llm.evaluation.benchmark import benchmark_run, instrument_trainer


# Distribuição Unsloth da versão pós-treinada para seguir instruções.
MODEL_ID = "unsloth/Qwen3.5-4B"
from ada_llm.paths import PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / "dataset" / "dataset.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "saida" / "qwen35-4b-medpt"
EVAL_RATIO = 0.10  # Todo o dataset válido: 90% treino e 10% avaliação.
PREVIEW_COUNT = 3
MAX_LENGTH = 768
SEED = None  # None sorteia a cada execução; use um inteiro para repetir o seed.


def run_training(bench) -> None:
    with bench.phase("runtime_imports"):
        # Importa qwen_core primeiro para aplicar os patches do Unsloth.
        from ada_llm.models.qwen_core import (
            FastLanguageModel,
            generate_previews,
            load_model,
        )
        from transformers import set_seed
        from trl import SFTConfig, SFTTrainer

        from ada_llm.data.data_clean import format_dataset, load_data

    bench.metadata.update(model_id=MODEL_ID, max_length=MAX_LENGTH, step_unit="training microbatch")
    seed = secrets.randbelow(2**32) if SEED is None else SEED
    bench.metadata["seed"] = seed
    print(f"Seed desta execução: {seed}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "seed.txt").write_text(str(seed), encoding="utf-8")
    set_seed(seed)
    with bench.phase("dataset_loading"):
        train_data, eval_data = load_data(DATASET_PATH, EVAL_RATIO, seed)
        print(f"Exemplos: {len(train_data)} para treino, {len(eval_data)} para avaliação.")

    with bench.phase("model_loading"):
        model, tokenizer = load_model(MODEL_ID, MAX_LENGTH, seed)
    comparison_examples = eval_data.select(range(min(PREVIEW_COUNT, len(eval_data))))
    with bench.phase("baseline_previews"):
        baseline_previews = generate_previews(model, tokenizer, comparison_examples)

    with bench.phase("trainer_setup_and_tokenization"):
        from ada_llm.models.precision import precision_kwargs

        FastLanguageModel.for_training(model)
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=format_dataset(train_data, tokenizer),
            eval_dataset=format_dataset(eval_data, tokenizer),
            args=SFTConfig(
                output_dir=str(OUTPUT_DIR),
                dataset_text_field="text",
                max_length=MAX_LENGTH,
                per_device_train_batch_size=1,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=4,
                num_train_epochs=3,
                learning_rate=2e-4,
                warmup_ratio=0.05,
                logging_steps=5,
                eval_strategy="epoch",
                save_strategy="epoch",
                save_total_limit=1,
                optim="adamw_8bit",
                **precision_kwargs(),
                packing=False,
                gradient_checkpointing=True,
                report_to="none",
                seed=seed,
                data_seed=seed,
                dataset_num_proc=1,
            ),
        )
        model.print_trainable_parameters()
    instrument_trainer(trainer, bench)
    with bench.phase("trainer_train_total"):
        result = trainer.train()
    with bench.phase("final_model_saving"):
        trainer.save_model(str(OUTPUT_DIR))
        tokenizer.save_pretrained(str(OUTPUT_DIR))
        trainer.save_metrics("train", result.metrics)
    evaluation_metrics = trainer.evaluate()
    with bench.phase("eval_metrics_saving"):
        trainer.save_metrics("eval", evaluation_metrics)

    with bench.phase("finetuned_previews"):
        fine_tuned_previews = generate_previews(model, tokenizer, comparison_examples)
    comparisons = []
    comparison_blocks = []
    for idx, (before, after) in enumerate(
        zip(baseline_previews, fine_tuned_previews, strict=True), start=1
    ):
        comparisons.append({
            "pergunta": before["question"],
            "resposta_inferencia": after["prediction"],
            "resposta_antes_do_fine_tuning": before["prediction"],
            "resposta_dataset": before["reference"],
            "seed": seed,
        })
        block = (
            f"{'=' * 80}\n"
            f"Exemplo {idx}\n"
            f"{'=' * 80}\n"
            f"Seed: {seed}\n"
            f"Pergunta: {before['question']}\n\n"
            f"Antes do fine-tuning:\n{before['prediction']}\n\n"
            f"Depois do fine-tuning (inferência):\n{after['prediction']}\n\n"
            f"Resposta do dataset:\n{before['reference']}"
        )
        comparison_blocks.append(block)
        print(f"\n{block}")
    comparison_path = OUTPUT_DIR / "comparisons.json"
    comparison_path.write_text(
        json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "comparisons.txt").write_text(
        "\n\n".join(comparison_blocks) + "\n", encoding="utf-8"
    )
    print(f"Adaptador, tokenizer, métricas e comparações salvos em {OUTPUT_DIR}")


def main() -> None:
    with benchmark_run("train", OUTPUT_DIR) as bench:
        run_training(bench)


if __name__ == "__main__":
    main()
