#!/usr/bin/env python3
"""Comparativo Optuna × Hyperopt × Ray Tune no MultiClinSum2.

O script é autônomo (sem depender do pacote ada_llm), baixa/prepara o dataset em
./dados_multiclinsum2, compara os modelos 9B e 4B e registra métricas de texto e
latência no MLflow. Todos os trials treinam por 3 épocas fixas; apenas
learning_rate e warmup_ratio entram na busca. A execução é sequencial (um trial
por vez) porque cada trial usa a GPU inteira.

Métricas de validação/teste:
  ROUGE-1, ROUGE-2, ROUGE-L, Token-F1, Exact Match, TTFT, TTLT/tempo total,
  TPOT e tokens/s (média, P50 e P95).

Exemplo:
    python codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048 --dry-run
    python codigo/hpo_comparativo.py --nome cmp-frameworks-mcs2-e3 --max-length 2048

Para retomar, rode o mesmo comando com o mesmo --nome. Trials concluídos são
reutilizados; trials interrompidos continuam dos checkpoints do Trainer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from functools import partial
import hashlib
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import subprocess
import sys
import time
import unicodedata
import zipfile

PACKAGE_DIR = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Núcleo autônomo: treino, dataset, métricas e MLflow sem depender de ada_llm.
# ---------------------------------------------------------------------------

SEARCH_SPACE = {
    "learning_rate": {"low": 5e-5, "high": 3e-4, "log": True},
    "warmup_ratio": [0.0, 0.03, 0.05, 0.1],
}
BASELINE = {"learning_rate": 1e-4, "warmup_ratio": 0.05}
FIXED_NUM_TRAIN_EPOCHS = 3
FastLanguageModel = None


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def suggest_params(trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", **SEARCH_SPACE["learning_rate"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", SEARCH_SPACE["warmup_ratio"]),
        "num_train_epochs": FIXED_NUM_TRAIN_EPOCHS,
        "logging_steps": 5, "weight_decay": 0.0, "lr_scheduler_type": "linear",
    }


def ensure_fast_language_model():
    """Importa Unsloth só dentro do worker, antes de torch/transformers/trl."""
    global FastLanguageModel
    if FastLanguageModel is None:
        from unsloth import FastLanguageModel as imported
        FastLanguageModel = imported
    return FastLanguageModel


def use_bfloat16() -> bool:
    import torch
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return bool(torch.cuda.is_bf16_supported())
    return major >= 8


def precision_dtype():
    import torch
    return torch.bfloat16 if use_bfloat16() else torch.float16


def precision_kwargs() -> dict[str, bool]:
    bf16 = use_bfloat16()
    return {"bf16": bf16, "fp16": not bf16}


def load_model(model_name: str, max_length: int, seed: int):
    import torch
    flm = ensure_fast_language_model()
    if not torch.cuda.is_available():
        raise RuntimeError("Este treino requer uma GPU NVIDIA com CUDA.")

    model, tokenizer = flm.from_pretrained(
        model_name=model_name,
        max_seq_length=max_length,
        dtype=precision_dtype(),
        load_in_4bit=True,
        load_in_16bit=False,
        full_finetuning=False,
        text_only=True,
    )
    _ensure_generation_architecture(model)
    model = flm.get_peft_model(
        model,
        r=12,
        lora_alpha=12,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    return model, tokenizer


def generate_answer(model, tokenizer, question: str, max_new_tokens: int = 160, return_timing: bool = False):
    import torch
    from transformers.generation.streamers import BaseStreamer

    prompt = tokenizer.apply_chat_template(
        make_messages(question), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    _ensure_generation_architecture(model)

    class TimingStreamer(BaseStreamer):
        def __init__(self):
            self.first_token_at = None

        def put(self, value):
            if self.first_token_at is None:
                self.first_token_at = time.perf_counter()

        def end(self):
            pass

    streamer = TimingStreamer()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            **({"streamer": streamer} if return_timing else {}),
        )
    finished = time.perf_counter()
    new_tokens = generated[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if not return_timing:
        return answer
    total = finished - started
    first = (streamer.first_token_at or finished) - started
    token_count = int(new_tokens.shape[0])
    timing = {
        "ttft_seconds": first,
        "ttlt_seconds": total,
        "total_latency_seconds": total,
        "output_tokens": token_count,
        "tpot_seconds": (total - first) / max(token_count - 1, 1) if token_count else 0.0,
        "tokens_per_second": token_count / total if total > 0 else 0.0,
    }
    return answer, timing



INSTRUCAO_PADRAO = "Resuma o seguinte caso clínico:\n\n"


TEXT_KEYS = ("fulltext", "full_text", "text", "document", "case", "case_report", "source")


SUMMARY_KEYS = ("summary", "summaries", "abstract", "target", "reference")


_SUM_SUFFIX = re.compile(r"[_-](sum|summary|summaries)$", re.IGNORECASE)


_LANG = re.compile(r"(?:^|[_\-/])(en|es|fr|pt|it|de|ca|nl|sv|cs|no)(?:$|[_\-/.])", re.IGNORECASE)


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def guess_lang(path: str) -> str:
    match = _LANG.search(PurePosixPath(path).as_posix().lower())
    return match.group(1) if match else ""


def _is_summary_path(path: PurePosixPath) -> bool:
    parts = [p.lower() for p in path.parts[:-1]]
    return any("summ" in p or p in ("sum", "sums", "target", "targets") for p in parts) \
        or bool(_SUM_SUFFIX.search(path.stem))


def _pair_key(path: PurePosixPath) -> str:
    return _SUM_SUFFIX.sub("", path.stem).lower()


def _pick(record: dict, keys) -> str | None:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        value = lowered.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _records_from_table(name: str, text: str):
    suffix = PurePosixPath(name).suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return [r for r in data if isinstance(r, dict)]
    return list(csv.DictReader(io.StringIO(text)))


def read_zip(zip_path: Path) -> list[dict]:
    rows, texts, summaries = [], {}, {}
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename
            path = PurePosixPath(name)
            if info.is_dir() or path.name.startswith(".") or "__MACOSX" in path.parts:
                continue
            suffix = path.suffix.lower()
            if suffix == ".zip":
                nested = Path(zip_path.parent / f".tmp_{path.name}")
                nested.write_bytes(archive.read(name))
                try:
                    rows.extend(read_zip(nested))
                finally:
                    nested.unlink(missing_ok=True)
            elif suffix == ".txt":
                bucket = summaries if _is_summary_path(path) else texts
                bucket[(guess_lang(name), _pair_key(path))] = (name, _decode(archive.read(name)))
            elif suffix in (".json", ".jsonl", ".csv"):
                for i, record in enumerate(_records_from_table(name, _decode(archive.read(name)))):
                    case, summary = _pick(record, TEXT_KEYS), _pick(record, SUMMARY_KEYS)
                    if case and summary:
                        rows.append({"id": str(record.get("id", f"{path.stem}_{i}")),
                                     "lang": str(record.get("lang") or record.get("language") or guess_lang(name)),
                                     "case": case, "summary": summary, "origem": name})
    for key in sorted(texts.keys() & summaries.keys()):
        (text_name, case), (_, summary) = texts[key], summaries[key]
        rows.append({"id": key[1], "lang": key[0], "case": case, "summary": summary, "origem": text_name})
    unpaired = len(texts.keys() ^ summaries.keys())
    if unpaired:
        print(f"Aviso: {unpaired} arquivos .txt sem par (caso sem resumo ou resumo sem caso) foram ignorados.")
    return rows


def to_examples(rows: list[dict], instrucao: str, lang: str | None) -> list[dict]:
    examples, seen = [], set()
    for row in rows:
        if lang and row["lang"].lower() != lang.lower():
            continue
        case, summary = row["case"].strip(), row["summary"].strip()
        if not case or not summary or (case, summary) in seen:
            continue
        seen.add((case, summary))
        examples.append({"question": f"{instrucao}{case}", "answer": summary,
                         "id": row["id"], "lang": row["lang"], "origem": row["origem"]})
    return examples


def write_xlsx(examples: list[dict], output: Path) -> None:
    from openpyxl import Workbook

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("dados")
    columns = ["question", "answer", "id", "lang", "origem"]
    sheet.append(columns)
    for example in examples:
        sheet.append([example[c] for c in columns])
    workbook.save(output)

def clean_text(text: str | None) -> str:
    """Remove espaços externos sem alterar parágrafos da pergunta ou resposta."""
    return text.strip() if isinstance(text, str) else ""


def read_examples(dataset_path: Path) -> list[dict[str, str]]:
    from openpyxl import load_workbook

    workbook = load_workbook(dataset_path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        headers = next(rows, ())
        if "question" not in headers or "answer" not in headers:
            raise ValueError("A primeira aba deve conter as colunas 'question' e 'answer'.")

        question_index = headers.index("question")
        answer_index = headers.index("answer")
        lang_index = headers.index("lang") if "lang" in headers else None
        examples = []
        for row in rows:
            question = clean_text(row[question_index])
            answer = clean_text(row[answer_index])
            lang = clean_text(row[lang_index]) if lang_index is not None else ""
            if question and answer:
                examples.append({"Question": question, "Answer": answer, "lang": lang})
        return examples
    finally:
        workbook.close()


def make_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": clean_text(question)}]


def format_example(example: dict, tokenizer) -> dict[str, str]:
    messages = make_messages(example["Question"])
    messages.append({"role": "assistant", "content": example["Answer"]})
    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    }


def format_dataset(dataset, tokenizer):
    return dataset.map(
        partial(format_example, tokenizer=tokenizer),
        remove_columns=dataset.column_names,
    )

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str | None) -> list[str]:
    normalized = unicodedata.normalize("NFC", text or "").lower()
    return _TOKEN.findall(normalized)


def _f1(overlap: int, pred_total: int, ref_total: int) -> float:
    if overlap == 0 or pred_total == 0 or ref_total == 0:
        return 0.0
    precision, recall = overlap / pred_total, overlap / ref_total
    return 2 * precision * recall / (precision + recall)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(prediction: str, reference: str, n: int) -> float:
    pred, ref = _ngrams(tokenize(prediction), n), _ngrams(tokenize(reference), n)
    return _f1(sum((pred & ref).values()), sum(pred.values()), sum(ref.values()))


def lcs_length(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if token_a == token_b else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    return _f1(lcs_length(pred, ref), len(pred), len(ref))


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(reference))
    return _f1(sum((pred & ref).values()), sum(pred.values()), sum(ref.values()))


def exact_match(prediction: str, reference: str) -> float:
    """Igualdade após normalização; num dataset de exame equivale à accuracy."""
    return float(tokenize(prediction) == tokenize(reference))


METRICS = {
    "rouge_1": lambda p, r: rouge_n(p, r, 1),
    "rouge_2": lambda p, r: rouge_n(p, r, 2),
    "rouge_l": rouge_l,
    "token_f1": token_f1,
    "exact_match": exact_match,
}


def score_pairs(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Média de cada métrica sobre os pares (predição, referência)."""
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predições e referências precisam ter o mesmo tamanho, maior que zero.")
    return {name: sum(fn(p, r) for p, r in zip(predictions, references)) / len(predictions)
            for name, fn in METRICS.items()}

def _ensure_generation_architecture(model) -> None:
    """Fill missing core-model metadata for older Unsloth generation wrappers.

    text_only loading may construct a model from a text sub-config whose
    architectures is None. Use the concrete base model, never the PEFT wrapper
    name, and preserve architecture metadata when it is already present.
    """
    get_base_model = getattr(model, "get_base_model", None)
    core = get_base_model() if callable(get_base_model) else model
    config = getattr(core, "config", None)
    if config is not None and not getattr(config, "architectures", None):
        config.architectures = [type(core).__name__]

def load_splits(dataset: Path, eval_ratio: float, test_ratio: float, split_seed: int, lang: str | None = None):
    """Treino/validação/teste fixos pela split_seed; o teste nunca entra no HPO."""
    from datasets import Dataset

    examples = read_examples(dataset)
    if lang:
        examples = [example for example in examples if example.get("lang", "").lower() == lang.lower()]
        if not examples:
            raise ValueError(f"Nenhum exemplo encontrado para lang={lang!r} em {dataset}.")
    n = len(examples)
    n_test, n_eval = max(1, round(n * test_ratio)), max(1, round(n * eval_ratio))
    if n - n_test - n_eval < 1:
        raise ValueError(f"Dataset pequeno demais ({n} pares) para treino, validação e teste.")
    full = Dataset.from_list(examples)
    first = full.train_test_split(test_size=n_test, seed=split_seed)
    second = first["train"].train_test_split(test_size=n_eval, seed=split_seed)
    return second["train"], second["test"], first["test"]


def training_kwargs(params: dict, output_dir: Path, seed: int, max_length: int, save_steps: int = 10) -> dict:
    return dict(
        output_dir=str(output_dir), dataset_text_field="text", max_length=max_length,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
        **params, eval_strategy="epoch", save_strategy="steps", save_steps=save_steps,
        save_total_limit=2, optim="adamw_8bit",
        **precision_kwargs(), packing=False, gradient_checkpointing=True,
        report_to="mlflow", seed=seed, data_seed=seed, dataset_num_proc=1, disable_tqdm=False,
    )


def checkpoint_usable(path: Path) -> bool:
    required = ("adapter_model.safetensors", "optimizer.pt", "rng_state.pth", "scheduler.pt",
                "trainer_state.json", "training_args.bin")
    if any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in required):
        return False
    import struct
    try:
        json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        with (path / "adapter_model.safetensors").open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = stream.read(header_size)
        return len(header) == header_size and bool(json.loads(header))
    except (OSError, ValueError, json.JSONDecodeError, struct.error):
        return False


def latest_checkpoint(output: Path) -> str | None:
    checkpoints = []
    for path in output.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if checkpoint_usable(path):
            checkpoints.append((step, path))
    return str(max(checkpoints)[1]) if checkpoints else None


def generate_and_score(model, tokenizer, examples, max_new_tokens: int, desc: str, cache_path: Path | None = None):
    from tqdm.auto import tqdm

    FastLanguageModel.for_inference(model)
    model.eval()
    rows = []
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = []
        for index, row in enumerate(cached):
            if index >= len(examples) or row.get("pergunta") != examples[index]["Question"]:
                break
            rows.append(row)
    for index in tqdm(range(len(rows), len(examples)), desc=desc, unit="resposta",
                      total=len(examples), initial=len(rows)):
        example = examples[index]
        answer, timing = generate_answer(model, tokenizer, example["Question"], max_new_tokens, return_timing=True)
        rows.append({"pergunta": example["Question"], "resposta_dataset": example["Answer"],
                     "resposta_modelo": answer, **timing})
        if cache_path is not None:
            write_json(cache_path, rows)
    metrics = score_pairs([r["resposta_modelo"] for r in rows], [r["resposta_dataset"] for r in rows])

    def percentile(values, quantile):
        values = sorted(values)
        position = (len(values) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        fraction = position - lower
        return values[lower] * (1 - fraction) + values[upper] * fraction

    for key in ("ttft_seconds", "ttlt_seconds", "total_latency_seconds", "tpot_seconds", "tokens_per_second", "output_tokens"):
        values = [float(row[key]) for row in rows if key in row]
        if values:
            metrics[f"gen_{key}_mean"] = sum(values) / len(values)
            metrics[f"gen_{key}_p50"] = percentile(values, 0.5)
            metrics[f"gen_{key}_p95"] = percentile(values, 0.95)
    return metrics, rows


def cleanup_checkpoints(out: Path) -> None:
    import shutil
    for checkpoint in out.glob("checkpoint-*"):
        shutil.rmtree(checkpoint, ignore_errors=True)


def ensure_trial_artifacts_logged(out: Path) -> None:
    """Completa upload de artefatos de um trial; seguro repetir após interrupção."""
    import mlflow

    for name in ("history.json", "result.json", "val_respostas.json", "train_results.json",
                 "treino_resumo.json", "trial_config.json", "seed.txt"):
        path = out / name
        if path.is_file():
            mlflow.log_artifact(str(path))
    adapter = out / "adapter"
    if (adapter / "adapter_config.json").is_file():
        mlflow.log_artifacts(str(adapter), artifact_path="adapter")
    (out / "mlflow_artifacts.done").write_text("ok\n", encoding="utf-8")
    cleanup_checkpoints(out)


def run_train_worker(config: dict) -> None:
    if os.environ.get("HPO_COMPARATIVO_FAKE_WORKER") == "1":
        out = Path(config["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "result.json", {"val_rouge_l": 0.5, "final_eval_loss": 1.0, "val_rouge_1": 0.4,
                                         "val_rouge_2": 0.2, "val_token_f1": 0.45, "val_exact_match": 0.0,
                                         "gen_tokens_per_second_mean": 20.0, "training_wall_seconds": 1.0,
                                         "pruned": False})
        write_json(out / "treino_resumo.json", {"final_eval_loss": 1.0, "training_wall_seconds": 1.0})
        write_json(out / "history.json", [])
        write_json(out / "val_respostas.json", [])
        (out / "seed.txt").write_text(str(config.get("seed", 42)), encoding="utf-8")
        return
    FastLanguageModel = ensure_fast_language_model()  # Unsloth antes de torch/transformers/trl
    import optuna
    import torch
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    out, seed = Path(config["output_dir"]), config["seed"]
    study = trial = None
    if config.get("study_name") and config.get("trial_id") is not None:
        study = optuna.load_study(study_name=config["study_name"], storage=config["storage"],
                                  pruner=optuna.pruners.NopPruner())
        trial = optuna.trial.Trial(study, config["trial_id"])
    set_seed(seed)
    train_data, eval_data, _ = load_splits(Path(config["dataset"]), config["eval_ratio"],
                                           config["test_ratio"], config["split_seed"], config.get("lang"))
    rouge_examples = eval_data.select(range(min(config["rouge_samples"], len(eval_data))))

    class PruneOnEvalLoss(TrainerCallback):
        pruned_at = None

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            loss = (metrics or {}).get("eval_loss")
            if loss is None or trial is None:
                return
            epoch = max(1, round(state.epoch or 0))
            trial.report(-float(loss), epoch)  # estudo maximiza: menos loss = valor maior
            if trial.should_prune():
                self.pruned_at = epoch
                control.should_training_stop = True

    with trial_run(config, len(train_data), len(eval_data)):
        import mlflow
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        adapter_dir = out / "adapter"
        summary_path = out / "treino_resumo.json"
        adapter_ready = (adapter_dir / "adapter_config.json").is_file() and summary_path.is_file()
        if adapter_ready:
            print(f"Adaptador já treinado encontrado em {adapter_dir}; pulando para a validação ROUGE.")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(adapter_dir), max_seq_length=config["max_length"], dtype=precision_dtype(),
                load_in_4bit=True, load_in_16bit=False, full_finetuning=False, text_only=True)
            metrics = json.loads(summary_path.read_text(encoding="utf-8"))
            trainer = None
        else:
            model, tokenizer = load_model(config["model_id"], config["max_length"], seed)
            FastLanguageModel.for_training(model)
            args = SFTConfig(**training_kwargs(config["params"], out, seed, config["max_length"],
                                               config.get("save_steps", 10)))
            pruning = PruneOnEvalLoss()
            trainer = SFTTrainer(model=model, processing_class=tokenizer, args=args,
                                 train_dataset=format_dataset(train_data, tokenizer),
                                 eval_dataset=format_dataset(eval_data, tokenizer), callbacks=[pruning])
            log_trial_setup(args, model)
            resume = latest_checkpoint(out)
            if resume:
                print(f"Retomando trial de {resume}")
                mlflow.set_tag("resume_checkpoint", resume)
            result = trainer.train(resume_from_checkpoint=resume)
            write_json(out / "history.json", trainer.state.log_history)
            final_eval = next((r for r in reversed(trainer.state.log_history) if "eval_loss" in r), None)
            if final_eval is None or not math.isfinite(float(final_eval["eval_loss"])):
                raise ValueError("O treino não produziu eval_loss finita.")
            metrics = {"final_eval_loss": float(final_eval["eval_loss"]),
                       "training_wall_seconds": time.perf_counter() - started,
                       "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0}
            if pruning.pruned_at is not None:
                metrics["pruned_at_epoch"] = pruning.pruned_at
                mlflow.log_metrics(metrics)
                mlflow.set_tag("optuna_state", "PRUNED")
                write_json(out / "result.json", metrics | {"pruned": True})
                ensure_trial_artifacts_logged(out)
                return
            model.zero_grad(set_to_none=True)
            trainer.optimizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            write_json(summary_path, metrics)
            trainer.save_model(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            trainer.save_metrics("train", result.metrics)
            (out / "seed.txt").write_text(str(seed), encoding="utf-8")
        validation_desc = f"ROUGE validação {config.get('context_label', '')}".strip()
        val_metrics, rows = generate_and_score(model, tokenizer, rouge_examples, config["max_new_tokens"], validation_desc,
                                               cache_path=out / "val_respostas.json")
        metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
        write_json(out / "val_respostas.json", rows)
        write_json(out / "result.json", metrics | {"pruned": False})
        mlflow.log_artifact(str(out / "val_respostas.json"))
        log_trial_results(metrics, out, trainer, tokenizer)
        (out / "mlflow_artifacts.done").write_text("ok\n", encoding="utf-8")
        cleanup_checkpoints(out)


def run_test_worker(config: dict) -> None:
    if os.environ.get("HPO_COMPARATIVO_FAKE_WORKER") == "1":
        out = Path(config["output_dir"])
        write_json(out / "teste_result.json", {"rouge_l": 0.5, "gen_tokens_per_second_mean": 20.0})
        write_json(out / "teste_respostas.json", [])
        return
    FastLanguageModel = ensure_fast_language_model()
    from transformers import set_seed
    import mlflow

    set_seed(config["seed"])
    _, _, test_data = load_splits(Path(config["dataset"]), config["eval_ratio"],
                                  config["test_ratio"], config["split_seed"], config.get("lang"))
    examples = test_data.select(range(min(config["test_samples"], len(test_data))))
    out = Path(config["output_dir"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["adapter_dir"], max_seq_length=config["max_length"], dtype=precision_dtype(),
        load_in_4bit=True, load_in_16bit=False, full_finetuning=False, text_only=True)
    test_desc = f"ROUGE teste {config.get('context_label', '')}".strip()
    metrics, rows = generate_and_score(model, tokenizer, examples, config["max_new_tokens"], test_desc,
                                       cache_path=out / "teste_respostas.json")
    write_json(out / "teste_respostas.json", rows)
    write_json(out / "teste_result.json", metrics)
    mlflow.set_tracking_uri(config["tracking_uri"])
    with mlflow.start_run(run_id=config["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact(str(out / "teste_respostas.json"))
        mlflow.log_artifact(str(out / "teste_result.json"))


def _worker_pid_running(pid_path: Path, config_path: Path) -> int | None:
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return pid if str(config_path).encode() in cmdline else None

def configure_tracking(output: Path, experiment_name: str, tracking_uri=None):
    """Configure the local SQLite store and artifact directory (or a supplied URI)."""
    import mlflow
    uri = tracking_uri or sqlite_uri(output / "mlflow.db")
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_id = (experiment.experiment_id if experiment is not None else
                     mlflow.create_experiment(experiment_name,
                                              artifact_location=(output / 'mlartifacts').as_uri()))
    return uri, mlflow.set_experiment(experiment_id=experiment_id)


@contextmanager
def trial_run(config, train_count, eval_count):
    """Attach the worker to the child run already created by the controller."""
    import mlflow
    # Prevent Trainer's callback from creating another run or uploading checkpoints.
    for name in ('MLFLOW_RUN_ID', 'MLFLOW_NESTED_RUN', 'MLFLOW_EXPERIMENT_NAME'):
        os.environ.pop(name, None)
    os.environ['HF_MLFLOW_LOG_ARTIFACTS'] = 'FALSE'
    mlflow.set_tracking_uri(config['tracking_uri'])
    with mlflow.start_run(run_id=config['run_id']):
        mlflow.log_dict(config, 'trial_config.json')
        mlflow.log_params({'train_examples': train_count, 'validation_examples': eval_count})
        yield


def log_trial_setup(args, model):
    """Save full snapshots; report_to='mlflow' handles parameters and curves."""
    import mlflow

    def log_params_resilient(params):
        try:
            mlflow.log_params(params)
            return
        except Exception as error:
            if "Changing param values is not allowed" not in str(error):
                raise
        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as error:
                if "Changing param values is not allowed" not in str(error):
                    raise
                mlflow.set_tag(f"current_{key}", str(value))
                print(f"Aviso: param MLflow {key} já existia; valor atual registrado como tag.")

    def safe_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    lora = json.loads(json.dumps(model.peft_config['default'].to_dict(),
                                default=lambda v: sorted(v) if isinstance(v, set) else str(v)))
    kernel_flags = {
        'unsloth_forced_float32': os.environ.get('UNSLOTH_FORCE_FLOAT32', '0'),
        'xformers_available': str(find_spec('xformers') is not None).lower(),
        'causal_conv1d_available': str(find_spec('causal_conv1d') is not None).lower(),
        'mslk_available': str(find_spec('mslk') is not None).lower(),
    }
    log_params_resilient(kernel_flags)
    snapshots = {
        'sft_config': args.to_dict(), 'lora_config': lora, 'kernel_flags': kernel_flags,
        'versions': {name: safe_version(name) for name in
                     ('torch', 'transformers', 'trl', 'unsloth', 'peft', 'optuna', 'mlflow',
                      'xformers', 'mslk', 'causal-conv1d')},
    }
    for name, data in snapshots.items():
        mlflow.log_dict(data, f'{name}.json')


def log_trial_results(metrics, output: Path, trainer, tokenizer, *, package_model=False):
    """Log final metrics and existing local artifacts without copying base weights."""
    import mlflow
    if trainer is not None:
        mlflow.log_metrics(metrics, step=trainer.state.global_step)
    else:
        mlflow.log_metrics(metrics)
    for name in ('history.json', 'result.json', 'val_respostas.json', 'train_results.json',
                 'treino_resumo.json', 'trial_config.json', 'seed.txt'):
        path = output / name
        if path.is_file():
            mlflow.log_artifact(str(path))
    mlflow.log_artifacts(str(output / 'adapter'), artifact_path='adapter')
    if package_model:
        try:
            mlflow.transformers.log_model(
                transformers_model={'model': trainer.model, 'tokenizer': tokenizer},
                task='text-generation', name='model',
            )
        except Exception as error:
            mlflow.set_tag('transformers_model_packaging_error', str(error)[:1000])
            print(f'Aviso: adaptador salvo; empacotamento MLflow falhou: {error}')



def worker_env(config: dict | None = None):
    env = dict(os.environ)
    if (config or {}).get("offline", True):
        env.update(OFFLINE_ENV)
    else:
        for key in OFFLINE_ENV:
            env.pop(key, None)
    return env


def spawn_worker(mode: str, config: dict, config_path: Path, log_path: Path) -> int:
    """Executa este próprio arquivo como worker isolado, sem pacote ada_llm."""
    write_json(config_path, config)
    try:
        logs_dir = PACKAGE_DIR / "logs"
        logs_dir.mkdir(exist_ok=True)
        current = logs_dir / "hpo-current-worker.log"
        current.unlink(missing_ok=True)
        current.symlink_to(log_path.resolve())
    except OSError:
        pass
    pid_path = config_path.with_suffix(".pid")
    running = _worker_pid_running(pid_path, config_path)
    if running is not None:
        print(f"Worker já estava ativo (pid {running}); aguardando em vez de duplicar o trial.")
        while _worker_pid_running(pid_path, config_path) is not None:
            time.sleep(30)
        expected = Path(config["output_dir"]) / ("result.json" if mode == "train" else "teste_result.json")
        return 0 if expected.exists() else 1
    script = Path(config.get("script_path") or Path(__file__).resolve())
    with log_path.open("a", encoding="utf-8") as log:
        if log_path.stat().st_size:
            log.write(f"\n===== reinício do worker em {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} =====\n")
        process = subprocess.Popen([sys.executable, str(script), f"--{mode}-worker", str(config_path)],
                                   cwd=PACKAGE_DIR, env=worker_env(config), stdout=log, stderr=subprocess.STDOUT)
        pid_path.write_text(str(process.pid), encoding="utf-8")
        return process.wait()


def worker_main(mode: str, config_path: str) -> None:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if mode == "--train-worker":
        run_train_worker(config)
    elif mode == "--test-worker":
        run_test_worker(config)
    else:
        raise ValueError(f"Modo de worker desconhecido: {mode}")


FRAMEWORKS = ("optuna", "hyperopt", "ray")
DEFAULT_MODELS = "unsloth/Qwen3.5-9B,unsloth/Qwen3.5-4B"
NOME_VALIDO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ZENODO_RECORD = "23951690"
ZIP_NAME = "multiclinsum2_test_set_with_summaries.zip"
ZIP_MD5 = "1902170abacd76e3ddfe5f8b7b2bc1e3"
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "UNSLOTH_DISABLE_STATISTICS": "1",
    "RAY_USAGE_STATS_ENABLED": "0",
}


def apply_offline_mode(offline: bool) -> None:
    if offline:
        os.environ.update(OFFLINE_ENV)
    else:
        for key in OFFLINE_ENV:
            os.environ.pop(key, None)


def sqlite_uri(path: Path) -> str:
    return "sqlite:///" + path.resolve().as_posix()


def model_tag(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.rsplit("/", 1)[-1]).strip("-")


def fixed_params(params: dict) -> dict:
    return dict(params) | {"num_train_epochs": FIXED_NUM_TRAIN_EPOCHS,
                           "logging_steps": 5, "weight_decay": 0.0, "lr_scheduler_type": "linear"}


def numeric_metrics(result: dict) -> dict:
    return {k: float(v) for k, v in result.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}


def ensure_dataset(data_dir: Path) -> Path:
    """Baixa o zip do Zenodo e converte para xlsx na pasta separada do comparativo."""
    import requests
    from tqdm.auto import tqdm

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / ZIP_NAME
    xlsx_path = data_dir / "multiclinsum2.xlsx"
    if xlsx_path.is_file():
        return xlsx_path
    if not zip_path.is_file() and os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError(
            f"Modo offline: coloque {ZIP_NAME} ou multiclinsum2.xlsx em {data_dir}, use --dataset ou rode uma vez com --online.")
    if not zip_path.is_file():
        print(f"Baixando {ZIP_NAME} para {zip_path}")
        meta = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}/files", timeout=60).json()
        entry = next(item for item in meta["entries"] if item["key"] == ZIP_NAME)
        url = f"https://zenodo.org/api/files/{entry['bucket_id']}/{ZIP_NAME}"
        part = zip_path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or entry.get("size") or 0)
            with part.open("wb") as stream, tqdm(total=total, unit="B", unit_scale=True, desc="dataset") as bar:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                        bar.update(len(chunk))
        digest = hashlib.md5(part.read_bytes()).hexdigest()
        if digest != ZIP_MD5:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 do zip divergente: {digest}; esperado {ZIP_MD5}")
        part.rename(zip_path)
    print(f"Convertendo {zip_path} para {xlsx_path}")
    rows = read_zip(zip_path)
    examples = to_examples(rows, INSTRUCAO_PADRAO, None)
    if not examples:
        raise RuntimeError("Nenhum par caso/resumo encontrado no zip do MultiClinSum2.")
    write_xlsx(examples, xlsx_path)
    return xlsx_path


def mlflow_run_context(mlflow, run_id_file: Path, name: str, tags: dict):
    run_id = run_id_file.read_text(encoding="utf-8").strip() if run_id_file.is_file() else None
    nested = {"nested": True} if mlflow.active_run() is not None else {}
    if run_id:
        return mlflow.start_run(run_id=run_id, **nested)
    return mlflow.start_run(run_name=name, tags=tags, **nested)


def run_trial(framework: str, model_id: str, trial_label: str, params: dict, framework_dir: Path,
              common: dict, parent_run_id: str, extra_config: dict | None = None) -> dict:
    """Executa/retoma um trial em subprocesso e devolve result.json."""
    import mlflow

    trial_dir = framework_dir / f"trial_{trial_label}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    params = fixed_params(params)
    write_json(trial_dir / "hpo_meta.json", {
        "framework": framework, "model_id": model_id, "trial": str(trial_label),
        "created_at": time.time(), "params": params, "output_dir": str(trial_dir),
    })
    tags = {"framework": framework, "model_id": model_id, "mlflow.parentRunId": parent_run_id}
    run_id_file = trial_dir / "mlflow_run_id.txt"
    with mlflow_run_context(mlflow, run_id_file, f"{model_tag(model_id)}_{framework}_{trial_label}", tags) as run:
        run_id_file.write_text(run.info.run_id, encoding="utf-8")
        result_path = trial_dir / "result.json"
        if not result_path.exists():
            config = common | dict(
                model_id=model_id, params=params, output_dir=str(trial_dir), run_id=run.info.run_id,
                context_label=f"{model_tag(model_id)} / {framework} / trial {trial_label}",
            )
            if extra_config:
                config.update(extra_config)
            print(f"\n[{model_tag(model_id)}] [{framework}] trial {trial_label}: {params}", flush=True)
            code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
            if code and not result_path.exists():
                print(f"Trial {trial_label} falhou; tentando retomar uma vez do checkpoint.", flush=True)
                code = spawn_worker("train", config, trial_dir / "trial_config.json", trial_dir / "worker.log")
            if (trial_dir / "worker.log").is_file():
                mlflow.log_artifact(str(trial_dir / "worker.log"))
            if code and not result_path.exists():
                message = f"Trial {trial_label} falhou; veja {trial_dir / 'worker.log'}"
                try:
                    tail = (trial_dir / "worker.log").read_text(encoding="utf-8", errors="replace")[-3000:].strip()
                except OSError:
                    tail = ""
                if tail:
                    message += f"\nÚltimas linhas do worker.log:\n{tail}"
                raise RuntimeError(message)
        if not (trial_dir / "mlflow_artifacts.done").exists():
            ensure_trial_artifacts_logged(trial_dir)
        return json.loads(result_path.read_text(encoding="utf-8"))


def collect_rows(framework_dir: Path) -> list[dict]:
    rows = []
    for meta_path in sorted(framework_dir.glob("trial_*/hpo_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        result_path = meta_path.parent / "result.json"
        row = dict(meta)
        row["status"] = "complete" if result_path.is_file() else "incomplete"
        if result_path.is_file():
            try:
                row["result"] = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                row["status"] = "invalid_result"
        rows.append(row)
    rows.sort(key=lambda row: float(row.get("created_at") or 0))
    return rows


def summarize_framework(framework: str, model_id: str, framework_dir: Path, wall_seconds: float) -> dict:
    rows = collect_rows(framework_dir)
    complete = [row for row in rows if row.get("result") and math.isfinite(float(row["result"].get("val_rouge_l", math.nan)))]
    best = max(complete, key=lambda row: float(row["result"]["val_rouge_l"])) if complete else None
    curve, running = [], -math.inf
    for row in rows:
        result = row.get("result") or {}
        value = result.get("val_rouge_l")
        if value is not None and math.isfinite(float(value)):
            running = max(running, float(value))
        curve.append(running if running > -math.inf else None)
    return {
        "framework": framework, "model_id": model_id, "modelo": model_tag(model_id),
        "trials": len(rows), "completos": len(complete), "incompletos": len(rows) - len(complete),
        "best_trial": best.get("trial") if best else None,
        "best_val_rouge_l": float(best["result"]["val_rouge_l"]) if best else None,
        "best_final_eval_loss": float(best["result"]["final_eval_loss"]) if best else None,
        "best_params": best.get("params") if best else None,
        "best_output_dir": best.get("output_dir") if best else None,
        "wall_seconds": wall_seconds, "curva_melhor_rouge_l": curve,
    }


def write_trials_csv(rows: list[dict], path: Path) -> None:
    param_keys = sorted({key for row in rows for key in (row.get("params") or {})})
    metric_keys = sorted({key for row in rows for key in (row.get("result") or {})})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "status"] + param_keys + metric_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({"trial": row.get("trial"), "status": row.get("status"),
                             **(row.get("params") or {}), **(row.get("result") or {})})


def test_best(summary: dict, common: dict, framework_run_id: str, skip_test: bool) -> dict:
    if skip_test or not summary.get("best_output_dir"):
        return summary
    test_dir = Path(summary["best_output_dir"])
    test_result = test_dir / "teste_result.json"
    if not test_result.exists():
        config = common | dict(model_id=summary["model_id"], adapter_dir=str(test_dir / "adapter"),
                               output_dir=str(test_dir), run_id=framework_run_id,
                               context_label=f"{model_tag(summary['model_id'])} / {summary['framework']} / teste")
        code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
        if code:
            print("Avaliação de teste falhou; tentando retomar do cache de geração.")
            code = spawn_worker("test", config, test_dir / "test_config.json", test_dir / "test_worker.log")
        if code:
            print(f"Aviso: avaliação de teste falhou; veja {test_dir / 'test_worker.log'}")
    if test_result.exists():
        summary.update({f"test_{k}": v for k, v in json.loads(test_result.read_text(encoding="utf-8")).items()})
    return summary


def finalize_framework(framework: str, model_id: str, framework_dir: Path, common: dict,
                       framework_run, wall_seconds: float, skip_test: bool) -> dict:
    import mlflow

    rows = collect_rows(framework_dir)
    if rows:
        write_trials_csv(rows, framework_dir / "trials.csv")
        mlflow.log_artifact(str(framework_dir / "trials.csv"))
    summary = summarize_framework(framework, model_id, framework_dir, wall_seconds)
    summary = test_best(summary, common, framework_run.info.run_id, skip_test)
    write_json(framework_dir / "summary.json", summary)
    mlflow.log_artifact(str(framework_dir / "summary.json"))
    mlflow.log_metrics({k: v for k, v in summary.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None})
    return summary


def run_optuna(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    import optuna
    from tqdm.auto import tqdm

    study_name = f"{args.nome}-{model_tag(model_id)}-optuna"
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=min(5, args.n_trials))
    study = optuna.create_study(study_name=study_name, storage=common["storage"], direction="maximize",
                                load_if_exists=True, sampler=sampler, pruner=optuna.pruners.NopPruner())
    if not study.trials:
        study.enqueue_trial(BASELINE)

    def objective(trial):
        params = suggest_params(trial)
        extra = {"study_name": study_name, "trial_id": trial._trial_id}
        result = run_trial("optuna", model_id, f"{trial.number:04d}", params, framework_dir,
                           common, parent_run_id, extra)
        trial.set_user_attr("final_eval_loss", result["final_eval_loss"])
        for key, value in numeric_metrics(result).items():
            trial.set_user_attr(key, value)
        return float(result["val_rouge_l"])

    states = optuna.trial.TrialState
    for frozen in [t for t in study.trials if t.state == states.RUNNING]:
        trial = optuna.trial.Trial(study, frozen._trial_id)
        try:
            study.tell(trial, objective(trial))
        except Exception as error:
            print(f"Trial Optuna interrompido {frozen.number} falhou na retomada: {error}")
            study.tell(trial, state=states.FAIL)

    finished = sum(t.state.is_finished() for t in study.trials)
    with tqdm(total=args.n_trials, initial=finished, desc=f"{model_tag(model_id)} optuna", unit="trial") as bar:
        while sum(t.state.is_finished() for t in study.trials) < args.n_trials:
            trial = study.ask()
            try:
                value = objective(trial)
            except Exception as error:
                print(f"Trial Optuna {trial.number} falhou: {error}")
                study.tell(trial, state=states.FAIL)
            else:
                study.tell(trial, value)
            done = sum(t.state.is_finished() for t in study.trials)
            bar.update(done - bar.n)
            complete = [t for t in study.trials if t.state == states.COMPLETE]
            if complete:
                bar.set_postfix(best=f"{max(t.value for t in complete):.4f}")


def run_hyperopt(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    try:
        import hyperopt
        from hyperopt import hp
    except ImportError as error:
        raise ImportError("Instale as dependências com: pip install -r requirements.txt") from error
    import numpy as np
    from tqdm.auto import tqdm

    low, high = SEARCH_SPACE["learning_rate"]["low"], SEARCH_SPACE["learning_rate"]["high"]
    space = {
        "learning_rate": hp.loguniform("learning_rate", math.log(low), math.log(high)),
        "warmup_ratio": hp.choice("warmup_ratio", SEARCH_SPACE["warmup_ratio"]),
    }
    trials_file = framework_dir / "hyperopt_trials.pkl"
    trials = pickle.loads(trials_file.read_bytes()) if trials_file.is_file() else hyperopt.Trials()
    rng = np.random.default_rng(args.seed)

    def objective(params):
        index = max(0, len(trials.trials) - 1)  # o documento do trial atual já entrou em trials.trials
        params = dict(params)
        params["num_train_epochs"] = FIXED_NUM_TRAIN_EPOCHS
        params["learning_rate"] = float(params["learning_rate"])
        params["warmup_ratio"] = float(params["warmup_ratio"])
        try:
            result = run_trial("hyperopt", model_id, f"{index:04d}", params, framework_dir, common, parent_run_id)
        except Exception as error:
            print(f"Trial Hyperopt {index} falhou: {error}", flush=True)
            return {"status": hyperopt.STATUS_FAIL, "exception": str(error)}
        return {"loss": -float(result["val_rouge_l"]), "status": hyperopt.STATUS_OK,
                "metrics": numeric_metrics(result), "params": params}

    with tqdm(total=args.n_trials, initial=len(trials.trials), desc=f"{model_tag(model_id)} hyperopt", unit="trial") as bar:
        while len(trials.trials) < args.n_trials:
            before = len(trials.trials)
            hyperopt.fmin(objective, space=space, algo=hyperopt.tpe.suggest, trials=trials,
                          max_evals=before + 1, rstate=rng, show_progressbar=False, verbose=False)
            trials_file.write_bytes(pickle.dumps(trials))
            bar.update(len(trials.trials) - bar.n)
            losses = [t.get("result", {}).get("loss") for t in trials.trials if t.get("result", {}).get("status") == hyperopt.STATUS_OK]
            if losses:
                bar.set_postfix(best=f"{-min(losses):.4f}")


def ray_trainable(config: dict) -> dict:
    from ray import tune

    static = json.loads(config["_static_json"])
    params = {
        "num_train_epochs": FIXED_NUM_TRAIN_EPOCHS,
        "learning_rate": float(config["learning_rate"]),
        "warmup_ratio": float(config["warmup_ratio"]),
    }
    try:
        trial_id = tune.get_context().get_trial_id()
    except Exception:
        trial_id = str(int(time.time() * 1000))
    result = run_trial("ray", static["model_id"], trial_id, params, Path(static["framework_dir"]),
                       static["common"], static["parent_run_id"])
    return numeric_metrics(result)


def run_ray(model_id: str, args, framework_dir: Path, common: dict, parent_run_id: str) -> None:
    try:
        import ray
        import ray.train
        from ray import tune
    except ImportError as error:
        raise ImportError("Instale as dependências com: pip install -r requirements.txt") from error
    from tqdm.auto import tqdm
    import threading

    low, high = SEARCH_SPACE["learning_rate"]["low"], SEARCH_SPACE["learning_rate"]["high"]
    static = {"model_id": model_id, "framework_dir": str(framework_dir), "common": common,
              "parent_run_id": parent_run_id}
    param_space = {
        "learning_rate": tune.loguniform(low, high),
        "warmup_ratio": tune.choice(SEARCH_SPACE["warmup_ratio"]),
        "_static_json": json.dumps(static),
    }
    if not ray.is_initialized():
        runtime_env = {"env_vars": dict(OFFLINE_ENV)} if common.get("offline", True) else None
        ray.init(include_dashboard=False, log_to_driver=False, ignore_reinit_error=True, runtime_env=runtime_env)
    storage_root = framework_dir / "ray_results"
    storage_root.mkdir(parents=True, exist_ok=True)
    experiment_name = f"{args.nome}-{model_tag(model_id)}-ray"
    experiment_dir = storage_root / experiment_name
    def completed_results() -> int:
        return len(list(framework_dir.glob("trial_*/result.json")))

    stop_progress = threading.Event()
    progress = tqdm(total=args.n_trials, initial=min(completed_results(), args.n_trials),
                    desc=f"{model_tag(model_id)} ray", unit="trial")

    def poll_progress() -> None:
        while not stop_progress.wait(10):
            done = min(completed_results(), args.n_trials)
            if done > progress.n:
                progress.update(done - progress.n)

    progress_thread = threading.Thread(target=poll_progress, daemon=True)
    progress_thread.start()
    try:
        if experiment_dir.is_dir() and any(experiment_dir.iterdir()):
            try:
                tuner = tune.Tuner.restore(str(experiment_dir), trainable=ray_trainable,
                                           resume_unfinished=True, restart_errored=True)
            except Exception as error:
                print(f"Aviso: não foi possível restaurar o experimento Ray ({error}); criando novo.")
                tuner = None
        else:
            tuner = None
        if tuner is None:
            tuner = tune.Tuner(
                ray_trainable,
                param_space=param_space,
                tune_config=tune.TuneConfig(metric="val_rouge_l", mode="max",
                                            num_samples=args.n_trials, max_concurrent_trials=1,
                                            trial_dirname_creator=lambda trial: f"t{str(trial.trial_id).replace('_', '-')}"[:60]),
                run_config=tune.RunConfig(name=experiment_name, storage_path=str(storage_root), verbose=0),
            )
        tuner.fit()
        done = min(completed_results(), args.n_trials)
        if done > progress.n:
            progress.update(done - progress.n)
    finally:
        stop_progress.set()
        progress_thread.join(timeout=2)
        progress.close()


def write_comparison(summaries: list[dict], output: Path) -> None:
    write_json(output / "comparacao_frameworks.json", summaries)
    keys = sorted({key for row in summaries for key in row if key not in {"best_params", "curva_melhor_rouge_l"}})
    with (output / "comparacao_frameworks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + ["best_params"], extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            writer.writerow(row | {"best_params": json.dumps(row.get("best_params"), ensure_ascii=False)})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in summaries:
        curve = row.get("curva_melhor_rouge_l") or []
        label = f"{row['modelo']} / {row['framework']}"
        ax.plot(range(1, len(curve) + 1), [math.nan if v is None else v for v in curve], marker="o", label=label)
    ax.set(xlabel="trial", ylabel="melhor ROUGE-L validação", title="Optuna × Hyperopt × Ray Tune")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparacao_frameworks.png", dpi=130)
    plt.close(fig)

    latency_rows = [row for row in summaries if row.get("test_gen_tokens_per_second_mean") is not None]
    if latency_rows:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [f"{row['modelo']}\n{row['framework']}" for row in latency_rows]
        values = [row["test_gen_tokens_per_second_mean"] for row in latency_rows]
        ax.bar(labels, values, color="#2563eb")
        ax.set(ylabel="tokens/s médio no teste", title="Velocidade de geração por modelo e framework")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / "tokens_por_segundo.png", dpi=130)
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nome", default="cmp-frameworks-mcs2-e3", help="Nome da saída em ./saida/<nome>.")
    parser.add_argument("--dataset", type=Path, help="XLSX já preparado. Padrão: baixar em ./dados_multiclinsum2.")
    parser.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "dados_multiclinsum2")
    parser.add_argument("--output-root", type=Path, default=PACKAGE_DIR / "saida")
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    parser.add_argument("--model-ids", default=DEFAULT_MODELS)
    parser.add_argument("--lang", help="Filtra o XLSX por idioma, por exemplo pt para português.")
    parser.add_argument("--n-trials", type=int, default=12, help="Trials por framework e por modelo.")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--save-steps", type=int, default=10, help="Passos entre checkpoints retomáveis do treino.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--rouge-samples", type=int, default=64)
    parser.add_argument("--test-samples", type=int, default=200)
    parser.add_argument("--eval-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment-name", default="ada-comparacao-frameworks")
    parser.add_argument("--tracking-uri", help="Padrão: SQLite em ./saida/<nome>/mlflow.db.")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--gpu", help="Índice da GPU (CUDA_VISIBLE_DEVICES).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline", action="store_true",
                        help="Padrão: usa só modelos no cache do Hugging Face e dataset local.")
    parser.add_argument("--online", action="store_true",
                        help="Permite baixar modelos/dataset e desliga o modo offline.")
    args = parser.parse_args(argv)
    if not NOME_VALIDO.match(args.nome):
        parser.error("--nome deve ter só letras, números, ponto, hífen ou sublinhado.")
    args.framework_list = [x.strip() for x in args.frameworks.split(",") if x.strip()]
    unknown = sorted(set(args.framework_list) - set(FRAMEWORKS))
    if unknown or not args.framework_list:
        parser.error(f"Frameworks inválidos: {unknown or 'vazio'}. Use {','.join(FRAMEWORKS)}.")
    args.model_list = [x.strip() for x in args.model_ids.split(",") if x.strip()]
    if not args.model_list:
        parser.error("--model-ids vazio.")
    if args.n_trials < 1 or args.max_length < 1 or args.rouge_samples < 1 or args.test_samples < 1 or args.save_steps < 1:
        parser.error("n-trials, max-length, save-steps, rouge-samples e test-samples devem ser positivos.")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    apply_offline_mode(not args.online)
    dataset = args.dataset.expanduser().resolve() if args.dataset else ensure_dataset(args.data_dir.expanduser().resolve())
    output = (args.output_root / args.nome).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    previous_config = output / "comparativo_config.json"
    if previous_config.is_file():
        try:
            previous = json.loads(previous_config.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        if previous.get("fixed_num_train_epochs") != FIXED_NUM_TRAIN_EPOCHS:
            raise SystemExit(
                f"{output} já contém uma execução com épocas variáveis ou outra configuração. "
                f"Para não misturar os resultados, use um novo --nome, por exemplo "
                f"{args.nome}-e3, ou mova/apague a pasta antiga."
            )
        if previous.get("lang") != args.lang:
            raise SystemExit(
                f"{output} já contém uma execução com lang={previous.get('lang')!r}. "
                "Para não misturar idiomas, use outro --nome ou repita o mesmo --lang."
            )
    train, val, test = load_splits(dataset, args.eval_ratio, args.test_ratio, args.split_seed, args.lang)
    spec = {
        "dataset": str(dataset), "lang": args.lang, "frameworks": args.framework_list, "model_ids": args.model_list,
        "n_trials_por_framework_modelo": args.n_trials, "max_length": args.max_length,
        "save_steps": args.save_steps,
        "split": {"treino": len(train), "validacao": len(val), "teste": len(test)},
        "search_space": SEARCH_SPACE, "fixed_num_train_epochs": FIXED_NUM_TRAIN_EPOCHS,
        "objective": "maximize val_rouge_l",
        "latency_metrics": ["ttft_seconds", "ttlt_seconds", "tpot_seconds", "tokens_per_second"],
        "offline": not args.online, "output_dir": str(output),
    }
    if args.dry_run:
        print(json.dumps(spec, ensure_ascii=False, indent=2))
        return

    import mlflow

    write_json(output / "comparativo_config.json", spec)
    tracking_uri, _ = configure_tracking(output, args.experiment_name, args.tracking_uri)
    storage = sqlite_uri(output / "optuna-comparativo.db")
    common = dict(dataset=str(dataset), lang=args.lang, eval_ratio=args.eval_ratio, test_ratio=args.test_ratio,
                  split_seed=args.split_seed, seed=args.seed, max_length=args.max_length, save_steps=args.save_steps,
                  max_new_tokens=args.max_new_tokens, rouge_samples=args.rouge_samples,
                  test_samples=args.test_samples, pruner="none", storage=storage, tracking_uri=tracking_uri,
                  script_path=str(Path(__file__).resolve()), offline=not args.online)
    parent_file = output / "mlflow_run_id.txt"
    summaries = []
    with mlflow_run_context(mlflow, parent_file, args.nome, {"comparacao": "optuna_hyperopt_ray"}) as parent:
        parent_file.write_text(parent.info.run_id, encoding="utf-8")
        mlflow.log_dict(spec, "comparativo_config.json")
        mlflow.log_artifact(str(dataset), artifact_path="dataset")
        for model_id in args.model_list:
            for framework in args.framework_list:
                model_dir = output / model_tag(model_id)
                framework_dir = model_dir / framework
                framework_dir.mkdir(parents=True, exist_ok=True)
                run_file = framework_dir / "mlflow_run_id.txt"
                tags = {"framework": framework, "model_id": model_id, "mlflow.parentRunId": parent.info.run_id}
                started = time.perf_counter()
                with mlflow_run_context(mlflow, run_file, f"{model_tag(model_id)}_{framework}", tags) as framework_run:
                    run_file.write_text(framework_run.info.run_id, encoding="utf-8")
                    print(f"\n===== modelo={model_id} framework={framework} =====", flush=True)
                    try:
                        if framework == "optuna":
                            run_optuna(model_id, args, framework_dir, common, framework_run.info.run_id)
                        elif framework == "hyperopt":
                            run_hyperopt(model_id, args, framework_dir, common, framework_run.info.run_id)
                        else:
                            run_ray(model_id, args, framework_dir, common, framework_run.info.run_id)
                        summary = finalize_framework(framework, model_id, framework_dir, common, framework_run,
                                                     time.perf_counter() - started, args.skip_test)
                    except Exception as error:
                        summary = summarize_framework(framework, model_id, framework_dir, time.perf_counter() - started)
                        summary["error"] = str(error)[:1000]
                        write_json(framework_dir / "summary.json", summary)
                        print(f"ERRO: {framework}/{model_id}: {error}", flush=True)
                    summaries.append(summary)
        write_comparison(summaries, output)
        for name in ("comparacao_frameworks.json", "comparacao_frameworks.csv", "comparacao_frameworks.png",
                     "tokens_por_segundo.png"):
            path = output / name
            if path.is_file():
                mlflow.log_artifact(str(path))
    print(f"\nComparativo gravado em {output}")
    print(f"MLflow: mlflow ui --backend-store-uri sqlite:///{output / 'mlflow.db'}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] in {"--train-worker", "--test-worker"}:
        worker_main(sys.argv[1], sys.argv[2])
    else:
        main()
