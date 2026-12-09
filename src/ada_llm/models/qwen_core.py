"""Carregamento do Qwen 3.5 e geração de respostas com Unsloth."""

# Unsloth precisa ser importado antes de torch, transformers, peft e trl.
from unsloth import FastLanguageModel

import torch

from ada_llm.data.data_clean import make_messages
from ada_llm.models.precision import precision_dtype, precision_kwargs, use_bfloat16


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


def load_model(model_name: str, max_length: int, seed: int):
    if not torch.cuda.is_available():
        raise RuntimeError("Este treino requer uma GPU NVIDIA com CUDA.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_length,
        dtype=precision_dtype(),
        load_in_4bit=True,
        load_in_16bit=False,
        full_finetuning=False,
        text_only=True,
    )
    _ensure_generation_architecture(model)
    model = FastLanguageModel.get_peft_model(
        model,
        r=12, # adaptar para a rtx 5090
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


@torch.inference_mode()
def generate_answer(model, tokenizer, question: str, max_new_tokens: int = 160, return_timing: bool = False):
    import time
    from transformers.generation.streamers import BaseStreamer

    prompt = tokenizer.apply_chat_template(
        make_messages(question),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = inputs.to(model.device)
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
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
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


def generate_previews(model, tokenizer, examples) -> list[dict[str, str]]:
    FastLanguageModel.for_inference(model)
    model.eval()
    return [
        {
            "question": example["Question"],
            "reference": example["Answer"],
            "prediction": generate_answer(model, tokenizer, example["Question"]),
        }
        for example in examples
    ]


