"""Escolha de precisão de treino/inferência conforme a GPU."""

import torch


def use_bfloat16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return bool(torch.cuda.is_bf16_supported())
    return major >= 8


def precision_dtype():
    return torch.bfloat16 if use_bfloat16() else torch.float16


def precision_kwargs() -> dict[str, bool]:
    bf16 = use_bfloat16()
    return {"bf16": bf16, "fp16": not bf16}
