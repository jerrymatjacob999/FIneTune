"""Model and tokenizer loading, with optional 4-bit quantization and LoRA."""

from __future__ import annotations

from typing import Any


def _dtype_kwarg() -> str:
    """`torch_dtype` was renamed to `dtype` in transformers 4.56."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def _dtype(name: str | None):
    import torch

    from .device import auto_dtype

    if name in (None, "auto"):
        return auto_dtype()
    return getattr(torch, name)


def load_tokenizer(model_cfg: dict[str, Any]):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_cfg["name_or_path"], trust_remote_code=model_cfg.get("trust_remote_code", False)
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model(model_cfg: dict[str, Any], lora_cfg: dict[str, Any] | None = None):
    """Load the base model; wrap it with LoRA adapters if ``lora_cfg`` is given."""
    from transformers import AutoModelForCausalLM

    dtype = _dtype(model_cfg.get("torch_dtype"))
    kwargs: dict[str, Any] = {
        _dtype_kwarg(): dtype,
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
    }
    if model_cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = model_cfg["attn_implementation"]
    if model_cfg.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_cfg["name_or_path"], **kwargs)

    if lora_cfg is None:
        return model

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if model_cfg.get("load_in_4bit"):
        model = prepare_model_for_kbit_training(model)
    peft_cfg = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model


def load_for_inference(base: str, adapter: str | None = None, merge: bool = False):
    """Load a base model and optionally attach (and merge) a trained LoRA adapter."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, **{_dtype_kwarg(): _dtype("auto")})
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return model
