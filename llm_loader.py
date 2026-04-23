"""
llm_loader.py
-------------
Loads a local HuggingFace model for use as an LLM.

First run  : downloads the model from HuggingFace Hub into ./hf_model_cache/
Later runs : loads directly from the local cache (no internet required).

Recommended models for this NCU Regulation Q&A project:
  - Qwen/Qwen2.5-3B-Instruct   (default, ~6 GB, 32K context, best balance)
  - microsoft/Phi-3.5-mini-instruct  (~7 GB, 128K context, great for long docs)
  - Qwen/Qwen2.5-1.5B-Instruct (~3 GB, faster, slightly lower quality)
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Any

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_CACHE_DIR = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "hf_model_cache")
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "Qwen2.5-3B-Instruct")
MAX_NEW_TOKENS = 512
# ─────────────────────────────────────────────────────────────────────────────

_llm_instance = None  # singleton – load once per process
_tokenizer = None  # exposed so callers can use apply_chat_template
_raw_pipeline = None  # raw HuggingFace pipeline (not LangChain-wrapped)


def load_local_llm(model_id: str = MODEL_ID) -> Any:
    """
    Return a local HuggingFace text-generation pipeline.

    The model is downloaded on first call and cached at MODEL_CACHE_DIR.
    Subsequent calls (even across restarts) load from the local cache.
    """
    global _llm_instance, _tokenizer, _raw_pipeline
    if _llm_instance is not None:
        return _llm_instance

    # Force GPU if FORCE_GPU env var is set
    force_gpu = os.getenv("FORCE_GPU", "").lower() in {"1", "true", "yes"}
    use_cuda = torch.cuda.is_available() or force_gpu

    if force_gpu and not torch.cuda.is_available():
        print("[!] WARNING: FORCE_GPU=1 but CUDA not available. Falling back to CPU.")
        use_cuda = False

    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32

    if use_cuda:
        # Maximize GPU throughput on modern NVIDIA GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()  # Clear GPU memory before loading
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

    # Priority order:
    # 1) LOCAL_QWEN_PATH env var
    # 2) ./Qwen2.5-3B-Instruct in this project
    # 3) HuggingFace cache / online fallback
    env_local_path = os.getenv("LOCAL_QWEN_PATH", "").strip()
    candidate_local_path = env_local_path or LOCAL_MODEL_DIR
    local_has_files = (
        os.path.isdir(candidate_local_path)
        and os.path.exists(os.path.join(candidate_local_path, "config.json"))
        and (
            os.path.exists(os.path.join(
                candidate_local_path, "tokenizer.json"))
            or os.path.exists(os.path.join(candidate_local_path, "tokenizer_config.json"))
        )
    )

    print(f"[Loading] model '{model_id}' ...")

    model_source = model_id
    tokenizer_source = model_id
    tokenizer_kwargs = {"cache_dir": MODEL_CACHE_DIR}
    model_kwargs = {
        "cache_dir": MODEL_CACHE_DIR,
        "dtype": dtype,
    }

    if local_has_files:
        model_source = candidate_local_path
        tokenizer_source = candidate_local_path
        tokenizer_kwargs = {"local_files_only": True}
        model_kwargs = {
            "dtype": dtype,
            "local_files_only": True,
        }
        print(f"   (using local model folder: '{candidate_local_path}')")
    elif os.path.exists(os.path.join(MODEL_CACHE_DIR, "models--" + model_id.replace("/", "--"))):
        print("   (found in local cache - no download needed)")
    else:
        print(f"   First run: downloading to '{MODEL_CACHE_DIR}' ...")

    _tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        **tokenizer_kwargs,
    )

    # Ensure model is loaded on GPU with full optimization
    model_kwargs["device_map"] = "auto"  # Always use auto device mapping
    if torch.cuda.is_available():
        # Use FP16 for memory efficiency
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    model.eval()

    # Keep generation defaults in one place to avoid generation_config warnings.
    gen_cfg = model.generation_config
    if gen_cfg is not None:
        gen_cfg.do_sample = False
        gen_cfg.repetition_penalty = 1.1
        gen_cfg.max_new_tokens = MAX_NEW_TOKENS

    _raw_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=_tokenizer,
        return_full_text=False,   # only return the newly generated tokens
    )

    _llm_instance = _raw_pipeline

    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[OK] Model loaded on CUDA GPU: {gpu_name}.\n")
    else:
        print(f"[OK] Model loaded on {device.upper()}.\n")
    return _llm_instance


def get_tokenizer():
    """Return the loaded tokenizer (call load_local_llm first)."""
    return _tokenizer


def get_raw_pipeline():
    """Return the raw HuggingFace pipeline (call load_local_llm first)."""
    return _raw_pipeline
