from __future__ import annotations
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .gguf_engine import (
    _SPLIT_GGUF_RE,
    _is_auxiliary_gguf,
    check_gguf_dir_complete,
    find_llama_server_binary,
    find_mmproj_gguf,
    infer_gguf_quant_tag,
    read_local_gguf_specs,
)


USER_AGENT = "DK-NEURO-ModelManager/2.0"

# Verified, open-access (non-gated) curated catalog of Hugging Face & GitHub models
CURATED_MODELS: List[Dict[str, Any]] = [
    {
        "id": "qwen4-35b-a3b-gguf",
        "legacy_aliases": ["qwen4", "qwen4-35b", "qwen4-35b-a3b"],
        "name": "Qwen4-35B-A3B (GGUF · UD-Q4_K_XL)",
        "publisher": "Qwen / Unsloth",
        "source": "hf",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
        "gguf_quant": "UD-Q4_K_XL",
        "verified": True,
        "arch_family": "Hybrid MoE (GGUF)",
        "engine_type": "gguf",
        "params_total_b": 35.0,
        "params_active_b": 3.8,
        "params_effective_b": 56.8,
        "layers": 41,
        "d_model": 2048,
        "d_ff": 512,
        "n_heads": 16,
        "n_kv_heads": 2,
        "n_experts": 256,
        "top_k_experts": 8,
        "context_len": 1048576,
        "vocab_size": 248320,
        "format": "GGUF · UD-Q4_K_XL + Vision",
        "disk_gb": 37.14,
        "ram_gb": 28.0,
        "est_tok_s_m4": 48.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi", "Code"],
        "tags": ["gguf", "moe", "qwen4", "vision", "engram", "1m-context", "flagship"],
        "supports_vision": True,
        "summary": "Флагманский мультимодальный гибрид Qwen4 (3:1 Gated DeltaNet + Sparse Attention, 256 экспертов Top-8, 35B MoE + 20B Engram на CPU/mmap + Vision-проектор mmproj-BF16, контекст 1M). Работает на Apple Metal GPU (~48 tok/s).",
        "features_3d": ["GGUF Metal GPU", "Vision ViT + mmproj", "Real Top-8 Logprobs", "256E Hybrid MoE", "Engram CPU/mmap", "GQA 8×", "RoPE 1M", "RAG & KV-Cache"],
    },
    {
        "id": "qwen3-30b-a3b",
        "legacy_aliases": ["qwen3", "qwen_moe"],
        "name": "Qwen3-30B-A3B-Instruct-2507",
        "publisher": "Qwen (Alibaba)",
        "source": "hf",
        "repo_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen3-30B-A3B-Instruct-2507",
        "verified": True,
        "arch_family": "MoE",
        "engine_type": "qwen_moe",
        "params_total_b": 30.5,
        "params_active_b": 3.3,
        "layers": 48,
        "d_model": 2048,
        "d_ff": 768,
        "n_heads": 32,
        "n_kv_heads": 4,
        "n_experts": 128,
        "top_k_experts": 8,
        "context_len": 262144,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 61.1,
        "ram_gb": 61.5,
        "est_tok_s_m4": 8.5,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi"],
        "tags": ["moe", "flagship", "bilingual", "128-experts"],
        "summary": "Флагманская MoE-модель: 48 линейных слоёв, 128 SwiGLU-экспертов (Top-8), GQA 32Q→4KV с QK-Norm и RoPE θ=10⁷. Идеальна для изучения маршрутизации MoE.",
        "features_3d": ["Attention + Sinks", "GQA + QK-Norm", "RoPE", "128E MoE Atlas", "SwiGLU", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "inkling-2-mini",
        "legacy_aliases": ["inkling2", "inkling"],
        "name": "Inkling-2-Mini (Looped 3×12)",
        "publisher": "Thinking Machines",
        "source": "hf",
        "repo_id": "thinkingmachines/Inkling-2-Mini",
        "github_repo": "thinking-machines-lab/tinker",
        "local_dir": "Inkling-2-Mini",
        "verified": True,
        "arch_family": "Looped MoE",
        "engine_type": "inkling2",
        "params_total_b": 26.4,
        "params_active_b": 3.4,
        "params_effective_b": 5.4,
        "layers": 48,
        "physical_layers": 24,
        "d_model": 2304,
        "d_ff": 1152,
        "n_heads": 24,
        "n_kv_heads": 8,
        "n_experts": 128,
        "top_k_experts": 8,
        "context_len": 1048576,
        "vocab_size": 200058,
        "format": "NVFP4/MXFP8 → BF16",
        "disk_gb": 18.25,
        "ram_gb": 50.0,
        "est_tok_s_m4": 4.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Code"],
        "tags": ["looped", "moe", "1m-context", "flagship"],
        "summary": "Циклическая архитектура: 6 вход + 3×12 рециркулирующих слоёв (MessageGate) + 6 выход = 48 логических проходов. Контекст до 1M, Hybrid SWA 1024 + Global, Attention Residuals.",
        "features_3d": ["Looped 3×12 + MessageGate", "Hybrid SWA/Global", "128E Softcapped SwiGLU", "Attention + Sinks", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "qwen3-0.6b",
        "legacy_aliases": [],
        "name": "Qwen3-0.6B",
        "publisher": "Qwen (Alibaba)",
        "source": "hf",
        "repo_id": "Qwen/Qwen3-0.6B",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen3-0.6B",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 0.6,
        "params_active_b": 0.6,
        "layers": 28,
        "d_model": 1024,
        "d_ff": 3072,
        "n_heads": 16,
        "n_kv_heads": 8,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 40960,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 1.52,
        "ram_gb": 1.8,
        "est_tok_s_m4": 45.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi"],
        "tags": ["dense", "small", "fast", "bilingual"],
        "summary": "Ультракомпактная Dense-модель (1.5 ГБ): скачивается за секунды, работает на 40+ tok/s. Отлична для быстрого сравнения Dense SwiGLU vs MoE в 3D-лаборатории.",
        "features_3d": ["Attention + Sinks", "GQA + QK-Norm", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "gh-qwen3-1.7b",
        "legacy_aliases": [],
        "name": "Qwen3-1.7B (GitHub QwenLM)",
        "publisher": "QwenLM (GitHub)",
        "source": "github",
        "repo_id": "Qwen/Qwen3-1.7B",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen3-1.7B",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 1.7,
        "params_active_b": 1.7,
        "layers": 28,
        "d_model": 2048,
        "d_ff": 6144,
        "n_heads": 16,
        "n_kv_heads": 8,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 40960,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 3.44,
        "ram_gb": 4.0,
        "est_tok_s_m4": 32.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi"],
        "tags": ["github", "dense", "small", "fast"],
        "summary": "Официальный релиз из репозитория GitHub QwenLM/Qwen3: 28 слоёв, QK-Norm, GQA 16Q/8KV, 3.4 ГБ. Быстрый и чистый баланс качества и скорости.",
        "features_3d": ["Attention + Sinks", "GQA + QK-Norm", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "gh-deepseek-r1-1.5b",
        "legacy_aliases": [],
        "name": "DeepSeek-R1-Distill-Qwen-1.5B (GitHub)",
        "publisher": "DeepSeek AI (GitHub)",
        "source": "github",
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "github_repo": "deepseek-ai/DeepSeek-R1",
        "local_dir": "DeepSeek-R1-Distill-Qwen-1.5B",
        "verified": True,
        "arch_family": "Reasoning",
        "engine_type": "universal_hf",
        "params_total_b": 1.5,
        "params_active_b": 1.5,
        "layers": 28,
        "d_model": 1536,
        "d_ff": 8960,
        "n_heads": 12,
        "n_kv_heads": 2,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 131072,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 3.55,
        "ram_gb": 4.1,
        "est_tok_s_m4": 35.0,
        "license": "MIT",
        "languages": ["RU", "EN", "Math"],
        "tags": ["github", "reasoning", "small", "fast"],
        "summary": "Компактная модель рассуждений из проекта GitHub deepseek-ai/DeepSeek-R1: генерирует явные цепочки мыслей <think>, агрессивное GQA 12Q→2KV (экономия KV-кеша 6×).",
        "features_3d": ["Attention + Sinks", "GQA 6×", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "smollm2-1.7b",
        "legacy_aliases": [],
        "name": "SmolLM2-1.7B-Instruct",
        "publisher": "HuggingFaceTB",
        "source": "hf",
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "github_repo": "huggingface/smollm",
        "local_dir": "SmolLM2-1.7B-Instruct",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 1.7,
        "params_active_b": 1.7,
        "layers": 24,
        "d_model": 2048,
        "d_ff": 8192,
        "n_heads": 32,
        "n_kv_heads": 32,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 8192,
        "vocab_size": 49152,
        "format": "BF16 Safetensors",
        "disk_gb": 3.42,
        "ram_gb": 3.9,
        "est_tok_s_m4": 34.0,
        "license": "Apache 2.0",
        "languages": ["EN"],
        "tags": ["dense", "small", "fast", "mha"],
        "summary": "Классический Multi-Head Attention (32Q/32KV без сжатия GQA) от HuggingFaceTB — идеально для сравнения расхода KV-Cache с современными GQA-моделями.",
        "features_3d": ["MHA 32Q/32KV", "Attention + Sinks", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "Fault Lab"],
    },
    {
        "id": "phi-4-mini",
        "legacy_aliases": [],
        "name": "Phi-4-mini-instruct",
        "publisher": "Microsoft",
        "source": "hf",
        "repo_id": "microsoft/Phi-4-mini-instruct",
        "github_repo": "microsoft/PhiCookBook",
        "local_dir": "Phi-4-mini-instruct",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 3.8,
        "params_active_b": 3.8,
        "layers": 32,
        "d_model": 3072,
        "d_ff": 8192,
        "n_heads": 24,
        "n_kv_heads": 8,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 131072,
        "vocab_size": 200064,
        "format": "BF16 Safetensors",
        "disk_gb": 7.68,
        "ram_gb": 8.4,
        "est_tok_s_m4": 22.0,
        "license": "MIT",
        "languages": ["RU", "EN", "Math", "Code"],
        "tags": ["dense", "reasoning", "code", "128k"],
        "summary": "Модель Microsoft на 3.8B с огромным словарём 200K и контекстом 128K. Сильна в математике, логике и структурированных ответах.",
        "features_3d": ["Attention + Sinks", "GQA 24Q/8KV", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache"],
    },
    {
        "id": "qwen3-4b",
        "legacy_aliases": [],
        "name": "Qwen3-4B",
        "publisher": "Qwen (Alibaba)",
        "source": "hf",
        "repo_id": "Qwen/Qwen3-4B",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen3-4B",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 4.0,
        "params_active_b": 4.0,
        "layers": 36,
        "d_model": 2560,
        "d_ff": 9728,
        "n_heads": 32,
        "n_kv_heads": 8,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 40960,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 8.06,
        "ram_gb": 8.8,
        "est_tok_s_m4": 21.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi"],
        "tags": ["dense", "bilingual", "fast"],
        "summary": "Глубокая 36-слойная Dense-модель с QK-Norm и GQA 32Q/8KV. Отличный русский язык, ~20+ tok/s на Apple Silicon.",
        "features_3d": ["Attention + Sinks", "GQA + QK-Norm", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
    {
        "id": "olmoe-1b-7b",
        "legacy_aliases": [],
        "name": "OLMoE-1B-7B-0125-Instruct",
        "publisher": "AllenAI (AI2)",
        "source": "hf",
        "repo_id": "allenai/OLMoE-1B-7B-0125-Instruct",
        "github_repo": "allenai/OLMoE",
        "local_dir": "OLMoE-1B-7B-0125-Instruct",
        "verified": True,
        "arch_family": "MoE",
        "engine_type": "universal_hf",
        "params_total_b": 6.9,
        "params_active_b": 1.3,
        "layers": 16,
        "d_model": 2048,
        "d_ff": 1024,
        "n_heads": 16,
        "n_kv_heads": 16,
        "n_experts": 64,
        "top_k_experts": 8,
        "context_len": 4096,
        "vocab_size": 50304,
        "format": "BF16 Safetensors",
        "disk_gb": 13.84,
        "ram_gb": 14.5,
        "est_tok_s_m4": 24.0,
        "license": "Apache 2.0",
        "languages": ["EN"],
        "tags": ["moe", "open-science", "64-experts", "github"],
        "summary": "Полностью открытая научная MoE-модель от AllenAI: 16 слоёв, 64 эксперта (Top-8), всего 1.3B активных параметров на токен + QK-Norm.",
        "features_3d": ["Attention + Sinks", "QK-Norm", "RoPE", "64E MoE Atlas", "Residual Δh + DLA", "Logit Lens", "Fault Lab"],
    },
    {
        "id": "deepseek-r1-qwen-7b",
        "legacy_aliases": [],
        "name": "DeepSeek-R1-Distill-Qwen-7B",
        "publisher": "DeepSeek AI",
        "source": "hf",
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "github_repo": "deepseek-ai/DeepSeek-R1",
        "local_dir": "DeepSeek-R1-Distill-Qwen-7B",
        "verified": True,
        "arch_family": "Reasoning",
        "engine_type": "universal_hf",
        "params_total_b": 7.6,
        "params_active_b": 7.6,
        "layers": 28,
        "d_model": 3584,
        "d_ff": 18944,
        "n_heads": 28,
        "n_kv_heads": 4,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 131072,
        "vocab_size": 152064,
        "format": "BF16 Safetensors",
        "disk_gb": 15.24,
        "ram_gb": 16.0,
        "est_tok_s_m4": 15.0,
        "license": "MIT",
        "languages": ["RU", "EN", "Math"],
        "tags": ["reasoning", "dense", "128k"],
        "summary": "Дистилляция DeepSeek-R1 в Qwen-7B: пошаговые рассуждения, широкий FFN 18 944 нейронов, GQA 28Q/4KV (экономия KV-Cache 7×).",
        "features_3d": ["Attention + Sinks", "GQA 7×", "RoPE", "Dense SwiGLU (18.9K)", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache"],
    },
    {
        "id": "qwen2.5-coder-7b",
        "legacy_aliases": [],
        "name": "Qwen2.5-Coder-7B-Instruct",
        "publisher": "Qwen (Alibaba)",
        "source": "hf",
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "github_repo": "QwenLM/Qwen2.5-Coder",
        "local_dir": "Qwen2.5-Coder-7B-Instruct",
        "verified": True,
        "arch_family": "Code",
        "engine_type": "universal_hf",
        "params_total_b": 7.6,
        "params_active_b": 7.6,
        "layers": 28,
        "d_model": 3584,
        "d_ff": 18944,
        "n_heads": 28,
        "n_kv_heads": 4,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 131072,
        "vocab_size": 152064,
        "format": "BF16 Safetensors",
        "disk_gb": 15.24,
        "ram_gb": 16.0,
        "est_tok_s_m4": 15.0,
        "license": "Apache 2.0",
        "languages": ["Code", "RU", "EN"],
        "tags": ["code", "dense", "128k"],
        "summary": "Специализированная модель для кода (Python, TS, C++, SQL) на 7.6B с контекстом 128K и широким SwiGLU-слоем 18 944D.",
        "features_3d": ["Attention + Sinks", "GQA 7×", "RoPE", "Dense SwiGLU (18.9K)", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache"],
    },
    {
        "id": "qwen3-8b",
        "legacy_aliases": [],
        "name": "Qwen3-8B",
        "publisher": "Qwen (Alibaba)",
        "source": "hf",
        "repo_id": "Qwen/Qwen3-8B",
        "github_repo": "QwenLM/Qwen3",
        "local_dir": "Qwen3-8B",
        "verified": True,
        "arch_family": "Dense",
        "engine_type": "universal_hf",
        "params_total_b": 8.2,
        "params_active_b": 8.2,
        "layers": 36,
        "d_model": 4096,
        "d_ff": 12288,
        "n_heads": 32,
        "n_kv_heads": 8,
        "n_experts": 0,
        "top_k_experts": 0,
        "context_len": 40960,
        "vocab_size": 151936,
        "format": "BF16 Safetensors",
        "disk_gb": 16.40,
        "ram_gb": 17.5,
        "est_tok_s_m4": 14.0,
        "license": "Apache 2.0",
        "languages": ["RU", "EN", "Multi"],
        "tags": ["dense", "bilingual", "flagship"],
        "summary": "Сильная 8.2B Dense-модель нового поколения (36 слоёв, 4096D, QK-Norm). Отличный эталон Dense-архитектуры для сравнения с Qwen3-30B-A3B.",
        "features_3d": ["Attention + Sinks", "GQA + QK-Norm", "RoPE", "Dense SwiGLU Clusters", "Residual Δh + DLA", "Logit Lens", "RAG & KV-Cache", "Fault Lab"],
    },
]

# Required / useful files to download from a Hugging Face or GitHub model repository
HF_KEEP_EXTENSIONS = (".safetensors", ".json", ".model", ".txt", ".tiktoken")
HF_SKIP_PATTERNS = ("original/", "onnx/", "openvino/", "flax_", "tf_", ".gguf")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip()).strip("-").lower()
    return s[:64] or "custom-model"


def _http_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 12) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_text(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 10) -> str:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def is_model_dir_ready(d: Path) -> bool:
    """Checks whether a local Hugging Face / GitHub / GGUF checkpoint directory is complete and loadable."""
    if not d.exists() or not d.is_dir():
        return False
    if any(True for _ in d.rglob("*.incomplete")) or any(True for _ in d.rglob("*.part")):
        return False

    # GGUF checkpoint support (single or multi-shard split .gguf)
    if check_gguf_dir_complete(d):
        return True

    if not (d / "config.json").exists():
        return False
    has_tok = any(
        (d / fn).exists()
        for fn in ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")
    )
    if not has_tok:
        return False

    idx_safe = d / "model.safetensors.index.json"
    if idx_safe.exists():
        try:
            idx_data = json.loads(idx_safe.read_text(encoding="utf-8"))
            shards = set(idx_data.get("weight_map", {}).values())
            return bool(shards) and all((d / s).exists() and (d / s).stat().st_size > 1024 for s in shards)
        except Exception:
            return False

    single_safe = d / "model.safetensors"
    if single_safe.exists() and single_safe.stat().st_size > 1024 * 1024:
        return True

    idx_bin = d / "pytorch_model.bin.index.json"
    if idx_bin.exists():
        try:
            idx_data = json.loads(idx_bin.read_text(encoding="utf-8"))
            shards = set(idx_data.get("weight_map", {}).values())
            return bool(shards) and all((d / s).exists() and (d / s).stat().st_size > 1024 for s in shards)
        except Exception:
            return False

    single_bin = d / "pytorch_model.bin"
    if single_bin.exists() and single_bin.stat().st_size > 1024 * 1024:
        return True

    # Fallback: any safetensors file > 5 MB
    safes = [f for f in d.glob("*.safetensors") if f.is_file() and f.stat().st_size > 5 * 1024 * 1024]
    return bool(safes)


def read_local_config_specs(d: Path) -> Dict[str, Any]:
    """Extracts architecture specs directly from a local model directory (config.json or GGUF header)."""
    cfg_path = d / "config.json"
    if not cfg_path.exists():
        return read_local_gguf_specs(d)
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tcfg = raw.get("text_config", raw)
        mtype = str(raw.get("model_type") or tcfg.get("model_type") or "unknown")
        n_layers = int(tcfg.get("num_hidden_layers") or 0)
        d_model = int(tcfg.get("hidden_size") or 0)
        n_heads = int(tcfg.get("num_attention_heads") or 0)
        n_kv = int(tcfg.get("num_key_value_heads") or n_heads)
        n_exp = int(
            tcfg.get("num_experts")
            or tcfg.get("n_routed_experts")
            or tcfg.get("num_local_experts")
            or 0
        )
        top_k = int(tcfg.get("num_experts_per_tok") or 0)
        d_ff = int(tcfg.get("moe_intermediate_size") or tcfg.get("intermediate_size") or 0)
        ctx = int(tcfg.get("max_position_embeddings") or tcfg.get("model_max_length") or 32768)
        vocab = int(tcfg.get("unpadded_vocab_size") or tcfg.get("vocab_size") or 0)
        is_loop = mtype == "inkling2_loop" or bool(tcfg.get("loop_config"))
        arch_family = "Looped MoE" if is_loop else ("MoE" if n_exp > 1 else "Dense")
        engine_type = (
            "inkling2"
            if is_loop
            else ("qwen_moe" if mtype in ("qwen3_moe", "qwen2_moe") else "universal_hf")
        )
        return {
            "model_type": mtype,
            "arch_family": arch_family,
            "engine_type": engine_type,
            "layers": n_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "n_heads": n_heads,
            "n_kv_heads": n_kv,
            "n_experts": n_exp,
            "top_k_experts": top_k,
            "context_len": ctx,
            "vocab_size": vocab,
        }
    except Exception:
        return {}


class ModelLibraryManager:
    """
    LM Studio-style Model Library, Remote Inspector (Hugging Face + GitHub), and
    Multi-Stream Resumable HTTP Range Downloader for DK NEURO.
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.checkpoint_dir / "model_library.json"

        self._lock = threading.Lock()
        self.custom_models: Dict[str, Dict[str, Any]] = {}
        self.download_jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._load_custom_registry()

    def _load_custom_registry(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.custom_models = data
        except Exception:
            self.custom_models = {}

    def _save_custom_registry(self) -> None:
        try:
            tmp = self.registry_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.custom_models, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.registry_path)
        except Exception:
            pass

    def get_hardware_info(self) -> Dict[str, Any]:
        ram_gb = 16.0
        try:
            if platform.system() == "Darwin":
                out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
                ram_gb = round(int(out) / (1024 ** 3), 1)
            elif hasattr(os, "sysconf"):
                pages = os.sysconf("SC_PHYS_PAGES")
                psize = os.sysconf("SC_PAGE_SIZE")
                ram_gb = round((pages * psize) / (1024 ** 3), 1)
        except Exception:
            pass

        disk_free_gb = 0.0
        disk_total_gb = 0.0
        try:
            du = shutil.disk_usage(self.checkpoint_dir)
            disk_free_gb = round(du.free / (1024 ** 3), 1)
            disk_total_gb = round(du.total / (1024 ** 3), 1)
        except Exception:
            pass

        has_mps = torch.backends.mps.is_available()
        has_cuda = torch.cuda.is_available()
        dev = "mps" if has_mps else ("cuda" if has_cuda else "cpu")
        accel = (
            "Apple Silicon Metal GPU (Unified Memory)"
            if has_mps
            else (torch.cuda.get_device_name(0) if has_cuda else "CPU")
        )
        return {
            "ram_total_gb": ram_gb,
            "disk_free_gb": disk_free_gb,
            "disk_total_gb": disk_total_gb,
            "device": dev,
            "accelerator": accel,
            "checkpoints_dir": str(self.checkpoint_dir),
        }

    def _compute_fit(self, ram_gb_needed: float, hw: Dict[str, Any]) -> Dict[str, str]:
        avail = max(4.0, float(hw.get("ram_total_gb", 32.0)))
        ratio = ram_gb_needed / avail
        if ratio <= 0.55:
            return {"level": "optimal", "label": "Полная загрузка в GPU"}
        if ratio <= 0.82:
            return {"level": "tight", "label": "Влезает (высокий RAM)"}
        return {"level": "heavy", "label": "Тяжёлая для этой RAM"}

    def _dir_size_gb(self, d: Path) -> float:
        if not d.exists():
            return 0.0
        total = 0
        for f in d.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
        return round(total / 1e9, 2)

    def resolve_entry(self, target: str) -> Optional[Dict[str, Any]]:
        t = target.strip().lower()
        for m in CURATED_MODELS:
            if m["id"].lower() == t or t in [a.lower() for a in m.get("legacy_aliases", [])] or m["local_dir"].lower() == t:
                return dict(m)
        with self._lock:
            for mid, m in self.custom_models.items():
                if mid.lower() == t or str(m.get("local_dir", "")).lower() == t or str(m.get("repo_id", "")).lower() == t:
                    return dict(m)
        # Also allow matching any discovered directory inside checkpoints/
        cand_dir = self.checkpoint_dir / target
        if cand_dir.exists() and cand_dir.is_dir() and is_model_dir_ready(cand_dir):
            specs = read_local_config_specs(cand_dir)
            return {
                "id": _slugify(cand_dir.name),
                "name": cand_dir.name,
                "publisher": "Local Checkpoint",
                "source": "local",
                "repo_id": cand_dir.name,
                "local_dir": cand_dir.name,
                "verified": False,
                **specs,
            }
        return None

    def get_library_snapshot(self, active_model_id: str) -> Dict[str, Any]:
        hw = self.get_hardware_info()
        models_out: List[Dict[str, Any]] = []
        seen_dirs: set[str] = set()
        seen_ids: set[str] = set()

        def enrich(base: Dict[str, Any]) -> Dict[str, Any]:
            item = dict(base)
            mid = item["id"]
            ldir = self.checkpoint_dir / item["local_dir"]
            ready = is_model_dir_ready(ldir)
            actual_gb = self._dir_size_gb(ldir) if ldir.exists() else 0.0
            with self._lock:
                job = dict(self.download_jobs[mid]) if mid in self.download_jobs else None
            if ready and job and job.get("status") == "downloading":
                job = None
            ram_est = float(item.get("ram_gb") or max(1.0, float(item.get("disk_gb") or actual_gb or 4.0) * 1.12))
            aliases = [a.lower() for a in item.get("legacy_aliases", [])]
            is_active = (
                mid.lower() == active_model_id.lower()
                or active_model_id.lower() in aliases
                or item["local_dir"].lower() == active_model_id.lower()
            )
            item["installed"] = ready
            item["active"] = is_active
            item["local_path"] = str(ldir)
            item["disk_used_gb"] = actual_gb
            if ready and (item.get("engine_type") == "gguf" or check_gguf_dir_complete(ldir)):
                mmp = find_mmproj_gguf(ldir)
                item["has_mmproj"] = mmp is not None
                item["mmproj_filename"] = mmp.name if mmp else None
                item["supports_vision"] = mmp is not None
                if item.get("supports_vision") is False and "vision" in (item.get("tags") or []):
                    item["missing_mmproj"] = True
            item["fit"] = self._compute_fit(ram_est, hw)
            item["download"] = job
            item["hf_url"] = (
                f"https://huggingface.co/{item['repo_id']}"
                if item.get("repo_id") and "/" in str(item.get("repo_id"))
                else None
            )
            item["github_url"] = (
                f"https://github.com/{item['github_repo']}"
                if item.get("github_repo") and "/" in str(item.get("github_repo"))
                else None
            )
            return item

        for m in CURATED_MODELS:
            seen_dirs.add(m["local_dir"])
            seen_ids.add(m["id"])
            models_out.append(enrich(m))

        with self._lock:
            custom_vals = list(self.custom_models.values())
        for cm in custom_vals:
            if cm["id"] in seen_ids:
                continue
            seen_ids.add(cm["id"])
            seen_dirs.add(cm["local_dir"])
            models_out.append(enrich(cm))

        # Auto-discover any extra local folders in checkpoints/ (Safetensors or GGUF)
        for child in sorted(self.checkpoint_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in seen_dirs:
                continue
            has_cfg = (child / "config.json").exists()
            has_gguf = check_gguf_dir_complete(child)
            if not has_cfg and not has_gguf:
                continue
            specs = read_local_config_specs(child)
            sz = self._dir_size_gb(child)
            cid = _slugify(child.name)
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            is_gg = specs.get("engine_type") == "gguf"
            models_out.append(
                enrich({
                    "id": cid,
                    "name": child.name,
                    "publisher": "Локальная папка",
                    "source": "local",
                    "repo_id": child.name,
                    "local_dir": child.name,
                    "verified": False,
                    "disk_gb": sz,
                    "ram_gb": round(sz * (0.85 if specs.get("has_engram") else 1.12), 1),
                    "format": specs.get("format") or ("Local GGUF" if is_gg else "Local Safetensors"),
                    "license": "Local",
                    "languages": ["Multi"],
                    "tags": ["local", "gguf"] if is_gg else ["local"],
                    "summary": f"Обнаружена локальная {'GGUF-' if is_gg else ''}модель в checkpoints/{child.name}.",
                    "features_3d": (
                        ["GGUF Metal GPU", "Real Top-8 Logprobs", "RoPE", "RAG & KV-Cache", "Fault Lab"]
                        if is_gg
                        else ["Attention + Sinks", "GQA", "RoPE", "Logit Lens", "RAG & KV-Cache", "Fault Lab"]
                    ),
                    **specs,
                })
            )

        with self._lock:
            active_jobs = [
                dict(j)
                for j in self.download_jobs.values()
                if j.get("status") in ("queued", "downloading", "verifying")
            ]

        return {
            "hardware": hw,
            "active_model_id": active_model_id,
            "models": models_out,
            "active_downloads": active_jobs,
        }

    # ======================================================================
    # Live Search (Hugging Face Hub + GitHub Repositories)
    # ======================================================================
    def search_remote(self, query: str, source: str = "hf", limit: int = 16) -> Dict[str, Any]:
        q = query.strip()
        if not q:
            return {"source": source, "query": q, "results": []}

        if source == "github":
            return self._search_github(q, limit=min(limit, 15))
        return self._search_hf(q, limit=min(limit, 20))

    def _search_hf(self, query: str, limit: int = 18) -> Dict[str, Any]:
        params = urllib.parse.urlencode({
            "search": query,
            "sort": "downloads",
            "direction": "-1",
            "limit": str(min(40, limit * 2)),
        })
        url = f"https://huggingface.co/api/models?{params}"
        raw = _http_json(url, timeout=10)
        allowed_pipes = {None, "", "text-generation", "image-text-to-text", "conversational", "text2text-generation"}
        results: List[Dict[str, Any]] = []
        for item in raw:
            rid = item.get("id") or item.get("modelId")
            if not rid:
                continue
            tags = item.get("tags") or []
            low_tags = {str(t).lower() for t in tags}
            pipe = item.get("pipeline_tag")
            has_gguf = ("gguf" in low_tags) or ("gguf" in rid.lower())
            has_safe = "safetensors" in low_tags
            if pipe not in allowed_pipes and not has_gguf:
                continue
            if not has_safe and not has_gguf and (item.get("library_name") not in ("transformers", "mlx")):
                continue
            lib = item.get("library_name") or ("gguf" if has_gguf else "")
            gated = bool(item.get("gated"))
            pub = rid.split("/")[0] if "/" in rid else "HuggingFace"
            name = rid.split("/", 1)[1] if "/" in rid else rid
            results.append({
                "source": "hf",
                "repo_id": rid,
                "name": name,
                "publisher": pub,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": gated,
                "has_safetensors": has_safe,
                "has_gguf": has_gguf,
                "library": lib,
                "tags": tags[:6],
                "url": f"https://huggingface.co/{rid}",
            })
            if len(results) >= limit:
                break
        return {"source": "hf", "query": query, "results": results}

    def _search_github(self, query: str, limit: int = 12) -> Dict[str, Any]:
        q_full = query if any(k in query.lower() for k in ("llm", "model", "qwen", "llama", "deepseek", "moe", "safetensors")) else f"{query} llm model"
        params = urllib.parse.urlencode({"q": q_full, "sort": "stars", "order": "desc", "per_page": str(limit)})
        url = f"https://api.github.com/search/repositories?{params}"
        raw = _http_json(url, headers={"Accept": "application/vnd.github+json"}, timeout=10)
        results: List[Dict[str, Any]] = []
        for item in raw.get("items", []):
            full_name = item.get("full_name")
            if not full_name:
                continue
            results.append({
                "source": "github",
                "repo_id": full_name,
                "name": item.get("name") or full_name,
                "publisher": (item.get("owner") or {}).get("login") or "GitHub",
                "stars": int(item.get("stargazers_count") or 0),
                "description": (item.get("description") or "")[:180],
                "license": (item.get("license") or {}).get("spdx_id") or "Unknown",
                "url": item.get("html_url") or f"https://github.com/{full_name}",
                "default_branch": item.get("default_branch") or "main",
            })
        return {"source": "github", "query": query, "results": results}

    # ======================================================================
    # Remote Inspector (LM Studio Right-Pane Model Sheet before Download!)
    # ======================================================================
    def _parse_ref(self, ref: str, source_hint: str = "auto") -> Tuple[str, str]:
        s = ref.strip().rstrip("/")
        if "huggingface.co/" in s:
            part = s.split("huggingface.co/", 1)[1].split("?")[0].strip("/")
            parts = [p for p in part.split("/") if p]
            if len(parts) >= 2:
                return "hf", f"{parts[0]}/{parts[1]}"
        if "github.com/" in s:
            part = s.split("github.com/", 1)[1].split("?")[0].strip("/")
            parts = [p for p in part.split("/") if p]
            if len(parts) >= 2:
                return "github", f"{parts[0]}/{parts[1]}"
        if source_hint in ("hf", "github"):
            return source_hint, s
        return "hf", s

    def inspect_remote(
        self,
        ref: str,
        source_hint: str = "auto",
        token: Optional[str] = None,
        quant: Optional[str] = None,
    ) -> Dict[str, Any]:
        src, repo_id = self._parse_ref(ref, source_hint)
        if src == "github":
            return self._inspect_github(repo_id, token=token)
        return self._inspect_hf(repo_id, token=token, quant=quant)

    def _find_best_hf_mmproj(
        self,
        repo_id: str,
        siblings: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Finds the best multimodal vision projector (mmproj-BF16 / F16 / Q8_0) in a HF GGUF repo."""
        cands: List[Dict[str, Any]] = []
        for s in siblings:
            fn = str(s.get("rfilename") or "")
            low = fn.lower()
            if not low.endswith(".gguf") or "mmproj" not in Path(low).name:
                continue
            sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            cands.append({
                "filename": Path(fn).name,
                "remote_path": fn,
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "url": f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(fn, safe='/')}",
            })
        if not cands:
            return None
        for pref in ("bf16", "f16", "fp16", "q8_0"):
            for c in cands:
                if pref in c["filename"].lower():
                    return c
        cands.sort(key=lambda x: x["size_bytes"])
        return cands[0]

    def _group_hf_gguf_quants(
        self,
        repo_id: str,
        siblings: List[Dict[str, Any]],
        hw: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Groups top-level and subfolder .gguf shards by quantization variant (e.g. UD-Q4_K_XL, Q4_K_M)."""
        groups: Dict[str, List[Dict[str, Any]]] = {}
        is_qwen4 = "qwen4" in repo_id.lower()
        mmproj_file = self._find_best_hf_mmproj(repo_id, siblings)
        for s in siblings:
            fn = str(s.get("rfilename") or "")
            if not fn.lower().endswith(".gguf"):
                continue
            if _is_auxiliary_gguf(fn):
                continue
            sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            if sz > 0 and sz < 1024 * 1024:
                continue

            parts = fn.split("/")
            if len(parts) >= 2:
                q_key = parts[0].strip()
            else:
                q_key = infer_gguf_quant_tag(parts[-1])
                if q_key == "GGUF":
                    stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(parts[-1]).stem)
                    q_key = stem[-24:] or "GGUF"

            local_fname = Path(fn).name
            groups.setdefault(q_key, []).append({
                "filename": local_fname,
                "remote_path": fn,
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "url": f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(fn, safe='/')}",
            })

        if not groups:
            return []

        pref_order = [
            "UD-Q4_K_XL", "Q4_K_M", "UD-Q4_K_M", "UD-IQ4_XS", "IQ4_XS",
            "Q4_K_S", "UD-Q5_K_XL", "Q5_K_M", "UD-Q3_K_XL", "Q6_K", "UD-Q6_K_XL", "Q8_0",
        ]
        avail_ram = max(4.0, float(hw.get("ram_total_gb", 32.0)))
        out: List[Dict[str, Any]] = []
        for q_key, flist in groups.items():
            flist.sort(key=lambda x: x["filename"])
            # Automatically include mmproj vision projector for multimodal GGUF repos
            full_flist = list(flist)
            mm_bytes = 0
            if mmproj_file is not None:
                full_flist.append(dict(mmproj_file))
                mm_bytes = int(mmproj_file["size_bytes"] or 0)
            tot_b = sum(f["size_bytes"] for f in full_flist)
            disk_gb = round(tot_b / 1e9, 2)
            # For Qwen4 split GGUFs (shard 2 is Engram CPU/mmap table), GPU VRAM primarily holds shard 1 + mmproj
            if is_qwen4 and len(flist) >= 2:
                shard1_gb = (flist[0]["size_bytes"] + mm_bytes) / 1e9
                ram_gb = round(shard1_gb * 1.08 + 1.5, 1)
            else:
                ram_gb = round(max(0.5, disk_gb * 1.12), 1)
            out.append({
                "quant": q_key,
                "files": full_flist,
                "files_count": len(full_flist),
                "has_vision": mmproj_file is not None,
                "mmproj_filename": mmproj_file["filename"] if mmproj_file else None,
                "mmproj_mb": mmproj_file["size_mb"] if mmproj_file else 0.0,
                "disk_gb": disk_gb,
                "ram_gb": ram_gb,
                "fit": self._compute_fit(ram_gb, hw),
                "recommended": False,
            })

        out.sort(key=lambda x: (x["disk_gb"], x["quant"]))

        # Choose recommended quant: highest-priority preferred quant that fits in 75% RAM
        rec_idx = -1
        for pref in pref_order:
            for idx, item in enumerate(out):
                if item["quant"].upper() == pref and item["ram_gb"] <= avail_ram * 0.78:
                    rec_idx = idx
                    break
            if rec_idx >= 0:
                break
        if rec_idx < 0:
            fitting = [idx for idx, item in enumerate(out) if item["ram_gb"] <= avail_ram * 0.78]
            rec_idx = fitting[len(fitting) // 2] if fitting else 0
        if out:
            out[rec_idx]["recommended"] = True
        return out

    def _inspect_hf(self, repo_id: str, token: Optional[str] = None, quant: Optional[str] = None) -> Dict[str, Any]:
        hdrs: Dict[str, str] = {}
        eff_tok = (token or os.environ.get("HF_TOKEN") or "").strip()
        if eff_tok:
            hdrs["Authorization"] = f"Bearer {eff_tok}"

        meta = _http_json(f"https://huggingface.co/api/models/{repo_id}?blobs=true", headers=hdrs, timeout=12)
        siblings = meta.get("siblings") or []
        hw = self.get_hardware_info()
        gated = bool(meta.get("gated"))
        tags = meta.get("tags") or []
        lic = next((t.split("license:", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), "Unknown")

        # 1) Check Safetensors / Transformers files
        files: List[Dict[str, Any]] = []
        total_bytes = 0
        has_safetensors = False
        has_config = False
        has_tokenizer = False
        for s in siblings:
            fn = str(s.get("rfilename") or "")
            if not fn or any(skip in fn.lower() for skip in HF_SKIP_PATTERNS):
                continue
            if "/" in fn:
                continue  # keep top-level model & tokenizer files
            if not fn.endswith(HF_KEEP_EXTENSIONS):
                continue
            sz = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            if fn.endswith(".safetensors"):
                has_safetensors = True
            if fn == "config.json":
                has_config = True
            if fn in ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json"):
                has_tokenizer = True
            total_bytes += sz
            files.append({
                "filename": fn,
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "url": f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(fn)}",
            })

        # 2) Check GGUF quant variants (both flat and subfolder layouts like unsloth/Qwen4-35B-A3B-GGUF)
        gguf_groups = self._group_hf_gguf_quants(repo_id, siblings, hw)
        use_gguf = bool(gguf_groups) and (not (has_config and has_safetensors and has_tokenizer) or bool(quant))

        if use_gguf:
            sel_group = None
            if quant:
                q_low = quant.strip().lower()
                sel_group = next((g for g in gguf_groups if g["quant"].lower() == q_low), None)
            if sel_group is None:
                sel_group = next((g for g in gguf_groups if g["recommended"]), gguf_groups[0])

            sel_quant = sel_group["quant"]
            sel_files = sel_group["files"]
            disk_gb = sel_group["disk_gb"]
            ram_gb = sel_group["ram_gb"]

            # Inspect architecture metadata via base_model config.json or HF gguf metadata block
            arch_specs: Dict[str, Any] = {}
            gguf_api_meta = meta.get("gguf") or {}
            base_models: List[str] = []
            card_base = (meta.get("cardData") or {}).get("base_model")
            if isinstance(card_base, str):
                base_models.append(card_base)
            elif isinstance(card_base, list):
                base_models.extend(str(x) for x in card_base if x)
            for t in tags:
                if isinstance(t, str) and t.startswith("base_model:") and "/" in t:
                    bm = t.split("base_model:", 1)[1].split(":")[-1]
                    if "/" in bm and bm not in base_models:
                        base_models.append(bm)

            cfg_raw = None
            for cfg_repo in ([repo_id] if has_config else []) + base_models[:1]:
                try:
                    cfg_raw = _http_json(
                        f"https://huggingface.co/{cfg_repo}/resolve/main/config.json",
                        headers=hdrs,
                        timeout=7,
                    )
                    if isinstance(cfg_raw, dict):
                        break
                except Exception:
                    continue

            if isinstance(cfg_raw, dict):
                tcfg = cfg_raw.get("text_config", cfg_raw)
                mtype = str(cfg_raw.get("model_type") or tcfg.get("model_type") or gguf_api_meta.get("architecture") or "gguf")
                n_exp = int(
                    tcfg.get("num_experts")
                    or tcfg.get("n_routed_experts")
                    or tcfg.get("num_local_experts")
                    or 0
                )
                is_q4 = "qwen4" in mtype.lower() or "qwen4" in repo_id.lower()
                arch_specs = {
                    "model_type": mtype,
                    "arch_family": "Hybrid MoE (GGUF)" if (is_q4 and n_exp > 1) else ("MoE (GGUF)" if n_exp > 1 else "Dense (GGUF)"),
                    "engine_type": "gguf",
                    "layers": int(tcfg.get("num_hidden_layers") or 0),
                    "d_model": int(tcfg.get("hidden_size") or 0),
                    "d_ff": int(tcfg.get("moe_intermediate_size") or tcfg.get("intermediate_size") or 0),
                    "n_heads": int(tcfg.get("num_attention_heads") or 0),
                    "n_kv_heads": int(tcfg.get("num_key_value_heads") or tcfg.get("num_attention_heads") or 0),
                    "n_experts": n_exp,
                    "top_k_experts": int(tcfg.get("num_experts_per_tok") or 0),
                    "context_len": int(tcfg.get("max_position_embeddings") or gguf_api_meta.get("context_length") or 32768),
                    "vocab_size": int(tcfg.get("unpadded_vocab_size") or tcfg.get("vocab_size") or 0),
                    "quantization": f"GGUF · {sel_quant}",
                }
            else:
                g_arch = str(gguf_api_meta.get("architecture") or "gguf")
                arch_specs = {
                    "model_type": g_arch,
                    "arch_family": "MoE (GGUF)" if "moe" in g_arch.lower() else "Dense (GGUF)",
                    "engine_type": "gguf",
                    "context_len": int(gguf_api_meta.get("context_length") or 32768),
                    "quantization": f"GGUF · {sel_quant}",
                }

            has_llama_srv = bool(find_llama_server_binary())
            compatible = has_llama_srv and not (gated and not eff_tok)
            vis_note = (
                f" + Vision ({sel_group['mmproj_filename']}, {sel_group['mmproj_mb']:.0f} МБ — скачается автоматически)"
                if sel_group.get("has_vision")
                else ""
            )
            compat_note = (
                f"GGUF · {sel_quant}{vis_note} (llama.cpp Metal GPU) — быстрая генерация, реальные Top-8 вероятности и KV-Cache"
                if compatible
                else (
                    "Требуется доступ / HF Token (gated-репозиторий)"
                    if gated and not eff_tok
                    else "Установите llama.cpp (`brew install llama.cpp`) для запуска GGUF-моделей"
                )
            )
            p_tot_api = gguf_api_meta.get("total")
            params_b = round(float(p_tot_api) / 1e9, 2) if p_tot_api else (
                35.0 if "35b" in repo_id.lower() else round(disk_gb * 1.6, 1)
            )
            repo_short = repo_id.split("/")[-1]
            # Map curated default Qwen4 UD-Q4_K_XL to its canonical curated ID
            if repo_id.lower() == "unsloth/qwen4-35b-a3b-gguf" and sel_quant.upper() == "UD-Q4_K_XL":
                model_id = "qwen4-35b-a3b-gguf"
                local_dir = "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL"
            else:
                model_id = _slugify(f"{repo_short}-{sel_quant}")
                local_dir = f"{repo_short}-{sel_quant}"

            return {
                "source": "hf",
                "id": model_id,
                "repo_id": repo_id,
                "name": f"{repo_short} ({sel_quant})",
                "publisher": repo_id.split("/")[0] if "/" in repo_id else "HuggingFace",
                "local_dir": local_dir,
                "url": f"https://huggingface.co/{repo_id}",
                "downloads": int(meta.get("downloads") or 0),
                "likes": int(meta.get("likes") or 0),
                "gated": gated,
                "license": lic,
                "params_total_b": params_b,
                "disk_gb": disk_gb,
                "ram_gb": ram_gb,
                "fit": sel_group["fit"],
                "compatible": compatible,
                "compat_note": compat_note,
                "is_gguf": True,
                "has_vision": bool(sel_group.get("has_vision")),
                "mmproj_filename": sel_group.get("mmproj_filename"),
                "selected_quant": sel_quant,
                "gguf_quants": [
                    {
                        "quant": g["quant"],
                        "disk_gb": g["disk_gb"],
                        "ram_gb": g["ram_gb"],
                        "files_count": g["files_count"],
                        "fit": g["fit"],
                        "recommended": g["recommended"],
                    }
                    for g in gguf_groups
                ],
                "files": sorted(sel_files, key=lambda x: -x["size_bytes"]),
                "files_count": len(sel_files),
                **arch_specs,
            }

        # Fetch live config.json to show exact layers, heads, experts, d_model, context length!
        arch_specs = {}
        if has_config:
            try:
                cfg_raw = _http_json(
                    f"https://huggingface.co/{repo_id}/resolve/main/config.json",
                    headers=hdrs,
                    timeout=10,
                )
                tcfg = cfg_raw.get("text_config", cfg_raw)
                mtype = str(cfg_raw.get("model_type") or tcfg.get("model_type") or "unknown")
                n_exp = int(
                    tcfg.get("num_experts")
                    or tcfg.get("n_routed_experts")
                    or tcfg.get("num_local_experts")
                    or 0
                )
                is_loop = mtype == "inkling2_loop" or bool(tcfg.get("loop_config"))
                arch_specs = {
                    "model_type": mtype,
                    "arch_family": "Looped MoE" if is_loop else ("MoE" if n_exp > 1 else "Dense"),
                    "engine_type": (
                        "inkling2"
                        if is_loop
                        else ("qwen_moe" if mtype in ("qwen3_moe", "qwen2_moe") else "universal_hf")
                    ),
                    "layers": int(tcfg.get("num_hidden_layers") or 0),
                    "d_model": int(tcfg.get("hidden_size") or 0),
                    "d_ff": int(tcfg.get("moe_intermediate_size") or tcfg.get("intermediate_size") or 0),
                    "n_heads": int(tcfg.get("num_attention_heads") or 0),
                    "n_kv_heads": int(tcfg.get("num_key_value_heads") or tcfg.get("num_attention_heads") or 0),
                    "n_experts": n_exp,
                    "top_k_experts": int(tcfg.get("num_experts_per_tok") or 0),
                    "context_len": int(tcfg.get("max_position_embeddings") or tcfg.get("model_max_length") or 32768),
                    "vocab_size": int(tcfg.get("unpadded_vocab_size") or tcfg.get("vocab_size") or 0),
                    "quantization": (cfg_raw.get("quantization_config") or {}).get("quant_algo")
                    or (cfg_raw.get("quantization_config") or {}).get("quant_method"),
                }
            except Exception:
                pass

        disk_gb = round(total_bytes / 1e9, 2)
        ram_gb = round(disk_gb * (2.6 if arch_specs.get("quantization") == "NVFP4" else 1.12), 1)
        compatible = has_config and has_safetensors and has_tokenizer
        compat_note = (
            "Полная 3D-совместимость (Transformers Safetensors + Tokenizer)"
            if compatible
            else (
                "Требуется доступ / HF Token (gated-репозиторий)"
                if gated and not eff_tok
                else "Не найдены стандартные .safetensors + config.json + tokenizer (или .gguf)"
            )
        )

        # Estimate params in billions from safetensors total_bytes (BF16 = 2 bytes/param)
        st_info = meta.get("safetensors") or {}
        p_total = st_info.get("total")
        params_b = round(float(p_total) / 1e9, 2) if p_total else round(total_bytes / 2e9, 2)

        return {
            "source": "hf",
            "id": _slugify(repo_id.split("/")[-1]),
            "repo_id": repo_id,
            "name": repo_id.split("/")[-1],
            "publisher": repo_id.split("/")[0] if "/" in repo_id else "HuggingFace",
            "local_dir": repo_id.split("/")[-1],
            "url": f"https://huggingface.co/{repo_id}",
            "downloads": int(meta.get("downloads") or 0),
            "likes": int(meta.get("likes") or 0),
            "gated": gated,
            "license": lic,
            "params_total_b": params_b,
            "disk_gb": disk_gb,
            "ram_gb": ram_gb,
            "fit": self._compute_fit(ram_gb, hw),
            "compatible": compatible,
            "compat_note": compat_note,
            "is_gguf": False,
            "files": sorted(files, key=lambda x: -x["size_bytes"]),
            "files_count": len(files),
            **arch_specs,
        }

    def _inspect_github(self, repo_id: str, token: Optional[str] = None) -> Dict[str, Any]:
        hdrs = {"Accept": "application/vnd.github+json"}
        eff_tok = (token or os.environ.get("GITHUB_TOKEN") or "").strip()
        if eff_tok:
            hdrs["Authorization"] = f"Bearer {eff_tok}"

        repo_meta = _http_json(f"https://api.github.com/repos/{repo_id}", headers=hdrs, timeout=12)
        default_branch = repo_meta.get("default_branch") or "main"

        # 1) Inspect GitHub Releases for direct weight/archive assets
        release_files: List[Dict[str, Any]] = []
        release_tag = None
        try:
            rels = _http_json(f"https://api.github.com/repos/{repo_id}/releases?per_page=5", headers=hdrs, timeout=10)
            for rel in rels:
                assets = rel.get("assets") or []
                matched = []
                for a in assets:
                    nm = str(a.get("name") or "")
                    if nm.endswith((".safetensors", ".json", ".model", ".zip", ".tar.gz", ".tgz", ".bin", ".pt")):
                        sz = int(a.get("size") or 0)
                        matched.append({
                            "filename": nm,
                            "size_bytes": sz,
                            "size_mb": round(sz / (1024 * 1024), 2),
                            "url": a.get("browser_download_url"),
                        })
                if matched:
                    release_tag = rel.get("tag_name")
                    release_files = matched
                    break
        except Exception:
            pass

        # 2) Inspect repository root tree for direct HF-compatible safetensors/config files
        repo_files: List[Dict[str, Any]] = []
        try:
            tree = _http_json(
                f"https://api.github.com/repos/{repo_id}/git/trees/{default_branch}",
                headers=hdrs,
                timeout=10,
            )
            for node in tree.get("tree", []):
                if node.get("type") != "blob":
                    continue
                nm = str(node.get("path") or "")
                if nm.endswith(HF_KEEP_EXTENSIONS):
                    sz = int(node.get("size") or 0)
                    # Media endpoint resolves Git LFS pointers automatically on GitHub!
                    dl_url = f"https://media.githubusercontent.com/media/{repo_id}/{default_branch}/{urllib.parse.quote(nm)}"
                    repo_files.append({
                        "filename": nm,
                        "size_bytes": sz,
                        "size_mb": round(sz / (1024 * 1024), 2),
                        "url": dl_url,
                    })
        except Exception:
            pass

        # 3) Check README for official linked Hugging Face checkpoints (common for QwenLM, DeepSeek, OLMoE, etc.)
        linked_hf_repos: List[str] = []
        try:
            readme_txt = _http_text(
                f"https://raw.githubusercontent.com/{repo_id}/{default_branch}/README.md",
                timeout=8,
            )
            found = re.findall(r"https?://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", readme_txt)
            seen_hf: set[str] = set()
            for cand in found:
                clean = cand.rstrip(".,);]")
                low = clean.lower()
                if any(bad in low for bad in ("datasets/", "spaces/", "blog/", "docs/", "papers/", "collections/", "organizations/", "settings/")):
                    continue
                if clean not in seen_hf:
                    seen_hf.add(clean)
                    linked_hf_repos.append(clean)
                if len(linked_hf_repos) >= 8:
                    break
        except Exception:
            pass

        direct_files = release_files or (
            repo_files if any(f["filename"] == "config.json" for f in repo_files) else []
        )
        total_bytes = sum(f["size_bytes"] for f in direct_files)
        disk_gb = round(total_bytes / 1e9, 2)
        hw = self.get_hardware_info()

        has_direct = bool(direct_files)
        compat_note = (
            f"Прямые файлы весов найдены в GitHub ({release_tag or default_branch})"
            if has_direct
            else (
                f"Репозиторий кода на GitHub — найдено {len(linked_hf_repos)} официальных чекпоинтов HF в README (выберите ниже)"
                if linked_hf_repos
                else "В GitHub Releases и корне репозитория не найдены .safetensors / .zip с весами"
            )
        )

        return {
            "source": "github",
            "id": _slugify(repo_id.replace("/", "-")),
            "repo_id": repo_id,
            "github_repo": repo_id,
            "name": repo_meta.get("name") or repo_id,
            "publisher": (repo_meta.get("owner") or {}).get("login") or "GitHub",
            "local_dir": _slugify(repo_meta.get("name") or repo_id),
            "url": repo_meta.get("html_url") or f"https://github.com/{repo_id}",
            "stars": int(repo_meta.get("stargazers_count") or 0),
            "description": repo_meta.get("description") or "",
            "license": (repo_meta.get("license") or {}).get("spdx_id") or "Unknown",
            "release_tag": release_tag,
            "disk_gb": disk_gb,
            "ram_gb": round(max(1.0, disk_gb * 1.12), 1),
            "fit": self._compute_fit(max(1.0, disk_gb * 1.12), hw),
            "compatible": has_direct,
            "compat_note": compat_note,
            "files": sorted(direct_files, key=lambda x: -x["size_bytes"]),
            "files_count": len(direct_files),
            "linked_hf_repos": linked_hf_repos,
        }

    # ======================================================================
    # Multi-Stream Parallel Resumable Downloader (Hugging Face & GitHub)
    # ======================================================================
    def start_download(
        self,
        model_id: Optional[str] = None,
        source: str = "hf",
        repo_id: Optional[str] = None,
        token: Optional[str] = None,
        quant: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Resolve curated or custom entry
        entry = self.resolve_entry(model_id) if (model_id and not quant) else None
        if entry is None and model_id and quant:
            cand = self.resolve_entry(model_id)
            if cand and str(cand.get("gguf_quant") or "").lower() == quant.strip().lower():
                entry = cand
        if entry is None and repo_id:
            inspected = self.inspect_remote(repo_id, source_hint=source, token=token, quant=quant)
            if not inspected.get("compatible"):
                return {"status": "incompatible", "message": inspected.get("compat_note"), "inspection": inspected}
            mid = inspected["id"] if quant else (model_id or inspected["id"])
            is_gg = inspected.get("engine_type") == "gguf"
            entry = {
                "id": mid,
                "name": inspected["name"],
                "publisher": inspected["publisher"],
                "source": inspected["source"],
                "repo_id": inspected["repo_id"],
                "github_repo": inspected.get("github_repo"),
                "local_dir": inspected["local_dir"],
                "gguf_quant": inspected.get("selected_quant"),
                "verified": False,
                "arch_family": inspected.get("arch_family", "Dense"),
                "engine_type": inspected.get("engine_type", "universal_hf"),
                "params_total_b": inspected.get("params_total_b", 0),
                "params_active_b": inspected.get("params_total_b", 0),
                "layers": inspected.get("layers", 0),
                "d_model": inspected.get("d_model", 0),
                "d_ff": inspected.get("d_ff", 0),
                "n_heads": inspected.get("n_heads", 0),
                "n_kv_heads": inspected.get("n_kv_heads", 0),
                "n_experts": inspected.get("n_experts", 0),
                "top_k_experts": inspected.get("top_k_experts", 0),
                "context_len": inspected.get("context_len", 32768),
                "vocab_size": inspected.get("vocab_size", 0),
                "format": inspected.get("quantization") or "BF16 Safetensors",
                "disk_gb": inspected.get("disk_gb", 0),
                "ram_gb": inspected.get("ram_gb", 0),
                "est_tok_s_m4": 48.0 if is_gg else None,
                "license": inspected.get("license", "Unknown"),
                "languages": ["Multi"],
                "tags": ([inspected["source"], "gguf", "custom"] if is_gg else [inspected["source"], "custom"]),
                "summary": inspected.get("description") or f"Загружена из {inspected['source'].upper()}: {inspected['repo_id']}",
                "features_3d": (
                    ["GGUF Metal GPU", "Real Top-8 Logprobs", "RoPE", "RAG & KV-Cache", "Fault Lab"]
                    if is_gg
                    else ["Attention + Sinks", "GQA", "RoPE", "Logit Lens", "RAG & KV-Cache", "Fault Lab"]
                ),
                "_download_files": inspected.get("files", []),
            }
            with self._lock:
                stored = {k: v for k, v in entry.items() if not k.startswith("_")}
                self.custom_models[mid] = stored
                self._save_custom_registry()
        elif entry is None:
            return {"status": "error", "message": "Не указана модель или репозиторий для скачивания"}

        mid = entry["id"]
        ldir = self.checkpoint_dir / entry["local_dir"]
        if is_model_dir_ready(ldir):
            return {"status": "already_installed", "model_id": mid, "local_path": str(ldir)}

        with self._lock:
            existing = self.download_jobs.get(mid)
            if existing and existing.get("status") in ("queued", "downloading", "verifying"):
                return {"status": "already_downloading", "job": dict(existing)}

            cancel_evt = threading.Event()
            self._cancel_events[mid] = cancel_evt
            job = {
                "model_id": mid,
                "name": entry["name"],
                "source": entry.get("source", source),
                "repo_id": entry.get("repo_id"),
                "status": "queued",
                "bytes_done": 0,
                "bytes_total": int(float(entry.get("disk_gb") or 0) * 1e9),
                "gb_done": 0.0,
                "gb_total": float(entry.get("disk_gb") or 0),
                "pct": 0,
                "speed_mbps": 0.0,
                "eta_sec": None,
                "current_file": "Подготовка списка файлов...",
                "files_done": 0,
                "files_total": 0,
                "error": None,
                "started_at": time.time(),
            }
            self.download_jobs[mid] = job

        t = threading.Thread(
            target=self._run_download_worker,
            args=(mid, entry, token, cancel_evt),
            daemon=True,
        )
        t.start()
        return {"status": "started", "job": dict(job)}

    def ensure_mmproj_download(self, model_id: str, token: Optional[str] = None) -> Dict[str, Any]:
        """Downloads missing mmproj-*.gguf into an already installed GGUF model directory."""
        entry = self.resolve_entry(model_id)
        if not entry:
            return {"status": "not_found", "model_id": model_id}
        ldir = self.checkpoint_dir / entry["local_dir"]
        if not ldir.exists():
            return {"status": "not_installed", "model_id": model_id}
        existing = find_mmproj_gguf(ldir)
        if existing is not None:
            return {"status": "already_present", "model_id": entry["id"], "mmproj": existing.name}
        repo_id = entry.get("repo_id") or ""
        if "/" not in repo_id:
            return {"status": "no_repo", "model_id": entry["id"]}
        hdrs: Dict[str, str] = {}
        eff_tok = (token or os.environ.get("HF_TOKEN") or "").strip()
        if eff_tok:
            hdrs["Authorization"] = f"Bearer {eff_tok}"
        meta = _http_json(f"https://huggingface.co/api/models/{repo_id}?blobs=true", headers=hdrs, timeout=12)
        mmproj = self._find_best_hf_mmproj(repo_id, meta.get("siblings") or [])
        if mmproj is None:
            return {"status": "no_mmproj_in_repo", "model_id": entry["id"]}

        mid = entry["id"]
        with self._lock:
            ex_job = self.download_jobs.get(mid)
            if ex_job and ex_job.get("status") in ("queued", "downloading", "verifying"):
                return {"status": "already_downloading", "job": dict(ex_job)}
            cancel_evt = threading.Event()
            self._cancel_events[mid] = cancel_evt
            sz = int(mmproj.get("size_bytes") or 0)
            job = {
                "model_id": mid,
                "name": f"{entry['name']} · Vision mmproj",
                "source": "hf",
                "repo_id": repo_id,
                "status": "queued",
                "bytes_done": 0,
                "bytes_total": sz,
                "gb_done": 0.0,
                "gb_total": round(sz / 1e9, 2),
                "pct": 0,
                "speed_mbps": 0.0,
                "eta_sec": None,
                "current_file": mmproj["filename"],
                "files_done": 0,
                "files_total": 1,
                "error": None,
                "started_at": time.time(),
            }
            self.download_jobs[mid] = job

        mm_entry = dict(entry)
        mm_entry["_download_files"] = [mmproj]
        t = threading.Thread(
            target=self._run_download_worker,
            args=(mid, mm_entry, token, cancel_evt),
            daemon=True,
        )
        t.start()
        return {"status": "started", "job": dict(job), "mmproj": mmproj["filename"]}

    def cancel_download(self, model_id: str) -> Dict[str, Any]:
        with self._lock:
            evt = self._cancel_events.get(model_id)
            if evt:
                evt.set()
            job = self.download_jobs.get(model_id)
            if job and job.get("status") in ("queued", "downloading", "verifying"):
                job["status"] = "cancelled"
                job["current_file"] = "Отменено пользователем"
                return {"status": "cancelled", "model_id": model_id}
        return {"status": "not_running", "model_id": model_id}

    def delete_model(self, model_id: str, active_model_id: str) -> Dict[str, Any]:
        entry = self.resolve_entry(model_id)
        if not entry:
            return {"status": "not_found", "model_id": model_id}
        aliases = [a.lower() for a in entry.get("legacy_aliases", [])]
        if (
            entry["id"].lower() == active_model_id.lower()
            or active_model_id.lower() in aliases
            or entry["local_dir"].lower() == active_model_id.lower()
        ):
            return {"status": "error", "message": "Нельзя удалить активную модель — сначала переключитесь на другую."}

        self.cancel_download(entry["id"])
        target_dir = (self.checkpoint_dir / entry["local_dir"]).resolve()
        root_dir = self.checkpoint_dir.resolve()
        if root_dir not in target_dir.parents:
            return {"status": "error", "message": "Некорректный путь чекпоинта"}

        freed_gb = self._dir_size_gb(target_dir) if target_dir.exists() else 0.0
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        with self._lock:
            self.download_jobs.pop(entry["id"], None)
        return {"status": "deleted", "model_id": entry["id"], "freed_gb": freed_gb}

    def _run_download_worker(
        self,
        mid: str,
        entry: Dict[str, Any],
        token: Optional[str],
        cancel_evt: threading.Event,
    ) -> None:
        dest_dir = self.checkpoint_dir / entry["local_dir"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            files = entry.get("_download_files")
            dl_source = entry.get("source", "hf")
            repo_id = entry.get("repo_id") or ""
            hdrs: Dict[str, str] = {"User-Agent": USER_AGENT}
            if dl_source == "github" and not files and "/" in repo_id and not entry.get("github_repo"):
                insp = self._inspect_github(repo_id, token=token)
                files = insp.get("files") or []
                eff_tok = (token or os.environ.get("GITHUB_TOKEN") or "").strip()
                if eff_tok:
                    hdrs["Authorization"] = f"Bearer {eff_tok}"
            else:
                if not files:
                    insp = self._inspect_hf(repo_id, token=token, quant=entry.get("gguf_quant"))
                    files = insp.get("files") or []
                eff_tok = (token or os.environ.get("HF_TOKEN") or "").strip()
                if eff_tok:
                    hdrs["Authorization"] = f"Bearer {eff_tok}"

            if not files:
                raise RuntimeError("Не найдено файлов для скачивания (проверьте репозиторий или токен)")

            # Sort small JSON/tokenizer files first, then large safetensors shards
            files = sorted(files, key=lambda x: x.get("size_bytes", 0))
            total_bytes = sum(int(f.get("size_bytes") or 0) for f in files)

            with self._lock:
                j = self.download_jobs[mid]
                j["status"] = "downloading"
                j["bytes_total"] = total_bytes
                j["gb_total"] = round(total_bytes / 1e9, 2)
                j["files_total"] = len(files)

            completed_bytes = 0
            # Count already finished files (resumable!)
            for f in files:
                fp = dest_dir / f["filename"]
                if fp.exists() and (not f["size_bytes"] or fp.stat().st_size == f["size_bytes"]):
                    completed_bytes += fp.stat().st_size

            t_start = time.time()
            bytes_since_start = 0

            def report_progress(fname: str, cur_file_bytes: int, files_done_cnt: int) -> None:
                nonlocal bytes_since_start
                now = time.time()
                done_now = completed_bytes + cur_file_bytes
                elapsed = max(0.25, now - t_start)
                spd_bps = bytes_since_start / elapsed
                rem = max(0, total_bytes - done_now)
                eta = int(rem / spd_bps) if spd_bps > 10_000 else None
                pct = min(99, int(round(100.0 * done_now / max(1, total_bytes)))) if total_bytes > 0 else 0
                with self._lock:
                    j = self.download_jobs[mid]
                    j["bytes_done"] = done_now
                    j["gb_done"] = round(done_now / 1e9, 2)
                    j["pct"] = pct
                    j["speed_mbps"] = round(spd_bps / (1024 * 1024), 2)
                    j["eta_sec"] = eta
                    j["current_file"] = fname
                    j["files_done"] = files_done_cnt

            files_done_cnt = 0
            for f in files:
                if cancel_evt.is_set():
                    return
                fname = f["filename"]
                fsize = int(f.get("size_bytes") or 0)
                furl = f["url"]
                target_file = dest_dir / fname
                target_file.parent.mkdir(parents=True, exist_ok=True)

                if target_file.exists() and fsize > 0 and target_file.stat().st_size == fsize:
                    files_done_cnt += 1
                    report_progress(fname, 0, files_done_cnt)
                    continue

                part_file = dest_dir / f"{fname}.part"
                cur_file_progress = [0]
                prog_lock = threading.Lock()

                def on_chunk(delta: int) -> None:
                    nonlocal bytes_since_start
                    with prog_lock:
                        cur_file_progress[0] += delta
                        bytes_since_start += delta
                    report_progress(fname, cur_file_progress[0], files_done_cnt)

                report_progress(fname, 0, files_done_cnt)

                # Use 6-stream parallel HTTP Range download for shards > 16 MB
                if fsize >= 16 * 1024 * 1024:
                    self._download_file_parallel(furl, part_file, fsize, hdrs, cancel_evt, on_chunk, n_streams=6)
                else:
                    self._download_file_single(furl, part_file, hdrs, cancel_evt, on_chunk)

                if cancel_evt.is_set():
                    return

                part_file.replace(target_file)
                completed_bytes += target_file.stat().st_size
                files_done_cnt += 1
                report_progress(fname, 0, files_done_cnt)

                # Extract archive automatically if downloaded from a GitHub Release .zip / .tar.gz
                if fname.endswith(".zip"):
                    with zipfile.ZipFile(target_file, "r") as zf:
                        zf.extractall(dest_dir)
                elif fname.endswith((".tar.gz", ".tgz")):
                    with tarfile.open(target_file, "r:gz") as tf:
                        tf.extractall(dest_dir)

            with self._lock:
                j = self.download_jobs[mid]
                j["status"] = "verifying"
                j["current_file"] = "Проверка целостности весов..."

            # Flatten nested directory if GitHub archive unpacked into a single subfolder
            if not (dest_dir / "config.json").exists() and not check_gguf_dir_complete(dest_dir):
                for sub_cfg in dest_dir.rglob("config.json"):
                    sub_dir = sub_cfg.parent
                    if sub_dir != dest_dir:
                        for child in sub_dir.iterdir():
                            dst = dest_dir / child.name
                            if not dst.exists():
                                shutil.move(str(child), str(dst))
                        break

            # Refresh custom model specs from actual downloaded config.json or GGUF header
            real_specs = read_local_config_specs(dest_dir)
            if real_specs and mid in self.custom_models:
                with self._lock:
                    self.custom_models[mid].update(real_specs)
                    self.custom_models[mid]["disk_gb"] = self._dir_size_gb(dest_dir)
                    self._save_custom_registry()

            if is_model_dir_ready(dest_dir):
                actual_sz = self._dir_size_gb(dest_dir)
                with self._lock:
                    j = self.download_jobs[mid]
                    j["status"] = "ready"
                    j["pct"] = 100
                    j["gb_done"] = actual_sz
                    j["gb_total"] = actual_sz
                    j["eta_sec"] = 0
                    j["current_file"] = "Готово к подключению в 3D"
            else:
                raise RuntimeError("Файлы скачаны, но веса (.safetensors / .gguf) или метаданные не полны")

        except Exception as exc:
            with self._lock:
                j = self.download_jobs.get(mid)
                if j and j.get("status") != "cancelled":
                    j["status"] = "error"
                    j["error"] = str(exc)
                    j["current_file"] = f"Ошибка: {str(exc)[:100]}"

    def _download_file_single(
        self,
        url: str,
        part_file: Path,
        headers: Dict[str, str],
        cancel_evt: threading.Event,
        on_chunk: Any,
    ) -> None:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp, open(part_file, "wb") as fp:
            while not cancel_evt.is_set():
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                fp.write(buf)
                on_chunk(len(buf))

    def _download_file_parallel(
        self,
        url: str,
        part_file: Path,
        total_size: int,
        headers: Dict[str, str],
        cancel_evt: threading.Event,
        on_chunk: Any,
        n_streams: int = 6,
    ) -> None:
        # Pre-allocate output file so parallel range threads write disjoint slices safely
        with open(part_file, "wb") as fp:
            fp.truncate(total_size)

        chunk_size = (total_size + n_streams - 1) // n_streams
        ranges: List[Tuple[int, int]] = []
        for i in range(n_streams):
            s = i * chunk_size
            e = min(total_size - 1, (i + 1) * chunk_size - 1)
            if s <= e:
                ranges.append((s, e))

        def fetch_range(start_b: int, end_b: int) -> None:
            pos = start_b
            retries = 0
            while pos <= end_b and not cancel_evt.is_set():
                try:
                    rh = dict(headers)
                    rh["Range"] = f"bytes={pos}-{end_b}"
                    req = urllib.request.Request(url, headers=rh)
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        with open(part_file, "r+b") as fp:
                            fp.seek(pos)
                            while pos <= end_b and not cancel_evt.is_set():
                                buf = resp.read(256 * 1024)
                                if not buf:
                                    break
                                take = min(len(buf), end_b - pos + 1)
                                fp.write(buf[:take])
                                pos += take
                                on_chunk(take)
                except Exception:
                    retries += 1
                    if retries >= 4 or cancel_evt.is_set():
                        raise
                    time.sleep(1.2 * retries)

        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            futs = [ex.submit(fetch_range, s, e) for s, e in ranges]
            for fut in as_completed(futs):
                fut.result()
