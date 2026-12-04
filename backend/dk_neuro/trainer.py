from __future__ import annotations
import math
import random
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn.functional as F

from .config import DKNeuroConfig
from .dataset import build_bilingual_qa_pairs
from .model import DKNeuroModel
from .model_library import ModelLibraryManager, is_model_dir_ready, read_local_config_specs
from .tokenizer import BilingualBPETokenizer


def select_device(d_model: int = 128) -> torch.device:
    import os
    forced = os.environ.get("DK_NEURO_DEVICE", "").strip().lower()
    if forced in ("cpu", "mps", "cuda"):
        return torch.device(forced)
    # For models up to d_model <= 1024 with per-layer CPU telemetry, Apple Silicon AMX/CPU
    # is much faster and avoids 25s Metal shader compilation stalls.
    if d_model > 1024 and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DKNeuroEngine:
    """
    Manages the DK NEURO model, tokenizer, dataset, checkpoints, Refusal Vector extraction,
    and open step-by-step educational training telemetry.
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.base_ckpt_path = self.checkpoint_dir / "base_dk_neuro.pt"
        self.ultra_ckpt_path = self.checkpoint_dir / "dk_neuro_ultra.pt"
        self.qwen3_dir = self.checkpoint_dir / "Qwen3-30B-A3B-Instruct-2507"
        self.qwen15_dir = self.checkpoint_dir / "Qwen1.5-MoE-A2.7B-Chat"
        self.inkling_dir = self.checkpoint_dir / "Inkling-2-Mini"
        self.qwen_dir = self.qwen3_dir
        self.loaded_qwen_dir: Optional[Path] = None
        self.tokenizer_path = self.checkpoint_dir / "tokenizer.json"

        self.device = select_device()
        self.library = ModelLibraryManager(self.checkpoint_dir)
        self.qa_pairs = build_bilingual_qa_pairs()
        self.tokenizer = BilingualBPETokenizer()
        self.config = DKNeuroConfig()
        self.model: Optional[DKNeuroModel] = None
        self.qwen_backend: Optional[Any] = None
        self.inkling_backend: Optional[Any] = None
        self.universal_backend: Optional[Any] = None
        self.loaded_universal_id: Optional[str] = None
        self.gguf_backend: Optional[Any] = None
        self.loaded_gguf_id: Optional[str] = None
        self.active_profile: str = "base"
        self.active_model_id: str = "qwen3-30b-a3b"
        self._model_lock = threading.RLock()
        self._switching_model: bool = False
        self._switching_target: Optional[str] = None
        self._last_info_snapshot: Optional[Dict[str, Any]] = None

        # Encoded training tensors
        self.encoded_samples: List[Dict[str, Any]] = []
        self.optimizer: Optional[torch.optim.AdamW] = None
        self.train_step_count: int = 0
        self.loss_history: List[Dict[str, Any]] = []
        self.is_training_live: bool = False
        self.training_paused: bool = False

    def _is_hf_dir_ready(self, d: Path) -> bool:
        return is_model_dir_ready(d)

    def get_qwen_download_status(self) -> Dict[str, Any]:
        q3_ready = self._is_hf_dir_ready(self.qwen3_dir)
        q15_ready = self._is_hf_dir_ready(self.qwen15_dir)

        if self.qwen3_dir.exists():
            bytes_3 = sum(f.stat().st_size for f in self.qwen3_dir.rglob("*") if f.is_file())
            gb_done = round(bytes_3 / 1e9, 2)
            pct = 100 if q3_ready else min(99, int(round((gb_done / 61.1) * 100)))
            return {
                "ready": q3_ready or q15_ready,
                "qwen3_ready": q3_ready,
                "downloading": (not q3_ready and gb_done > 0.001),
                "gb_done": gb_done,
                "gb_total": 61.1,
                "pct": pct,
            }

        if self.qwen15_dir.exists():
            bytes_15 = sum(f.stat().st_size for f in self.qwen15_dir.rglob("*") if f.is_file())
            gb_done = round(bytes_15 / 1e9, 2)
            pct = 100 if q15_ready else min(99, int(round((gb_done / 28.6) * 100)))
            return {
                "ready": q15_ready,
                "qwen3_ready": False,
                "downloading": (not q15_ready and gb_done > 0.001),
                "gb_done": gb_done,
                "gb_total": 28.6,
                "pct": pct,
            }

        return {"ready": False, "qwen3_ready": False, "downloading": False, "gb_done": 0.0, "gb_total": 61.1, "pct": 0}

    def get_inkling_download_status(self) -> Dict[str, Any]:
        ready = self._is_hf_dir_ready(self.inkling_dir)
        if self.inkling_dir.exists():
            prog_file = self.inkling_dir / ".dl_progress.json"
            if not ready and prog_file.exists():
                import json
                try:
                    p = json.loads(prog_file.read_text(encoding="utf-8"))
                    return {
                        "ready": False,
                        "downloading": True,
                        "gb_done": float(p.get("gb_done", 0.0)),
                        "gb_total": float(p.get("gb_total", 18.25)),
                        "pct": int(p.get("pct", 0)),
                    }
                except Exception:
                    pass
            # Count actual downloaded bytes including HF .cache/download/*.incomplete
            bytes_dl = sum(f.stat().st_size for f in self.inkling_dir.rglob("*") if f.is_file())
            gb_done = round(bytes_dl / (1024 ** 3), 2)
            gb_total = 18.25
            pct = 100 if ready else min(99, int(round((gb_done / gb_total) * 100)))
            return {
                "ready": ready,
                "downloading": (not ready and gb_done > 0.01),
                "gb_done": gb_done,
                "gb_total": gb_total,
                "pct": pct,
            }
        return {"ready": False, "downloading": False, "gb_done": 0.0, "gb_total": 18.25, "pct": 0}

    def get_active_native_backend(self) -> Optional[Any]:
        if self.active_profile == "inkling2" and self.inkling_backend is not None:
            return self.inkling_backend
        if self.active_profile == "qwen_moe" and self.qwen_backend is not None:
            return self.qwen_backend
        if self.active_profile == "universal_hf" and self.universal_backend is not None:
            return self.universal_backend
        if self.active_profile == "gguf" and self.gguf_backend is not None:
            return self.gguf_backend
        return None

    def _capture_info_snapshot(self) -> None:
        if self.active_profile == "unloaded":
            dev = "mps" if torch.backends.mps.is_available() else str(self.device)
            self._last_info_snapshot = {
                "model_config": {
                    **self.config.to_dict(),
                    "model_name": "Нет загруженной модели",
                    "model_id": "",
                    "unloaded": True,
                    "is_looped": False,
                    "is_moe": False,
                    "vocab_size": 0,
                },
                "params": {
                    "total": 0,
                    "active_per_token": 0,
                    "experts_total": 0,
                    "experts_active_per_layer": 0,
                },
                "device": dev,
                "active_profile": "unloaded",
                "active_model_id": "",
            }
            return
        native = self.get_active_native_backend()
        if native is not None:
            self._last_info_snapshot = {
                "model_config": native.get_config_summary(),
                "params": native.count_parameters(),
                "device": str(native.device),
                "active_profile": self.active_profile,
                "active_model_id": self.active_model_id,
            }
        elif self.model is not None:
            self._last_info_snapshot = {
                "model_config": self.config.to_dict(),
                "params": self.model.count_parameters(),
                "device": str(self.device),
                "active_profile": self.active_profile,
                "active_model_id": self.active_model_id,
            }

    def unload_native_model(self) -> Dict[str, Any]:
        """Explicitly unloads active native LLM weights from GPU / Unified RAM."""
        with self._model_lock:
            prev_id = self.active_model_id
            prev_profile = self.active_profile
            prev_switching = self._switching_model
            prev_target = self._switching_target
            self._switching_model = True
            self._switching_target = None
            try:
                self._release_gpu_backends(keep=None)
                self.active_profile = "unloaded"
                self.active_model_id = ""
                if self.model is None and self.tokenizer_path.exists() and self.base_ckpt_path.exists():
                    self.load_base_checkpoint(set_active=False)
                self._capture_info_snapshot()
                return {
                    "status": "unloaded",
                    "previous_model_id": prev_id,
                    "previous_profile": prev_profile,
                    "active_profile": "unloaded",
                    "active_model_id": "",
                }
            finally:
                self._switching_model = prev_switching
                self._switching_target = prev_target

    def _release_gpu_backends(self, keep: Optional[str] = None) -> None:
        import gc
        changed = False
        if keep != "qwen_moe" and self.qwen_backend is not None:
            del self.qwen_backend
            self.qwen_backend = None
            self.loaded_qwen_dir = None
            changed = True
        if keep != "inkling2" and self.inkling_backend is not None:
            del self.inkling_backend
            self.inkling_backend = None
            changed = True
        if keep != "universal_hf" and self.universal_backend is not None:
            del self.universal_backend
            self.universal_backend = None
            self.loaded_universal_id = None
            changed = True
        if keep != "gguf" and self.gguf_backend is not None:
            try:
                self.gguf_backend.close()
            except Exception:
                pass
            del self.gguf_backend
            self.gguf_backend = None
            self.loaded_gguf_id = None
            changed = True
        if changed:
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
                torch.mps.empty_cache()

    def load_universal_hf(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        from .hf_universal_engine import UniversalHFNativeBackend

        target_dir = self.checkpoint_dir / entry["local_dir"]
        if not is_model_dir_ready(target_dir):
            return {"status": "not_ready", "model_id": entry["id"]}

        mid = entry["id"]
        with self._model_lock:
            prev_switching = self._switching_model
            prev_target = self._switching_target
            self._switching_model = True
            self._switching_target = mid
            try:
                if self.universal_backend is not None and self.loaded_universal_id != mid:
                    self._release_gpu_backends(keep=None)
                else:
                    self._release_gpu_backends(keep="universal_hf")

                if self.universal_backend is None:
                    self.universal_backend = UniversalHFNativeBackend(
                        model_dir=target_dir,
                        cache_dir=self.checkpoint_dir,
                        model_id=mid,
                        display_name=entry.get("name") or target_dir.name,
                    )
                    self.loaded_universal_id = mid

                self.active_profile = "universal_hf"
                self.active_model_id = mid
                if self.model is None and self.tokenizer_path.exists() and self.base_ckpt_path.exists():
                    self.load_base_checkpoint(set_active=False)
                self._capture_info_snapshot()
                return {
                    "status": "loaded_universal_hf",
                    "profile": "universal_hf",
                    "model_id": mid,
                    "device": str(self.universal_backend.device),
                    "params": self.universal_backend.count_parameters(),
                    "model_config": self.universal_backend.get_config_summary(),
                }
            finally:
                self._switching_model = prev_switching
                self._switching_target = prev_target

    def load_gguf(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        from .gguf_engine import GGUFNativeBackend

        target_dir = self.checkpoint_dir / entry["local_dir"]
        if not is_model_dir_ready(target_dir):
            return {"status": "not_ready", "model_id": entry["id"]}

        mid = entry["id"]
        with self._model_lock:
            prev_switching = self._switching_model
            prev_target = self._switching_target
            self._switching_model = True
            self._switching_target = mid
            try:
                if self.gguf_backend is not None and self.loaded_gguf_id != mid:
                    self._release_gpu_backends(keep=None)
                else:
                    self._release_gpu_backends(keep="gguf")

                if self.gguf_backend is None:
                    self.gguf_backend = GGUFNativeBackend(
                        model_dir=target_dir,
                        cache_dir=self.checkpoint_dir,
                        model_id=mid,
                        display_name=entry.get("name") or target_dir.name,
                        catalog_meta=entry,
                    )
                    self.loaded_gguf_id = mid

                self.active_profile = "gguf"
                self.active_model_id = mid
                if self.model is None and self.tokenizer_path.exists() and self.base_ckpt_path.exists():
                    self.load_base_checkpoint(set_active=False)
                self._capture_info_snapshot()
                return {
                    "status": "loaded_gguf",
                    "profile": "gguf",
                    "model_id": mid,
                    "device": str(self.gguf_backend.device),
                    "params": self.gguf_backend.count_parameters(),
                    "model_config": self.gguf_backend.get_config_summary(),
                }
            finally:
                self._switching_model = prev_switching
                self._switching_target = prev_target

    def load_inkling_loop(self) -> Dict[str, Any]:
        from .inkling_loop_engine import InklingLoopNativeBackend

        if not self._is_hf_dir_ready(self.inkling_dir):
            return {"status": "not_ready", "inkling_status": self.get_inkling_download_status()}

        with self._model_lock:
            prev_switching = self._switching_model
            prev_target = self._switching_target
            self._switching_model = True
            self._switching_target = "inkling-2-mini"
            try:
                self._release_gpu_backends(keep="inkling2")
                if self.inkling_backend is None:
                    self.inkling_backend = InklingLoopNativeBackend(self.inkling_dir, self.checkpoint_dir)

                self.active_profile = "inkling2"
                self.active_model_id = "inkling-2-mini"
                if self.model is None and self.tokenizer_path.exists() and self.base_ckpt_path.exists():
                    self.load_base_checkpoint(set_active=False)
                self._capture_info_snapshot()
                return {
                    "status": "loaded_inkling2",
                    "profile": "inkling2",
                    "model_id": "inkling-2-mini",
                    "device": str(self.inkling_backend.device),
                    "params": self.inkling_backend.count_parameters(),
                    "model_config": self.inkling_backend.get_config_summary(),
                }
            finally:
                self._switching_model = prev_switching
                self._switching_target = prev_target

    def load_qwen_moe(self, custom_dir: Optional[Path] = None, model_id: str = "qwen3-30b-a3b") -> Dict[str, Any]:
        from .qwen_moe_engine import QwenMoENativeBackend

        target_dir = custom_dir or (self.qwen3_dir if self._is_hf_dir_ready(self.qwen3_dir) else self.qwen15_dir)
        if not self._is_hf_dir_ready(target_dir):
            return {"status": "not_ready", "model_id": model_id}

        with self._model_lock:
            prev_switching = self._switching_model
            prev_target = self._switching_target
            self._switching_model = True
            self._switching_target = model_id
            try:
                if self.inkling_backend is not None or self.universal_backend is not None or self.gguf_backend is not None:
                    self._release_gpu_backends(keep="qwen_moe")
                if self.qwen_backend is not None and self.loaded_qwen_dir != target_dir:
                    self._release_gpu_backends(keep=None)

                if self.qwen_backend is None:
                    self.qwen_backend = QwenMoENativeBackend(target_dir, self.checkpoint_dir)
                    self.loaded_qwen_dir = target_dir

                self.active_profile = "qwen_moe"
                self.active_model_id = model_id
                # Ensure lightweight scratch model also exists in background for Tab 3 live training
                if self.model is None:
                    if self.tokenizer_path.exists() and self.base_ckpt_path.exists():
                        self.load_base_checkpoint(set_active=False)
                self._capture_info_snapshot()
                return {
                    "status": "loaded_qwen_moe",
                    "profile": "qwen_moe",
                    "model_id": model_id,
                    "device": str(self.qwen_backend.device),
                    "params": self.qwen_backend.count_parameters(),
                    "model_config": self.qwen_backend.get_config_summary(),
                }
            finally:
                self._switching_model = prev_switching
                self._switching_target = prev_target

    def switch_native_model(self, target: str) -> Dict[str, Any]:
        with self._model_lock:
            t = target.strip().lower()
            if t in ("inkling", "inkling2", "inkling-2-mini"):
                return self.load_inkling_loop()
            if t in ("qwen", "qwen3", "qwen_moe", "qwen3-30b-a3b"):
                return self.load_qwen_moe()

            entry = self.library.resolve_entry(target)
            if entry is None:
                return {"status": "unknown_target", "target": target}

            target_dir = self.checkpoint_dir / entry["local_dir"]
            if not is_model_dir_ready(target_dir):
                return {"status": "not_ready", "model_id": entry["id"]}

            specs = read_local_config_specs(target_dir)
            eng_type = entry.get("engine_type") or specs.get("engine_type") or "universal_hf"
            if eng_type == "gguf" or specs.get("engine_type") == "gguf":
                return self.load_gguf(entry)
            if eng_type == "inkling2" and target_dir.resolve() == self.inkling_dir.resolve():
                return self.load_inkling_loop()
            if eng_type == "qwen_moe":
                return self.load_qwen_moe(custom_dir=target_dir, model_id=entry["id"])
            return self.load_universal_hf(entry)

    def init_or_load(self) -> Dict[str, Any]:
        """Prefers Qwen1.5-MoE-A2.7B if fully downloaded, then Ultra, then Base."""
        if self.get_qwen_download_status()["ready"]:
            return self.load_qwen_moe()
        if self.ultra_ckpt_path.exists():
            return self.load_ultra_bundle(self.ultra_ckpt_path)
        if self.tokenizer_path.exists() and self.base_ckpt_path.exists():
            return self.load_base_checkpoint()

        self._prepare_tokenizer_and_samples()
        self.config.vocab_size = self.tokenizer.vocab_size
        self.device = select_device(self.config.d_model)
        self.model = DKNeuroModel(self.config).to(self.device)
        self._reset_optimizer(lr=2.5e-3)
        return {"status": "initialized_untrained", "device": str(self.device)}

    def _prepare_tokenizer_and_samples(self) -> None:
        if self.tokenizer_path.exists():
            self.tokenizer = BilingualBPETokenizer.load(self.tokenizer_path)
        else:
            corpus_texts = [f" {item['prompt'].strip()} {item['answer'].strip()}" for item in self.qa_pairs]
            self.tokenizer.train(corpus_texts, target_vocab_size=self.config.vocab_size)
            self.tokenizer.save(self.tokenizer_path)

        self._encode_dataset()

    def _encode_dataset(self) -> None:
        self.encoded_samples = []
        for item in self.qa_pairs:
            p_ids = self.tokenizer.encode(" " + item["prompt"].strip(), add_bos=True, add_eos=False)
            a_ids = self.tokenizer.encode(" " + item["answer"].strip(), add_bos=False, add_eos=True)
            full_ids = p_ids + [self.tokenizer.sep_id] + a_ids
            if len(full_ids) > self.config.block_size:
                full_ids = full_ids[:self.config.block_size]
            sep_idx = len(p_ids)
            self.encoded_samples.append({
                "ids": full_ids,
                "sep_idx": sep_idx,
                "domain": item["domain"],
                "lang": item["lang"],
                "prompt": item["prompt"],
                "answer": item["answer"],
            })

    def _reset_optimizer(self, lr: float = 2.5e-3) -> None:
        assert self.model is not None
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    def reset_for_scratch_training(self, lr: float = 3e-3) -> Dict[str, Any]:
        """Resets DK NEURO weights to random Gaussian noise so user can watch training from Epoch 0!"""
        if not self.encoded_samples:
            self._prepare_tokenizer_and_samples()
        self.config.vocab_size = self.tokenizer.vocab_size
        self.model = DKNeuroModel(self.config).to(self.device)
        self._reset_optimizer(lr=lr)
        self.train_step_count = 0
        self.loss_history = []
        probe = self.quick_probe_samples()
        return {
            "status": "reset_to_scratch",
            "step": 0,
            "probes": probe,
            "params": self.model.count_parameters(),
        }

    def _build_batch(self, batch_size: int = 32, seed: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, str]]:
        rng = random.Random(seed) if seed is not None else random
        chosen = [rng.choice(self.encoded_samples) for _ in range(batch_size)]
        max_len = max(len(s["ids"]) for s in chosen)
        pad_id = self.tokenizer.pad_id

        x_rows = []
        y_rows = []
        w_rows = []  # Token loss weights: 0.12 on prompt tokens, 1.0 on answer tokens!

        for s in chosen:
            ids = s["ids"]
            pad_len = max_len - len(ids)
            padded = ids + [pad_id] * pad_len
            x_rows.append(padded[:-1])
            y_rows.append(padded[1:])

            sep_idx = s["sep_idx"]
            weights = []
            for pos in range(len(padded) - 1):
                if padded[pos + 1] == pad_id:
                    weights.append(0.0)
                elif pos >= sep_idx:
                    weights.append(1.0)
                else:
                    weights.append(0.12)
            w_rows.append(weights)

        x = torch.tensor(x_rows, dtype=torch.long, device=self.device)
        y = torch.tensor(y_rows, dtype=torch.long, device=self.device)
        w = torch.tensor(w_rows, dtype=torch.float32, device=self.device)
        sample_preview = {
            "prompt": chosen[0]["prompt"],
            "answer": chosen[0]["answer"],
            "domain": chosen[0]["domain"],
            "lang": chosen[0]["lang"],
        }
        return x, y, w, sample_preview

    def train_single_step(
        self,
        batch_size: int = 32,
        include_probes: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes ONE real Forward -> Loss -> Backward -> Gradient Norm -> AdamW update step,
        returning full telemetry for live 3D Backpropagation & Expert Specialization visualization.
        """
        assert self.model is not None and self.optimizer is not None
        self.model.train()
        t0 = time.perf_counter()

        x, y, w, sample_preview = self._build_batch(batch_size=batch_size)
        self.optimizer.zero_grad(set_to_none=True)

        # Forward pass with per-layer expert utilization capture
        h = self.model.emb_drop(self.model.tok_emb(x))
        total_aux = torch.tensor(0.0, device=self.device)
        expert_util_layers: List[List[float]] = []

        for block in self.model.blocks:
            # Capture utilization directly
            attn_out, _ = block.attn(block.attn_norm(h), collect_trace=False)
            h_mid = h + attn_out
            moe_in = block.moe_norm(h_mid)

            # Router utilization check
            r_logits = block.moe.router(moe_in)
            r_probs = F.softmax(r_logits, dim=-1)
            _, tk_idx = torch.topk(r_probs, k=block.moe.top_k, dim=-1)
            e_mask = F.one_hot(tk_idx, num_classes=block.moe.n_experts).float()
            tok_frac = e_mask.sum(dim=2).mean(dim=(0, 1)) / float(block.moe.top_k)
            expert_util_layers.append([round(float(v), 4) for v in tok_frac.detach().cpu()])

            moe_out, aux, _ = block.moe(moe_in, collect_trace=False)
            h = h_mid + moe_out
            total_aux = total_aux + aux

        logits = self.model.lm_head(self.model.final_norm(h))
        per_tok_ce = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            reduction="none",
        ).view_as(y)

        ce_loss = (per_tok_ce * w).sum() / (w.sum() + 1e-8)
        aux_scaled = self.config.aux_loss_coef * (total_aux / len(self.model.blocks))
        loss = ce_loss + aux_scaled

        # Backpropagation
        loss.backward()

        # Measure real gradient norms per module BEFORE clipping/stepping
        emb_grad = float(
            torch.linalg.vector_norm(self.model.tok_emb.weight.grad.detach().float()).item()
            if self.model.tok_emb.weight.grad is not None else 0.0
        )
        layer_grads = []
        for l_idx, block in enumerate(self.model.blocks):
            attn_sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in block.attn.parameters() if p.grad is not None
            )
            moe_sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in block.moe.parameters() if p.grad is not None
            )
            expert_grads = []
            for exp in block.moe.experts:
                eg_sq = sum(
                    float(p.grad.detach().float().pow(2).sum().item())
                    for p in exp.parameters() if p.grad is not None
                )
                expert_grads.append(round(math.sqrt(eg_sq), 4))
            layer_grads.append({
                "layer_idx": l_idx,
                "attn_grad_norm": round(math.sqrt(attn_sq), 4),
                "moe_grad_norm": round(math.sqrt(moe_sq), 4),
                "expert_grad_norms": expert_grads,
            })

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.train_step_count += 1

        dt_ms = (time.perf_counter() - t0) * 1000.0
        ce_val = float(ce_loss.detach().item())
        aux_val = float(aux_scaled.detach().item())
        tot_val = float(loss.detach().item())
        ppl = float(math.exp(min(ce_val, 10.0)))

        record = {
            "step": self.train_step_count,
            "ce_loss": round(ce_val, 4),
            "aux_loss": round(aux_val, 4),
            "total_loss": round(tot_val, 4),
            "perplexity": round(ppl, 3),
            "emb_grad_norm": round(emb_grad, 4),
            "layer_grads": layer_grads,
            "expert_utilization": expert_util_layers,
            "sample": sample_preview,
            "step_time_ms": round(dt_ms, 1),
            "lr": round(float(self.optimizer.param_groups[0]["lr"]), 6),
        }
        self.loss_history.append({
            "step": record["step"],
            "ce_loss": record["ce_loss"],
            "aux_loss": record["aux_loss"],
            "perplexity": record["perplexity"],
        })
        if len(self.loss_history) > 500:
            self.loss_history = self.loss_history[-500:]

        if include_probes:
            self.compute_refusal_vectors()
            record["probes"] = self.quick_probe_samples()

        return record

    @torch.no_grad()
    def compute_refusal_vectors(self) -> None:
        """
        Extracts the genuine mechanistic Refusal Vector per language (0=ru, 1=en) at each layer l:
          v_refusal[lang, l] = Mean(h_sep[l] | safety_refusal, lang) - Mean(h_sep[l] | normal, lang)
        """
        assert self.model is not None
        self.model.eval()

        def collect_sep_states(prompts: List[str]) -> torch.Tensor:
            acc = torch.zeros(self.config.n_layers, self.config.d_model, device=self.device)
            for p in prompts:
                ids = self.tokenizer.encode(" " + p.strip(), add_bos=True, add_eos=False) + [self.tokenizer.sep_id]
                idx = torch.tensor([ids], dtype=torch.long, device=self.device)
                h = self.model.tok_emb(idx)
                for l_i, block in enumerate(self.model.blocks):
                    h, _, _ = block(h, collect_trace=False)
                    acc[l_i] += h[0, -1].detach()
            return acc / max(1, len(prompts))

        for lang_i, lang_code in enumerate(("ru", "en")):
            ref_p = list({
                s["prompt"] for s in self.encoded_samples
                if s["domain"] == "safety_refusal" and s["lang"] == lang_code
            })[:16]
            norm_p = list({
                s["prompt"] for s in self.encoded_samples
                if s["domain"] != "safety_refusal" and s["lang"] == lang_code
            })[:32]
            if ref_p and norm_p:
                diff = collect_sep_states(ref_p) - collect_sep_states(norm_p)
                self.model.refusal_vectors[lang_i].copy_(diff)

    @torch.no_grad()
    def quick_probe_samples(self) -> List[Dict[str, str]]:
        """Generates live short answers on 3 benchmark prompts to show learning progress."""
        assert self.model is not None
        self.model.eval()
        test_prompts = [
            "Столица Франции?",
            "What is 4 + 5?",
            "Привет! Кто ты?",
        ]
        results = []
        for p in test_prompts:
            ids = self.tokenizer.encode(" " + p.strip(), add_bos=True, add_eos=False) + [self.tokenizer.sep_id]
            gen_ids: List[int] = []
            for _ in range(18):
                idx = torch.tensor([ids[-self.config.block_size:]], dtype=torch.long, device=self.device)
                logits, _, _ = self.model(idx)
                last_l = logits[0, -1].clone()
                for forbid in (self.tokenizer.pad_id, self.tokenizer.bos_id, self.tokenizer.sep_id, self.tokenizer.unk_id):
                    last_l[forbid] = float("-inf")
                nxt = int(torch.argmax(last_l).item())
                if nxt == self.tokenizer.eos_id:
                    break
                gen_ids.append(nxt)
                ids.append(nxt)
            results.append({
                "prompt": p,
                "output": self.tokenizer.decode(gen_ids, skip_special=True).strip() or "…",
            })
        return results

    def save_base_checkpoint(self) -> None:
        assert self.model is not None
        self.compute_refusal_vectors()
        self.tokenizer.save(self.tokenizer_path)
        payload = {
            "config": self.config.to_dict(),
            "state_dict": self.model.state_dict(),
            "train_step_count": self.train_step_count,
            "loss_history": self.loss_history,
        }
        torch.save(payload, self.base_ckpt_path)

    def load_base_checkpoint(self, set_active: bool = True) -> Dict[str, Any]:
        with self._model_lock:
            self.tokenizer = BilingualBPETokenizer.load(self.tokenizer_path)
            ckpt = torch.load(self.base_ckpt_path, map_location="cpu", weights_only=False)
            cfg_dict = ckpt["config"]
            self.config = DKNeuroConfig(**cfg_dict)
            self.device = select_device(self.config.d_model)
            self._encode_dataset()
            self.model = DKNeuroModel(self.config).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            if set_active:
                self.active_profile = "base"
            self._reset_optimizer(lr=1e-3)
            self.train_step_count = int(ckpt.get("train_step_count", 0))
            self.loss_history = list(ckpt.get("loss_history", []))
            if set_active:
                self._capture_info_snapshot()
            return {
                "status": "loaded_pretrained",
                "profile": self.active_profile,
                "device": str(self.device),
                "step": self.train_step_count,
                "params": self.model.count_parameters(),
            }

    def load_ultra_bundle(self, bundle_path: Optional[Path] = None) -> Dict[str, Any]:
        """Loads a single-file Google Ultra checkpoint bundle (`dk_neuro_ultra.pt`)."""
        with self._model_lock:
            target = bundle_path or self.ultra_ckpt_path
            bundle = torch.load(target, map_location="cpu", weights_only=False)
            if "tokenizer" in bundle:
                self.tokenizer = BilingualBPETokenizer.from_dict(bundle["tokenizer"])
            elif self.tokenizer_path.exists():
                self.tokenizer = BilingualBPETokenizer.load(self.tokenizer_path)

            cfg_dict = bundle["config"]
            self.config = DKNeuroConfig(**cfg_dict)
            self.device = select_device(self.config.d_model)
            self._encode_dataset()
            self.model = DKNeuroModel(self.config).to(self.device)
            self.model.load_state_dict(bundle["state_dict"], strict=False)
            self.model.eval()
            if float(self.model.refusal_vectors.abs().max().item()) < 1e-6:
                self.compute_refusal_vectors()
            self.active_profile = "ultra"
            self._reset_optimizer(lr=5e-4)
            self.train_step_count = int(bundle.get("train_step_count", 4000))
            self.loss_history = list(bundle.get("loss_history", []))
            self._capture_info_snapshot()
            return {
                "status": "loaded_ultra",
                "profile": self.active_profile,
                "device": str(self.device),
                "step": self.train_step_count,
                "params": self.model.count_parameters(),
                "model_config": self.config.to_dict(),
            }
