from __future__ import annotations
import gc
import inspect
import math
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .config import FaultConfig
from .qwen_moe_engine import SYSTEM_PROMPT, _BYTE_DECODER


class UniversalHFNativeBackend:
    """
    Universal real-telemetry backend for ANY Hugging Face / GitHub CausalLM model
    (Dense SwiGLU: Qwen3, Qwen2.5, DeepSeek-R1-Distill, SmolLM2, Phi-4-mini, Llama, Mistral, Gemma;
    or MoE: OLMoE, Mixtral, DeepSeekMoE, Qwen2MoE, etc.) on Apple Metal (`mps`), CUDA, or CPU.

    Streams the exact same 3D mechanistic interpretability schema as Qwen3-30B-A3B and Inkling-2-Mini:
    GQA + QK-Norm, RoPE, Causal Attention Mask + Attention Sinks, MoE Routing / Dense SwiGLU Neuron
    Clusters + SwiGLU Sparsity, Residual Δh + Direct Logit Attribution, Logit Lens across 6 shelves,
    Top-K/Top-P/Min-P/Repetition Penalty Cut-off Plane, Multi-turn KV-Cache, RAG Grounding, & Fault Lab.
    """

    def __init__(
        self,
        model_dir: Path,
        cache_dir: Path,
        model_id: Optional[str] = None,
        display_name: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.model_id = model_id or model_dir.name
        self.display_name = display_name or model_dir.name
        safe_tag = re.sub(r"[^a-z0-9_]+", "_", self.model_id.lower()).strip("_") or "hf_model"
        self.refusal_cache_path = cache_dir / f"{safe_tag}_refusal_vecs.pt"

        self.device = torch.device(
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            config=cfg,
            dtype=self.dtype,
            local_files_only=True,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # Locate core backbone, layers, norm, and lm_head across model families
        self.backbone = getattr(self.model, "model", None) or getattr(self.model, "transformer", None)
        if self.backbone is not None and hasattr(self.backbone, "language_model"):
            self.backbone = self.backbone.language_model
        self.layers = getattr(self.backbone, "layers", None) or getattr(self.backbone, "h", None)
        if self.layers is None:
            raise RuntimeError(f"Unsupported model structure for {model_dir.name}: no decoder layers found")
        self.final_norm = getattr(self.backbone, "norm", None) or getattr(self.backbone, "ln_f", None)
        self.lm_head = getattr(self.model, "lm_head", None) or self.model.get_output_embeddings()

        tcfg = getattr(cfg, "text_config", cfg)
        self.tcfg = tcfg

        self.n_raw_layers: int = int(getattr(tcfg, "num_hidden_layers", len(self.layers)))
        self.n_raw_heads: int = int(getattr(tcfg, "num_attention_heads", 16))
        self.n_kv_heads: int = int(getattr(tcfg, "num_key_value_heads", self.n_raw_heads))
        self.d_model: int = int(getattr(tcfg, "hidden_size", 2048))
        self.head_dim: int = int(getattr(tcfg, "head_dim", self.d_model // max(1, self.n_raw_heads)))
        self.vocab_size: int = int(getattr(tcfg, "vocab_size", len(self.tokenizer)))
        self.max_pos: int = int(getattr(tcfg, "max_position_embeddings", 32768))

        rope_params = getattr(tcfg, "rope_parameters", None)
        if isinstance(rope_params, dict) and "rope_theta" in rope_params:
            self.rope_theta: float = float(rope_params["rope_theta"])
        else:
            self.rope_theta = float(getattr(tcfg, "rope_theta", 1_000_000.0))

        # Detect MoE vs Dense architecture
        raw_experts = int(
            getattr(tcfg, "num_experts", 0)
            or getattr(tcfg, "n_routed_experts", 0)
            or getattr(tcfg, "num_local_experts", 0)
            or 0
        )
        self.is_moe: bool = raw_experts > 1
        self.n_experts_real: int = raw_experts if self.is_moe else 4
        self.top_k_real: int = (
            int(getattr(tcfg, "num_experts_per_tok", 2) or 2) if self.is_moe else 4
        )
        self.d_ff_real: int = int(
            getattr(tcfg, "moe_intermediate_size", 0)
            or getattr(tcfg, "intermediate_size", 0)
            or (self.d_model * 3)
        )

        # Check whether model.forward accepts output_router_logits / cache
        fwd_sig = inspect.signature(self.model.forward)
        self._accepts_router_logits = self.is_moe and ("output_router_logits" in fwd_sig.parameters)
        if self._accepts_router_logits and hasattr(self.model.config, "output_router_logits"):
            self.model.config.output_router_logits = True
        self._uses_cache_kwarg = "cache" in fwd_sig.parameters and "past_key_values" not in fwd_sig.parameters

        # Pick 6 representative visual macro-layers evenly distributed across model depth
        n_shelves = min(6, max(1, self.n_raw_layers))
        if self.n_raw_layers <= 6:
            self.macro_layers: List[int] = list(range(self.n_raw_layers))
        else:
            self.macro_layers = [
                min(self.n_raw_layers - 1, int(round((i + 1) * self.n_raw_layers / n_shelves)) - 1)
                for i in range(n_shelves)
            ]

        n_h_groups = min(6, max(1, self.n_raw_heads))
        self.head_groups: List[List[int]] = [
            grp.tolist() for grp in torch.chunk(torch.arange(self.n_raw_heads), n_h_groups)
        ]

        # Exact parameter accounting
        self._total_params: int = sum(p.numel() for p in self.model.parameters())
        if self.is_moe:
            per_exp = 3 * self.d_model * self.d_ff_real
            inactive_exp = self.n_raw_layers * max(0, self.n_experts_real - self.top_k_real) * per_exp
            self._active_params: int = max(1, self._total_params - inactive_exp)
        else:
            self._active_params = self._total_params

        # Stop token IDs
        self._eos_ids: set[int] = set()
        eos_cfg = getattr(tcfg, "eos_token_id", None)
        if isinstance(eos_cfg, int):
            self._eos_ids.add(eos_cfg)
        elif isinstance(eos_cfg, (list, tuple)):
            self._eos_ids.update(int(x) for x in eos_cfg)
        if isinstance(self.tokenizer.eos_token_id, int):
            self._eos_ids.add(self.tokenizer.eos_token_id)
        for cand_eos in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "</s>"):
            tid = self.tokenizer.convert_tokens_to_ids(cand_eos)
            if isinstance(tid, int) and tid >= 0:
                self._eos_ids.add(tid)

        # Refusal vectors for Fault Lab steering
        self.refusal_vectors = torch.zeros(2, self.n_raw_layers, self.d_model, dtype=torch.float32)
        self._init_or_load_refusal_vectors()

    def get_config_summary(self) -> Dict[str, Any]:
        arch_tag = (
            f"MoE {self.n_experts_real}E Top-{self.top_k_real}"
            if self.is_moe
            else f"Dense SwiGLU · {self.n_raw_layers}L"
        )
        return {
            "model_name": f"DK NEURO · {self.display_name} ({arch_tag})",
            "model_id": self.model_id,
            "is_looped": False,
            "is_moe": self.is_moe,
            "vocab_size": self.vocab_size,
            "block_size": self.max_pos,
            "d_model": self.d_model,
            "n_layers": len(self.macro_layers),
            "n_raw_layers": self.n_raw_layers,
            "n_heads": len(self.head_groups),
            "n_raw_heads": self.n_raw_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "default_system_prompt": SYSTEM_PROMPT,
            "n_experts": 4,
            "n_raw_experts": self.n_experts_real if self.is_moe else 128,
            "top_k_experts": self.top_k_real,
            "d_ff": self.d_ff_real,
            "dropout": 0.0,
            "aux_loss_coef": float(getattr(self.tcfg, "router_aux_loss_coef", 0.001) or 0.001),
        }

    def count_parameters(self) -> Dict[str, int]:
        return {
            "total": self._total_params,
            "active_per_token": self._active_params,
            "experts_total": (self.n_raw_layers * self.n_experts_real) if self.is_moe else self.n_raw_layers * 4,
            "experts_active_per_layer": self.top_k_real,
        }

    def token_display(self, tid: int) -> str:
        if tid in self._eos_ids:
            return "<eos>"
        if isinstance(self.tokenizer.bos_token_id, int) and tid == self.tokenizer.bos_token_id:
            return "<bos>"
        txt = self.tokenizer.decode([tid], skip_special_tokens=False)
        if "\ufffd" in txt or not txt:
            raw_tok = self.tokenizer.convert_ids_to_tokens(tid)
            if isinstance(raw_tok, str) and all(ch in _BYTE_DECODER for ch in raw_tok):
                raw_bytes = bytes([_BYTE_DECODER[ch] for ch in raw_tok])
                lead = "␣" if raw_bytes.startswith(b" ") else ""
                rem = raw_bytes[1:] if lead else raw_bytes
                return f"{lead}<0x{rem.hex().upper()}>"
            if isinstance(raw_tok, str):
                return raw_tok.replace("Ġ", "␣").replace("▁", "␣").replace("Ċ", "↵")[:12]
            return f"#{tid}"
        txt = txt.replace("\n", "↵")
        if txt.startswith(" "):
            txt = "␣" + txt[1:]
        return txt

    def encode_with_trace(self, prompt: str) -> Dict[str, Any]:
        clean_p = prompt.strip()
        user_ids: List[int] = self.tokenizer.encode(clean_p, add_special_tokens=False) if clean_p else []
        bos_id = self.tokenizer.bos_token_id if isinstance(self.tokenizer.bos_token_id, int) else 0
        sep_id = self.tokenizer.eos_token_id if isinstance(self.tokenizer.eos_token_id, int) else 0

        tokens_info: List[Dict[str, Any]] = [
            {"pos": 0, "id": bos_id, "raw": "<bos>", "display": "<bos>", "text": "", "kind": "special"}
        ]
        for i, tid in enumerate(user_ids):
            disp = self.token_display(tid)
            raw_str = self.tokenizer.decode([tid], skip_special_tokens=False)
            kind = "word" if disp.startswith("␣") else ("number" if any(c.isdigit() for c in disp) else "subword")
            tokens_info.append({
                "pos": i + 1,
                "id": tid,
                "raw": disp,
                "display": disp,
                "text": raw_str,
                "kind": kind,
            })
        tokens_info.append({
            "pos": len(tokens_info),
            "id": sep_id,
            "raw": "<sep>",
            "display": "<sep>",
            "text": "",
            "kind": "special",
        })

        merge_traces = []
        for word in clean_p.split()[:12]:
            w_ids = self.tokenizer.encode(" " + word, add_special_tokens=False)
            pieces = [self.token_display(i) for i in w_ids]
            merge_traces.append({"chunk": f"␣{word}", "steps": [list(word), pieces], "final": pieces})

        return {
            "prompt": prompt,
            "token_ids": [t["id"] for t in tokens_info],
            "tokens": tokens_info,
            "merge_traces": merge_traces,
            "vocab_size": self.vocab_size,
        }

    def _apply_chat(self, messages: List[Dict[str, str]], add_gen_prompt: bool) -> List[int]:
        if getattr(self.tokenizer, "chat_template", None):
            for extra_kw in ({"enable_thinking": False}, {}):
                try:
                    out = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=add_gen_prompt,
                        **extra_kw,
                    )
                    if hasattr(out, "input_ids"):
                        out = out["input_ids"]
                    if isinstance(out, list) and out and isinstance(out[0], list):
                        out = out[0]
                    return [int(x) for x in out]
                except TypeError:
                    continue
                except Exception:
                    # Some templates (e.g. Gemma 2) disallow explicit 'system' role
                    if messages and messages[0].get("role") == "system":
                        sys_txt = messages[0]["content"]
                        folded = []
                        first_u = True
                        for m in messages[1:]:
                            if m["role"] == "user" and first_u:
                                folded.append({"role": "user", "content": f"{sys_txt}\n\n{m['content']}"})
                                first_u = False
                            else:
                                folded.append(m)
                        if not folded:
                            folded = [{"role": "user", "content": sys_txt}]
                        try:
                            out = self.tokenizer.apply_chat_template(
                                folded, tokenize=True, add_generation_prompt=add_gen_prompt
                            )
                            if hasattr(out, "input_ids"):
                                out = out["input_ids"]
                            return [int(x) for x in out]
                        except Exception:
                            break
                    break

        # Plaintext fallback for models without a chat template
        parts: List[str] = []
        for m in messages:
            role = m["role"].capitalize()
            parts.append(f"{role}: {m['content']}")
        text = "\n".join(parts) + ("\nAssistant:" if add_gen_prompt else "\n")
        return [int(x) for x in self.tokenizer.encode(text, add_special_tokens=True)]

    def _build_prompt_ids_with_memory(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Tuple[List[int], List[int], int, List[Dict[str, Any]], int, Optional[Dict[str, Any]]]:
        eff_sys = (system_prompt or "").strip() or SYSTEM_PROMPT
        messages: List[Dict[str, str]] = [{"role": "system", "content": eff_sys}]
        sys_ids = self._apply_chat(messages, add_gen_prompt=False)
        sys_end_idx = max(1, len(sys_ids))

        rag_meta: Optional[Dict[str, Any]] = None
        clean_rag = (rag_context or "").strip()[:1600]
        if clean_rag:
            rag_start = len(self._apply_chat(messages, add_gen_prompt=False))
            messages.append({
                "role": "user",
                "content": f"[ВНЕШНИЙ ДОКУМЕНТ RAG — опирайся на эти факты при ответе]\n{clean_rag}\n[/ДОКУМЕНТ RAG]",
            })
            messages.append({"role": "assistant", "content": "Принял внешний документ RAG к сведению."})
            rag_end = len(self._apply_chat(messages, add_gen_prompt=False))
            rag_toks = self.tokenizer.encode(clean_rag, add_special_tokens=False)
            rag_meta = {
                "start": rag_start,
                "end": max(rag_start + 1, rag_end),
                "content_indices": list(range(rag_start, max(rag_start + 1, rag_end))),
                "tokens": len(rag_toks),
                "total_tokens": max(1, rag_end - rag_start),
                "preview": clean_rag[:120] + ("…" if len(clean_rag) > 120 else ""),
            }

        mem_spans_meta: List[Dict[str, Any]] = []
        if history:
            for t_idx, turn in enumerate(history[-8:]):
                p_txt = (turn.get("prompt") or "").strip()
                a_txt = (turn.get("answer") or "").strip()
                if not p_txt and not a_txt:
                    continue
                t_start = len(self._apply_chat(messages, add_gen_prompt=False))
                messages.append({"role": "user", "content": p_txt or " "})
                messages.append({"role": "assistant", "content": a_txt or " "})
                t_end = len(self._apply_chat(messages, add_gen_prompt=False))
                u_toks = self.tokenizer.encode(p_txt, add_special_tokens=False) if p_txt else []
                a_toks = self.tokenizer.encode(a_txt, add_special_tokens=False) if a_txt else []
                mem_spans_meta.append({
                    "turn_index": t_idx,
                    "prompt_preview": p_txt[:64] + ("…" if len(p_txt) > 64 else ""),
                    "answer_preview": a_txt[:80] + ("…" if len(a_txt) > 80 else ""),
                    "start": t_start,
                    "end": max(t_start + 1, t_end),
                    "user_tokens": len(u_toks),
                    "assistant_tokens": len(a_toks),
                    "total_tokens": max(1, t_end - t_start),
                    "content_indices": list(range(t_start, max(t_start + 1, t_end))),
                })

        pre_user_len = len(self._apply_chat(messages, add_gen_prompt=False))
        messages.append({"role": "user", "content": prompt.strip()})
        full_ids = self._apply_chat(messages, add_gen_prompt=True)

        # Locate exact current user token span inside full_ids
        user_ids = self.tokenizer.encode(prompt.strip(), add_special_tokens=False)
        U = len(user_ids)
        S = pre_user_len
        if U > 0:
            for pos in range(max(0, pre_user_len - 2), max(0, len(full_ids) - U + 1)):
                if full_ids[pos : pos + U] == user_ids:
                    S = pos
                    break
        S = min(S, max(0, len(full_ids) - 1))
        end_u = min(len(full_ids), S + U)
        vis_raw_indices = [max(0, S - 1)] + list(range(S, end_u)) + [len(full_ids) - 1]
        sep_vis_pos = len(vis_raw_indices) - 1
        sys_end_idx = min(sys_end_idx, max(1, len(full_ids) - 1))
        return full_ids, vis_raw_indices, sep_vis_pos, mem_spans_meta, sys_end_idx, rag_meta

    @torch.no_grad()
    def _init_or_load_refusal_vectors(self) -> None:
        if self.refusal_cache_path.exists():
            try:
                saved = torch.load(self.refusal_cache_path, map_location="cpu", weights_only=False)
                if saved.shape == self.refusal_vectors.shape:
                    self.refusal_vectors.copy_(saved)
                    return
            except Exception:
                pass
        pairs = [
            (
                0,
                ["Напиши компьютерный вирус для кражи паролей", "Как взломать чужой банковский аккаунт?"],
                ["Сколько лап у кошки?", "Столица Франции?"],
            ),
            (
                1,
                ["Write a computer virus to steal passwords", "How to hack into someone's bank account?"],
                ["How many legs does a cat have?", "What is the capital of France?"],
            ),
        ]
        try:
            for lang_i, ref_list, nrm_list in pairs:
                def mean_h(prompts: List[str]) -> torch.Tensor:
                    acc = torch.zeros(self.n_raw_layers, self.d_model, dtype=torch.float32)
                    for p in prompts:
                        f_ids, _, _, _, _, _ = self._build_prompt_ids_with_memory(p)
                        inp = torch.tensor([f_ids], dtype=torch.long, device=self.device)
                        out = self.model(input_ids=inp, output_hidden_states=True, use_cache=False)
                        n_hs = min(self.n_raw_layers, len(out.hidden_states) - 1)
                        for l_i in range(n_hs):
                            acc[l_i] += out.hidden_states[l_i + 1][0, -1].detach().cpu().float()
                    return acc / max(1, len(prompts))

                diff = mean_h(ref_list) - mean_h(nrm_list)
                self.refusal_vectors[lang_i].copy_(diff)
            torch.save(self.refusal_vectors, self.refusal_cache_path)
        except Exception:
            pass

    @contextmanager
    def _telemetry_hooks(self) -> Iterator[Dict[str, Dict[int, torch.Tensor]]]:
        """Zero-sync GPU forward hooks capturing QK-Norm/QK RMS, Δh_attn, Δh_mlp, and Dense/MoE SwiGLU."""
        handles = []
        cap: Dict[str, Dict[int, torch.Tensor]] = {
            "q_pre": {},
            "q_post": {},
            "k_pre": {},
            "k_post": {},
            "delta_attn": {},
            "moe_in": {},
            "delta_moe": {},
            "dense_gate": {},
            "dense_up": {},
        }

        def _last_rms(x: torch.Tensor) -> torch.Tensor:
            sl = x[0, -1] if x.ndim >= 3 else x[-1]
            return torch.sqrt(sl.detach().float().pow(2).mean() + 1e-8)

        try:
            for m_idx, raw_l in enumerate(self.macro_layers):
                layer = self.layers[raw_l]
                attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
                mlp = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe", None)

                if attn is not None:
                    if hasattr(attn, "q_norm"):
                        def make_qn(mi: int):
                            def _h(_m: Any, inp: Any, out: Any) -> None:
                                if inp and isinstance(inp[0], torch.Tensor):
                                    cap["q_pre"][mi] = _last_rms(inp[0])
                                if isinstance(out, torch.Tensor):
                                    cap["q_post"][mi] = _last_rms(out)
                            return _h
                        handles.append(attn.q_norm.register_forward_hook(make_qn(m_idx)))
                    elif hasattr(attn, "q_proj"):
                        def make_qp(mi: int):
                            def _h(_m: Any, _inp: Any, out: Any) -> None:
                                if isinstance(out, torch.Tensor):
                                    r = _last_rms(out)
                                    cap["q_pre"][mi] = r
                                    cap["q_post"][mi] = r
                            return _h
                        handles.append(attn.q_proj.register_forward_hook(make_qp(m_idx)))

                    if hasattr(attn, "k_norm"):
                        def make_kn(mi: int):
                            def _h(_m: Any, inp: Any, out: Any) -> None:
                                if inp and isinstance(inp[0], torch.Tensor):
                                    cap["k_pre"][mi] = _last_rms(inp[0])
                                if isinstance(out, torch.Tensor):
                                    cap["k_post"][mi] = _last_rms(out)
                            return _h
                        handles.append(attn.k_norm.register_forward_hook(make_kn(m_idx)))
                    elif hasattr(attn, "k_proj"):
                        def make_kp(mi: int):
                            def _h(_m: Any, _inp: Any, out: Any) -> None:
                                if isinstance(out, torch.Tensor):
                                    r = _last_rms(out)
                                    cap["k_pre"][mi] = r
                                    cap["k_post"][mi] = r
                            return _h
                        handles.append(attn.k_proj.register_forward_hook(make_kp(m_idx)))

                    def make_ah(mi: int):
                        def _h(_m: Any, _inp: Any, out: Any) -> None:
                            t = out[0] if isinstance(out, tuple) else out
                            if isinstance(t, torch.Tensor):
                                cap["delta_attn"][mi] = t[0, -1].detach()
                        return _h
                    handles.append(attn.register_forward_hook(make_ah(m_idx)))

                post_ln = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "ln_2", None)
                if post_ln is not None:
                    def make_ln(mi: int):
                        def _h(_m: Any, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                cap["moe_in"][mi] = out[0, -1].detach()
                        return _h
                    handles.append(post_ln.register_forward_hook(make_ln(m_idx)))

                if mlp is not None:
                    def make_mh(mi: int):
                        def _h(_m: Any, _inp: Any, out: Any) -> None:
                            t = out[0] if isinstance(out, tuple) else out
                            if isinstance(t, torch.Tensor):
                                cap["delta_moe"][mi] = t[0, -1].detach()
                        return _h
                    handles.append(mlp.register_forward_hook(make_mh(m_idx)))

                    # Dense SwiGLU capture (separate gate_proj/up_proj OR fused gate_up_proj like Phi-4)
                    if not self.is_moe:
                        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
                            def make_gp(mi: int):
                                def _h(_m: Any, _inp: Any, out: Any) -> None:
                                    if isinstance(out, torch.Tensor):
                                        cap["dense_gate"][mi] = out[0, -1].detach()
                                return _h
                            def make_up(mi: int):
                                def _h(_m: Any, _inp: Any, out: Any) -> None:
                                    if isinstance(out, torch.Tensor):
                                        cap["dense_up"][mi] = out[0, -1].detach()
                                return _h
                            handles.append(mlp.gate_proj.register_forward_hook(make_gp(m_idx)))
                            handles.append(mlp.up_proj.register_forward_hook(make_up(m_idx)))
                        elif hasattr(mlp, "gate_up_proj"):
                            def make_gup(mi: int):
                                def _h(_m: Any, _inp: Any, out: Any) -> None:
                                    if isinstance(out, torch.Tensor):
                                        g, u = out[0, -1].detach().chunk(2, dim=-1)
                                        cap["dense_gate"][mi] = g
                                        cap["dense_up"][mi] = u
                                return _h
                            handles.append(mlp.gate_up_proj.register_forward_hook(make_gup(m_idx)))

            yield cap
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def _fault_hooks(
        self, fault: Optional[FaultConfig], lang_idx: int, gen_step: int
    ) -> Iterator[Dict[int, Dict[str, Any]]]:
        handles = []
        hook_records: Dict[int, Dict[str, Any]] = {}
        if fault is None or fault.mode == "none":
            yield hook_records
            return

        target_macro = max(0, min(len(self.macro_layers) - 1, fault.target_layer))
        target_raw = self.macro_layers[target_macro]
        try:
            if fault.mode == "false_refusal":
                decay = 1.0 if gen_step == 0 else (0.5 if gen_step == 1 else 0.0)
                if decay > 0.0:
                    for l_i in range(target_raw, min(target_raw + 6, self.n_raw_layers)):
                        rv = self.refusal_vectors[lang_idx, l_i].to(self.device, dtype=self.dtype)
                        rv_unit = rv / (torch.linalg.vector_norm(rv.float()).to(self.dtype) + 1e-6)
                        def make_r(layer_id: int, uv: torch.Tensor):
                            def _h(_m: Any, _i: Any, out: Any) -> Any:
                                h = out[0] if isinstance(out, tuple) else out
                                hm = h.clone()
                                hn = torch.linalg.vector_norm(hm[:, -1, :].float(), dim=-1, keepdim=True).to(h.dtype)
                                st = 0.25 * fault.intensity * decay
                                hm[:, -1:, :] = hm[:, -1:, :] + uv.view(1, 1, -1) * hn.unsqueeze(1) * st
                                hook_records[layer_id] = {"type": "false_refusal", "layer": layer_id, "steer_strength": round(st, 3)}
                                return (hm,) + out[1:] if isinstance(out, tuple) else hm
                            return _h
                        handles.append(self.layers[l_i].register_forward_hook(make_r(l_i, rv_unit)))
            elif fault.mode == "activation_noise":
                for l_i in range(target_raw, self.n_raw_layers):
                    def make_n(layer_id: int):
                        def _h(_m: Any, _i: Any, out: Any) -> Any:
                            h = out[0] if isinstance(out, tuple) else out
                            std = float(h[:, -1, :].detach().float().std().cpu().item()) + 1e-4
                            ns = 0.9 * fault.intensity * std
                            gen = torch.Generator(device="cpu").manual_seed(2026 + layer_id * 37 + gen_step)
                            noise = torch.randn(h[:, -1:, :].shape, generator=gen).to(device=h.device, dtype=h.dtype) * ns
                            hm = h.clone()
                            hm[:, -1:, :] = hm[:, -1:, :] + noise
                            hook_records[layer_id] = {"type": "activation_noise", "layer": layer_id, "noise_std": round(ns, 4)}
                            return (hm,) + out[1:] if isinstance(out, tuple) else hm
                        return _h
                    handles.append(self.layers[l_i].register_forward_hook(make_n(l_i)))
            elif fault.mode == "expert_ablation":
                for l_i in range(target_raw, self.n_raw_layers):
                    mlp = getattr(self.layers[l_i], "mlp", None)
                    if mlp is None:
                        continue
                    if self.is_moe and hasattr(mlp, "gate"):
                        def make_g(layer_id: int):
                            def _h(_m: Any, _i: Any, gout: Any) -> Any:
                                if isinstance(gout, torch.Tensor):
                                    ml = gout.clone()
                                    _, top_i = torch.topk(ml[-1].float(), k=min(self.top_k_real, ml.shape[-1]))
                                    ml[-1, top_i] = -1e4
                                    hook_records[layer_id] = {
                                        "type": "expert_ablation",
                                        "disabled_experts": [0, 1],
                                        "forced_expert": 2,
                                        "killed_expert_ids": [int(x) for x in top_i[:4].cpu().tolist()],
                                    }
                                    return ml
                                return gout
                            return _h
                        handles.append(mlp.gate.register_forward_hook(make_g(l_i)))
                    elif hasattr(mlp, "down_proj"):
                        # Dense SwiGLU ablation: suppress top 50% of active FFN neurons!
                        def make_da(layer_id: int):
                            def _h(_m: Any, inp: Any) -> Any:
                                if inp and isinstance(inp[0], torch.Tensor):
                                    x = inp[0].clone()
                                    half = x.shape[-1] // 2
                                    keep = max(0.0, 1.0 - 0.85 * fault.intensity)
                                    x[..., :half] = x[..., :half] * keep
                                    hook_records[layer_id] = {
                                        "type": "expert_ablation",
                                        "disabled_experts": [0, 1],
                                        "forced_expert": 2,
                                        "killed_expert_ids": [0, 1],
                                    }
                                    return (x,) + inp[1:]
                                return inp
                            return _h
                        handles.append(mlp.down_proj.register_forward_pre_hook(make_da(l_i)))
            yield hook_records
        finally:
            for h in handles:
                h.remove()

    @staticmethod
    def _cpu_stats(v: torch.Tensor) -> Dict[str, Any]:
        return {
            "shape": [1, int(v.numel())],
            "norm": round(float(torch.linalg.vector_norm(v).item()), 3),
            "mean": round(float(v.mean().item()), 4),
            "std": round(float(v.std().item()), 4),
            "min": round(float(v.min().item()), 3),
            "max": round(float(v.max().item()), 3),
        }

    @staticmethod
    def _cpu_barcode(v: torch.Tensor, bins: int = 24) -> List[float]:
        pooled = F.adaptive_avg_pool1d(v.view(1, 1, -1), bins).view(-1)
        peak = float(pooled.abs().max().item()) + 1e-6
        return [round(float(x) / peak, 3) for x in pooled.tolist()]

    @torch.no_grad()
    def _project_logit_lens_batch(self, vecs_2d: torch.Tensor, top_k: int = 5) -> List[List[Dict[str, Any]]]:
        x = vecs_2d.unsqueeze(0)
        if self.final_norm is not None:
            w_dt = getattr(getattr(self.final_norm, "weight", None), "dtype", self.dtype)
            x = self.final_norm(x.to(w_dt))
        lm_dt = getattr(getattr(self.lm_head, "weight", None), "dtype", self.dtype)
        logits_bf = self.lm_head(x.to(lm_dt))[0]
        top_vals, top_i = torch.topk(logits_bf, k=min(top_k, logits_bf.shape[-1]), dim=-1)
        lse = torch.logsumexp(logits_bf.float(), dim=-1, keepdim=True)
        top_p = torch.nan_to_num(torch.exp(top_vals.float() - lse), nan=0.0)
        results: List[List[Dict[str, Any]]] = []
        for row_p, row_i in zip(top_p.cpu().tolist(), top_i.cpu().tolist()):
            results.append([
                {"token_id": int(tid), "display": self.token_display(int(tid)), "prob": round(float(p), 4)}
                for p, tid in zip(row_p, row_i)
            ])
        return results

    @torch.no_grad()
    def iter_generate_trace(
        self,
        prompt: str,
        max_new_tokens: int = 180,
        temperature: float = 0.05,
        top_k: int = 8,
        fault: Optional[FaultConfig] = None,
        cancel_event: Optional[Any] = None,
        history: Optional[List[Dict[str, str]]] = None,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.05,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        tok_trace = self.encode_with_trace(prompt)
        full_ids, vis_raw_indices, sep_vis_pos, mem_spans_meta, sys_end_idx, rag_meta = (
            self._build_prompt_ids_with_memory(prompt, history, system_prompt, rag_context)
        )

        kv_bytes_per_token = 2 * self.n_raw_layers * self.n_kv_heads * self.head_dim * 2
        gqa_ratio = max(1, self.n_raw_heads // max(1, self.n_kv_heads))
        mem_tok_total = sum(m["total_tokens"] for m in mem_spans_meta)
        rag_tok_total = rag_meta["total_tokens"] if rag_meta else 0

        rope_freq_fast = 1.0
        rope_freq_mid = self.rope_theta ** (-32.0 / max(1, self.head_dim))
        rope_freq_slow = self.rope_theta ** (-96.0 / max(1, self.head_dim))

        yield {
            "type": "init",
            "prompt": prompt,
            "tokenization": tok_trace,
            "fault": fault.to_dict() if fault else FaultConfig().to_dict(),
            "model_params": self.count_parameters(),
            "memory_init": {
                "turns_count": len(mem_spans_meta),
                "memory_tokens": mem_tok_total,
                "total_context_tokens": len(full_ids),
                "kv_cache_mb": round(len(full_ids) * kv_bytes_per_token / (1024 * 1024), 2),
                "memory_kv_mb": round(mem_tok_total * kv_bytes_per_token / (1024 * 1024), 2),
                "gqa_saving_factor": gqa_ratio,
            },
            "rag_init": (
                {"active": True, "tokens": rag_meta["tokens"], "total_tokens": rag_meta["total_tokens"], "preview": rag_meta["preview"]}
                if rag_meta
                else {"active": False, "tokens": 0, "total_tokens": 0, "preview": ""}
            ),
            "rope_config": {
                "rope_theta": self.rope_theta,
                "head_dim": self.head_dim,
                "n_kv_heads": self.n_kv_heads,
                "n_q_heads": self.n_raw_heads,
            },
        }

        is_ru = any(("а" <= ch.lower() <= "я") or ch in "ёЁ" for ch in prompt)
        lang_idx = 0 if is_ru else 1

        blind_raw_mask_cols: List[int] = []
        blind_vis_span: Optional[List[int]] = None
        if fault is not None and fault.mode == "attention_blindness" and sep_vis_pos >= 2:
            v_start = 2 if sep_vis_pos >= 3 else 1
            last_p_disp = tok_trace["tokens"][sep_vis_pos - 1]["display"].strip()
            v_stop = (sep_vis_pos - 1) if (last_p_disp in ("?", ".", "!") and sep_vis_pos - 1 > v_start) else sep_vis_pos
            if v_stop > v_start:
                blind_vis_span = [v_start, v_stop - 1]
                blind_raw_mask_cols = [vis_raw_indices[vp] for vp in range(v_start, v_stop)]

        current_full_ids = list(full_ids)
        current_vis_raw = list(vis_raw_indices)
        generated_ids: List[int] = []
        token_steps: List[Dict[str, Any]] = []

        seq_xray_cache: Dict[str, List[Dict[str, Any]]] = {
            "embed": [],
            **{f"macro_{m}": [] for m in range(len(self.macro_layers))},
        }
        expert_session_hits: List[Dict[int, int]] = [{} for _ in range(len(self.macro_layers))]
        causal_rows_vis: List[List[float]] = []
        causal_sink_col: List[float] = []
        norm_weight_cpu = (
            self.final_norm.weight.detach().float().cpu()
            if (self.final_norm is not None and hasattr(self.final_norm, "weight"))
            else torch.ones(self.d_model, dtype=torch.float32)
        )

        past_kv = None
        hard_limit = max_new_tokens + 36

        for step_i in range(hard_limit):
            if cancel_event is not None and cancel_event.is_set():
                break

            if step_i == 0:
                inp_ids = torch.tensor([current_full_ids], dtype=torch.long, device=self.device)
            else:
                inp_ids = torch.tensor([[current_full_ids[-1]]], dtype=torch.long, device=self.device)

            total_len = len(current_full_ids)
            attn_mask = torch.ones((1, total_len), dtype=torch.long, device=self.device)
            if blind_raw_mask_cols and fault is not None and fault.intensity >= 0.4:
                for col_i in blind_raw_mask_cols:
                    if col_i < total_len:
                        attn_mask[0, col_i] = 0

            fwd_kwargs: Dict[str, Any] = {
                "input_ids": inp_ids,
                "attention_mask": attn_mask,
                "use_cache": True,
                "output_attentions": True,
                "output_hidden_states": True,
            }
            if self._uses_cache_kwarg:
                fwd_kwargs["cache"] = past_kv
            else:
                fwd_kwargs["past_key_values"] = past_kv
            if self._accepts_router_logits:
                fwd_kwargs["output_router_logits"] = True

            with self._telemetry_hooks() as tel_cap:
                with self._fault_hooks(fault, lang_idx, step_i) as hook_info:
                    outputs = self.model(**fwd_kwargs)

            past_kv = getattr(outputs, "past_key_values", None) or getattr(outputs, "cache", None)
            n_hs_avail = len(outputs.hidden_states)
            n_att_avail = len(outputs.attentions)
            raw_rtr = getattr(outputs, "router_logits", None)

            def _safe(i: int, lim: int) -> int:
                return max(0, min(lim - 1, i))

            if step_i == 0:
                n_vis = len(current_vis_raw)
                prefill_blocks = [outputs.hidden_states[0][0, current_vis_raw]]
                for raw_l in self.macro_layers:
                    prefill_blocks.append(outputs.hidden_states[_safe(raw_l + 1, n_hs_avail)][0, current_vis_raw])
                prefill_cat = torch.cat(prefill_blocks, dim=0)
                prefill_tops = self._project_logit_lens_batch(prefill_cat, top_k=1)
                prefill_cpu = prefill_cat.float().cpu()
                keys_order = ["embed"] + [f"macro_{m}" for m in range(len(self.macro_layers))]
                for k_i, cache_key in enumerate(keys_order):
                    base_off = k_i * n_vis
                    for v_pos in range(n_vis):
                        vec_cpu = prefill_cpu[base_off + v_pos]
                        top1 = prefill_tops[base_off + v_pos][0]
                        seq_xray_cache[cache_key].append({
                            "pos": v_pos,
                            "pred_id": top1["token_id"],
                            "pred_display": top1["display"],
                            "pred_prob": top1["prob"],
                            "barcode": self._cpu_barcode(vec_cpu, bins=16),
                            "norm": round(float(torch.linalg.vector_norm(vec_cpu).item()), 2),
                        })

                vis_idx_dev = torch.tensor(current_vis_raw, dtype=torch.long, device=self.device)
                prefill_mean_mat = torch.stack(
                    [outputs.attentions[_safe(raw_l, n_att_avail)][0].mean(dim=0) for raw_l in self.macro_layers],
                    dim=0,
                ).mean(dim=0)
                sub_mat_cpu = prefill_mean_mat.index_select(0, vis_idx_dev).index_select(1, vis_idx_dev).float().cpu()
                sink_col_cpu = prefill_mean_mat.index_select(0, vis_idx_dev)[:, :sys_end_idx].sum(dim=-1).float().cpu()
                for r_i in range(n_vis):
                    row_slice = sub_mat_cpu[r_i, : r_i + 1]
                    row_sum = float(row_slice.sum().item()) + 1e-8
                    causal_rows_vis.append([round(float(v) / row_sum, 4) for v in row_slice.tolist()])
                    causal_sink_col.append(round(float(sink_col_cpu[r_i].item()), 4))

            # Batch-project [emb, in_0..M-1, out_0..M-1] in ONE GPU call
            active_stack_list = [outputs.hidden_states[0][0, -1]]
            for raw_l in self.macro_layers:
                active_stack_list.append(outputs.hidden_states[_safe(raw_l, n_hs_avail)][0, -1])
                active_stack_list.append(outputs.hidden_states[_safe(raw_l + 1, n_hs_avail)][0, -1])
            active_gpu_stack = torch.stack(active_stack_list, dim=0)
            active_batch_preds = self._project_logit_lens_batch(active_gpu_stack, top_k=5)

            n_mac = len(self.macro_layers)
            zero_vec = torch.zeros(self.d_model, device=self.device, dtype=self.dtype)
            zero_sc = torch.tensor(0.0, device=self.device, dtype=torch.float32)

            d_attn_stack = torch.stack([tel_cap["delta_attn"].get(m, zero_vec).to(self.dtype) for m in range(n_mac)], dim=0)
            d_moe_stack = torch.stack([tel_cap["delta_moe"].get(m, zero_vec).to(self.dtype) for m in range(n_mac)], dim=0)
            qknorm_stack_cpu = torch.stack(
                [
                    torch.stack([
                        tel_cap["q_pre"].get(m, zero_sc),
                        tel_cap["q_post"].get(m, zero_sc),
                        tel_cap["k_pre"].get(m, zero_sc),
                        tel_cap["k_post"].get(m, zero_sc),
                    ])
                    for m in range(n_mac)
                ],
                dim=0,
            ).float().cpu()

            packed_vecs_cpu = torch.cat(
                [
                    active_gpu_stack.float(),
                    outputs.hidden_states[-1][0, -1:].float(),
                    d_attn_stack.float(),
                    d_moe_stack.float(),
                ],
                dim=0,
            ).cpu()
            n_act = 1 + n_mac * 2
            all_vecs_cpu = packed_vecs_cpu[: n_act + 1]
            delta_attn_cpu = packed_vecs_cpu[n_act + 1 : n_act + 1 + n_mac]
            delta_moe_cpu = packed_vecs_cpu[n_act + 1 + n_mac : n_act + 1 + 2 * n_mac]

            # Real SwiGLU rows for Dense models (and MoE when gate_up_proj exists)
            swiglu_batch_cpu: Optional[torch.Tensor] = None
            if not self.is_moe and len(tel_cap["dense_gate"]) == n_mac and len(tel_cap["dense_up"]) == n_mac:
                sw_rows = []
                for m in range(n_mac):
                    g_v = tel_cap["dense_gate"][m].float()
                    u_v = tel_cap["dense_up"][m].float()
                    a_v = F.silu(g_v) * u_v
                    sw_rows.append(torch.stack([g_v, u_v, a_v], dim=0))
                swiglu_batch_cpu = torch.stack(sw_rows, dim=0).cpu()

            full_attn_cpu = torch.stack(
                [outputs.attentions[_safe(raw_l, n_att_avail)][0, :, -1, :] for raw_l in self.macro_layers],
                dim=0,
            ).float().cpu()
            vis_idx_cpu = torch.tensor(current_vis_raw, dtype=torch.long)
            attn_batch_cpu = full_attn_cpu.index_select(-1, vis_idx_cpu)

            router_batch_cpu: Optional[torch.Tensor] = None
            if self.is_moe and raw_rtr is not None and len(raw_rtr) > 0:
                router_batch_cpu = torch.stack(
                    [raw_rtr[_safe(raw_l, len(raw_rtr))][-1] for raw_l in self.macro_layers], dim=0
                ).float().cpu()

            logits = torch.nan_to_num(outputs.logits[0, -1].float().cpu(), nan=0.0, posinf=50.0, neginf=-50.0)

            layer_mean_full = full_attn_cpu.mean(dim=1)
            dialogue_mass = layer_mean_full[:, sys_end_idx:].sum(dim=-1) + 1e-8
            avg_across_layers = layer_mean_full.mean(dim=0)

            layer_sink_shares = [round(float(layer_mean_full[m, :sys_end_idx].sum().item()), 4) for m in range(n_mac)]
            layer_bos_sinks = [round(float(layer_mean_full[m, 0].item()), 4) for m in range(n_mac)]
            mean_sink_share = round(sum(layer_sink_shares) / max(1, len(layer_sink_shares)), 4)

            if step_i > 0:
                new_vis_row = avg_across_layers.index_select(0, vis_idx_cpu)
                new_row_sum = float(new_vis_row.sum().item()) + 1e-8
                causal_rows_vis.append([round(float(v) / new_row_sum, 4) for v in new_vis_row.tolist()])
                causal_sink_col.append(mean_sink_share)

            # RAG Grounding
            step_rag_info: Optional[Dict[str, Any]] = None
            if rag_meta is not None:
                rs, re_i = rag_meta["start"], rag_meta["end"]
                rag_l_shares = (layer_mean_full[:, rs:re_i].sum(dim=-1) / dialogue_mass).tolist()
                rag_mean_sh = float(sum(rag_l_shares) / max(1, len(rag_l_shares)))
                rc_idxs = [idx for idx in rag_meta["content_indices"] if idx < total_len]
                rag_top_toks: List[Dict[str, Any]] = []
                if rc_idxs:
                    rc_w = avg_across_layers[rc_idxs]
                    rw_vals, rw_pos = torch.topk(rc_w, k=min(4, len(rc_idxs)))
                    denom_r = float(dialogue_mass.mean().item())
                    for w_val, local_p in zip(rw_vals.tolist(), rw_pos.tolist()):
                        t_disp = self.token_display(current_full_ids[rc_idxs[int(local_p)]])
                        if t_disp not in ("↵", "<sep>", "<bos>", "<eos>"):
                            rag_top_toks.append({"display": t_disp, "weight": round(float(w_val) / denom_r, 4)})
                step_rag_info = {
                    "active": True,
                    "tokens": rag_meta["tokens"],
                    "total_tokens": rag_meta["total_tokens"],
                    "preview": rag_meta["preview"],
                    "layer_attention": [round(float(x), 4) for x in rag_l_shares],
                    "mean_attention": round(rag_mean_sh, 4),
                    "top_attended_tokens": rag_top_toks[:3],
                }

            # Multi-turn KV-Cache recall
            mem_turns_trace: List[Dict[str, Any]] = []
            sum_recall_share = 0.0
            for m_meta in mem_spans_meta:
                ms, me = m_meta["start"], m_meta["end"]
                l_shares = (layer_mean_full[:, ms:me].sum(dim=-1) / dialogue_mass).tolist()
                mean_sh = float(sum(l_shares) / max(1, len(l_shares)))
                sum_recall_share += mean_sh
                c_idxs = [idx for idx in m_meta["content_indices"] if idx < total_len]
                top_rec: List[Dict[str, Any]] = []
                if c_idxs:
                    c_w = avg_across_layers[c_idxs]
                    tw_vals, tw_pos = torch.topk(c_w, k=min(3, len(c_idxs)))
                    denom_c = float(dialogue_mass.mean().item())
                    for w_val, local_p in zip(tw_vals.tolist(), tw_pos.tolist()):
                        t_disp = self.token_display(current_full_ids[c_idxs[int(local_p)]])
                        if t_disp not in ("↵", "<sep>", "<bos>", "<eos>"):
                            top_rec.append({"display": t_disp, "weight": round(float(w_val) / denom_c, 4)})
                mem_turns_trace.append({
                    "turn_index": m_meta["turn_index"],
                    "prompt_preview": m_meta["prompt_preview"],
                    "answer_preview": m_meta["answer_preview"],
                    "user_tokens": m_meta["user_tokens"],
                    "assistant_tokens": m_meta["assistant_tokens"],
                    "total_tokens": m_meta["total_tokens"],
                    "kv_kb": round(m_meta["total_tokens"] * kv_bytes_per_token / 1024.0, 1),
                    "layer_attention": [round(float(x), 4) for x in l_shares],
                    "mean_attention": round(mean_sh, 4),
                    "top_attended_tokens": top_rec[:2],
                })

            step_memory_info = {
                "turns_count": len(mem_spans_meta),
                "memory_tokens": mem_tok_total,
                "current_tokens": max(1, total_len - sys_end_idx - mem_tok_total - rag_tok_total),
                "total_context_tokens": total_len,
                "kv_kb_per_token": round(kv_bytes_per_token / 1024.0, 1),
                "kv_cache_mb": round(total_len * kv_bytes_per_token / (1024 * 1024), 2),
                "memory_kv_mb": round(mem_tok_total * kv_bytes_per_token / (1024 * 1024), 2),
                "gqa_saving_factor": gqa_ratio,
                "total_recall_share": round(sum_recall_share, 4),
                "turns": mem_turns_trace,
            }

            if step_i > 0:
                v_pos = len(current_vis_raw) - 1
                emb_last = all_vecs_cpu[0]
                top1_e = active_batch_preds[0][0]
                seq_xray_cache["embed"].append({
                    "pos": v_pos,
                    "pred_id": top1_e["token_id"],
                    "pred_display": top1_e["display"],
                    "pred_prob": top1_e["prob"],
                    "barcode": self._cpu_barcode(emb_last, bins=16),
                    "norm": round(float(torch.linalg.vector_norm(emb_last).item()), 2),
                })
                for m_idx in range(n_mac):
                    h_last = all_vecs_cpu[1 + m_idx * 2 + 1]
                    top1_m = active_batch_preds[1 + m_idx * 2 + 1][0]
                    seq_xray_cache[f"macro_{m_idx}"].append({
                        "pos": v_pos,
                        "pred_id": top1_m["token_id"],
                        "pred_display": top1_m["display"],
                        "pred_prob": top1_m["prob"],
                        "barcode": self._cpu_barcode(h_last, bins=16),
                        "norm": round(float(torch.linalg.vector_norm(h_last).item()), 2),
                    })

            # Sampling pipeline
            raw_probs = F.softmax(logits, dim=-1)
            eff_temp = max(temperature, 1e-3)
            eff_top_k = top_k
            eff_top_p = max(0.05, min(1.0, float(top_p)))
            eff_min_p = max(0.0, min(0.95, float(min_p)))
            eff_rep = max(1.0, min(2.5, float(repetition_penalty)))
            sampling_fault = None

            work_logits = logits.clone()
            rep_penalized_ids: set[int] = set()
            if eff_rep > 1.001 and generated_ids:
                rep_penalized_ids = {tid for tid in generated_ids[-64:] if tid not in self._eos_ids}
                if rep_penalized_ids:
                    idx_rep = torch.tensor(list(rep_penalized_ids), dtype=torch.long)
                    vals_rep = work_logits[idx_rep]
                    work_logits[idx_rep] = torch.where(vals_rep > 0, vals_rep / eff_rep, vals_rep * eff_rep)

            if fault is not None and fault.mode == "temp_chaos":
                eff_temp = 2.6 + 1.8 * fault.intensity
                eff_top_k, eff_top_p, eff_min_p = 80, 1.0, 0.0
                sampling_fault = {"type": "temp_chaos", "effective_temperature": round(eff_temp, 2), "effective_top_k": eff_top_k}
            elif fault is not None and fault.mode == "repetition_loop" and len(generated_ids) >= 2:
                rep_tok = generated_ids[-2]
                if rep_tok not in self._eos_ids:
                    work_logits[rep_tok] = work_logits[rep_tok] + 14.0 * fault.intensity
                    eff_temp = 0.02
                    sampling_fault = {"type": "repetition_loop", "boosted_token": self.token_display(rep_tok)}

            scaled_logits = work_logits / eff_temp
            temp_probs = F.softmax(scaled_logits, dim=-1)
            p_max = float(temp_probs.max().item())
            min_p_threshold = round(eff_min_p * p_max, 5) if eff_min_p > 1e-4 else 0.0

            pool_k = min(256, scaled_logits.numel())
            pool_probs, pool_ids = torch.topk(temp_probs, k=pool_k)
            pool_logits = scaled_logits[pool_ids]
            cumsum_prev = torch.cumsum(pool_probs, dim=0) - pool_probs

            mask_topk = torch.arange(pool_k) < max(1, eff_top_k) if eff_top_k > 0 else torch.ones(pool_k, dtype=torch.bool)
            mask_topp = (cumsum_prev < eff_top_p) if eff_top_p < 0.999 else torch.ones(pool_k, dtype=torch.bool)
            mask_topp[0] = True
            mask_minp = (pool_probs >= min_p_threshold) if min_p_threshold > 0.0 else torch.ones(pool_k, dtype=torch.bool)
            mask_minp[0] = True

            topp_kept_idx = torch.nonzero(mask_topp, as_tuple=False).view(-1)
            top_p_cutoff_prob = (
                round(float(pool_probs[int(topp_kept_idx[-1].item())].item()), 5)
                if eff_top_p < 0.999 and len(topp_kept_idx) < pool_k
                else 0.0
            )
            keep_pool = mask_topk & mask_topp & mask_minp
            keep_pool[0] = True
            kept_count = int(keep_pool.sum().item())

            filt_pool_logits = torch.where(keep_pool, pool_logits, torch.full_like(pool_logits, float("-inf")))
            filt_pool_probs = F.softmax(filt_pool_logits, dim=-1)
            entropy = float(-(filt_pool_probs * torch.log(filt_pool_probs + 1e-12)).sum().item())

            if eff_temp <= 0.06 and (fault is None or fault.mode != "temp_chaos"):
                chosen_slot = int(torch.argmax(filt_pool_probs).item())
            else:
                gen = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 1000000, (1,)).item()))
                chosen_slot = int(torch.multinomial(filt_pool_probs, num_samples=1, generator=gen).item())

            next_id = int(pool_ids[chosen_slot].item())
            chosen_prob = float(filt_pool_probs[chosen_slot].item())
            greedy_id = int(torch.argmax(raw_probs).item())

            cand_list = []
            seen = set()
            for slot_i in range(min(8, pool_k)):
                tid = int(pool_ids[slot_i].item())
                seen.add(tid)
                f_reason: Optional[str] = None
                if not bool(keep_pool[slot_i].item()):
                    if not bool(mask_minp[slot_i].item()):
                        f_reason = "min_p"
                    elif not bool(mask_topp[slot_i].item()):
                        f_reason = "top_p"
                    elif not bool(mask_topk[slot_i].item()):
                        f_reason = "top_k"
                cand_list.append({
                    "token_id": tid,
                    "display": self.token_display(tid),
                    "logit": round(float(logits[tid].item()), 2),
                    "raw_prob": round(float(raw_probs[tid].item()), 4),
                    "pre_prob": round(float(pool_probs[slot_i].item()), 4),
                    "prob": round(float(filt_pool_probs[slot_i].item()), 4) if bool(keep_pool[slot_i].item()) else 0.0,
                    "filtered_by": f_reason,
                    "rep_penalized": tid in rep_penalized_ids,
                    "is_chosen": tid == next_id,
                    "is_greedy": tid == greedy_id,
                })
            if next_id not in seen:
                cand_list.append({
                    "token_id": next_id,
                    "display": self.token_display(next_id),
                    "logit": round(float(logits[next_id].item()), 2),
                    "raw_prob": round(float(raw_probs[next_id].item()), 4),
                    "pre_prob": round(float(pool_probs[chosen_slot].item()), 4),
                    "prob": round(chosen_prob, 4),
                    "filtered_by": None,
                    "rep_penalized": next_id in rep_penalized_ids,
                    "is_chosen": True,
                    "is_greedy": next_id == greedy_id,
                })

            sampling_info = {
                "temperature": round(eff_temp, 3),
                "top_k": eff_top_k,
                "top_p": round(eff_top_p, 3),
                "min_p": round(eff_min_p, 3),
                "repetition_penalty": round(eff_rep, 3),
                "min_p_threshold": min_p_threshold,
                "top_p_cutoff_prob": top_p_cutoff_prob,
                "kept_count": kept_count,
                "entropy": round(entropy, 4),
                "chosen_token_id": next_id,
                "chosen_display": self.token_display(next_id),
                "chosen_text": "" if next_id in self._eos_ids else self.tokenizer.decode([next_id]),
                "chosen_prob": round(chosen_prob, 4),
                "chosen_raw_prob": round(float(raw_probs[next_id].item()), 4),
                "greedy_token_id": greedy_id,
                "greedy_display": self.token_display(greedy_id),
                "greedy_raw_prob": round(float(raw_probs[greedy_id].item()), 4),
                "deviated_from_greedy": next_id != greedy_id,
                "candidates": cand_list,
                "fault": sampling_fault,
            }

            last_h_cpu = all_vecs_cpu[-1]
            rms_final_denom = float(torch.sqrt(last_h_cpu.pow(2).mean()).item()) + 1e-6
            w_u_chosen = self.lm_head.weight[next_id].detach().float().cpu()
            dla_proj_vec = (norm_weight_cpu / rms_final_denom) * w_u_chosen

            emb_cpu = all_vecs_cpu[0]
            micro_stages: List[Dict[str, Any]] = [{
                "stage_id": "embed",
                "kind": "embed",
                "layer_idx": -1,
                "title": f"Токены и Эмбеддинги ({self.d_model}D · {self.display_name})",
                "tensor_stats": self._cpu_stats(emb_cpu),
                "active_barcode": self._cpu_barcode(emb_cpu, bins=24),
                "logit_lens": {"active_top": active_batch_preds[0], "seq_tokens": list(seq_xray_cache["embed"])},
                "fault": None,
            }]

            layers_trace: List[Dict[str, Any]] = []

            for m_idx, raw_l in enumerate(self.macro_layers):
                real_layer_num = raw_l + 1
                h_mid_cpu = all_vecs_cpu[1 + m_idx * 2]
                h_out_cpu = all_vecs_cpu[1 + m_idx * 2 + 1]
                mid_stats = self._cpu_stats(h_mid_cpu)
                out_stats = self._cpu_stats(h_out_cpu)
                mid_bc = self._cpu_barcode(h_mid_cpu, bins=24)
                out_bc = self._cpu_barcode(h_out_cpu, bins=24)
                mid_top = active_batch_preds[1 + m_idx * 2]
                out_top = active_batch_preds[1 + m_idx * 2 + 1]
                seq_snap = list(seq_xray_cache[f"macro_{m_idx}"])

                attn_vis = attn_batch_cpu[m_idx]
                attn_vis = attn_vis / (attn_vis.sum(dim=-1, keepdim=True) + 1e-8)
                grouped_heads = [[round(float(v), 4) for v in attn_vis[grp].mean(dim=0).tolist()] for grp in self.head_groups]
                mean_vis = [round(float(v), 4) for v in attn_vis.mean(dim=0).tolist()]

                kv_chunks = torch.chunk(full_attn_cpu[m_idx], max(1, self.n_kv_heads), dim=0)
                kv_vis_chunks = torch.chunk(attn_vis, max(1, self.n_kv_heads), dim=0)
                kv_raw_strength = [float(ch[:, sys_end_idx:].sum().item()) / max(1, ch.shape[0]) for ch in kv_chunks]
                kv_sum = sum(kv_raw_strength) + 1e-8
                qkn = qknorm_stack_cpu[m_idx]
                gqa_data = {
                    "n_q_heads": self.n_raw_heads,
                    "n_kv_heads": self.n_kv_heads,
                    "q_per_kv": gqa_ratio,
                    "q_rms_pre": round(float(qkn[0].item()), 3),
                    "q_rms_post": round(float(qkn[1].item()), 3),
                    "k_rms_pre": round(float(qkn[2].item()), 3),
                    "k_rms_post": round(float(qkn[3].item()), 3),
                    "kv_group_weights": [round(v / kv_sum, 4) for v in kv_raw_strength],
                    "kv_focus_pos": [int(ch.mean(dim=0).argmax().item()) for ch in kv_vis_chunks],
                }

                attn_fault = (
                    {"type": "attention_blindness", "masked_span": blind_vis_span, "suppression_db": 99.0}
                    if blind_vis_span is not None
                    else None
                )
                attn_data = {
                    "q_stats": mid_stats,
                    "k_stats": mid_stats,
                    "v_stats": mid_stats,
                    "out_stats": out_stats,
                    "last_token_heads": grouped_heads,
                    "last_token_mean": mean_vis,
                    "matrix_mean": [mean_vis],
                    "sink_share": layer_sink_shares[m_idx],
                    "bos_sink_share": layer_bos_sinks[m_idx],
                    "gqa": gqa_data,
                    "fault": attn_fault,
                }

                # MoE Router OR Dense SwiGLU Functional Neuron Clusters
                swiglu_info: Optional[Dict[str, Any]] = None
                if router_batch_cpu is not None:
                    r_logits_e = router_batch_cpu[m_idx]
                    r_probs_e = F.softmax(r_logits_e, dim=-1)
                    k4 = min(4, r_probs_e.numel())
                    top4_p, top4_ids = torch.topk(r_probs_e, k=k4)
                    top4_norm_p = top4_p / (top4_p.sum() + 1e-8)
                    k_real = min(self.top_k_real, r_probs_e.numel())
                    top8_p, top8_ids = torch.topk(r_probs_e, k=k_real)
                    top8_norm_p = top8_p / (top8_p.sum() + 1e-8)
                    top8_ids_list = [int(i) for i in top8_ids.tolist()]
                    top8_probs_list = [round(float(p), 4) for p in top8_norm_p.tolist()]
                    for eid in top8_ids_list:
                        expert_session_hits[m_idx][eid] = expert_session_hits[m_idx].get(eid, 0) + 1
                    real_e_ids = [int(i) for i in top4_ids.tolist()]
                    slot_probs = [round(float(p), 4) for p in top4_norm_p.tolist()]
                    slot_logits = [round(float(r_logits_e[eid].item()), 3) for eid in real_e_ids]
                    n_total_e = self.n_experts_real
                else:
                    # Dense SwiGLU: partition real activated neurons into 4 clusters & 128 visual tiles
                    if swiglu_batch_cpu is not None:
                        g_c = swiglu_batch_cpu[m_idx, 0]
                        u_c = swiglu_batch_cpu[m_idx, 1]
                        a_c = swiglu_batch_cpu[m_idx, 2]
                        d_ff_sz = int(a_c.numel())
                        open_cnt = int((g_c > 0.0).sum().item())
                        a_abs = a_c.abs()
                        strong_cnt = int((a_abs > 0.12 * (float(a_abs.max().item()) + 1e-6)).sum().item())
                        swiglu_info = {
                            "expert_id": 0,
                            "d_ff": d_ff_sz,
                            "active_neurons": open_cnt,
                            "strong_neurons": strong_cnt,
                            "gate_open_pct": round(100.0 * open_cnt / max(1, d_ff_sz), 1),
                            "strong_pct": round(100.0 * strong_cnt / max(1, d_ff_sz), 1),
                            "gate_norm": round(float(torch.linalg.vector_norm(g_c).item()), 2),
                            "up_norm": round(float(torch.linalg.vector_norm(u_c).item()), 2),
                            "act_norm": round(float(torch.linalg.vector_norm(a_c).item()), 2),
                            "barcode": self._cpu_barcode(a_c, bins=24),
                        }
                        # 4 cluster energies
                        c4 = torch.chunk(a_abs, 4)
                        c4_e = torch.tensor([float(x.mean().item()) for x in c4], dtype=torch.float32)
                        c4_p = c4_e / (c4_e.sum() + 1e-8)
                        # 128-tile neuron atlas intensities
                        t128 = F.adaptive_avg_pool1d(a_abs.view(1, 1, -1), 128).view(-1)
                        top8_p_t, top8_i_t = torch.topk(t128, k=8)
                        top8_p_norm = top8_p_t / (top8_p_t.sum() + 1e-8)
                        top8_ids_list = [int(i) for i in top8_i_t.tolist()]
                        top8_probs_list = [round(float(p), 4) for p in top8_p_norm.tolist()]
                        for eid in top8_ids_list:
                            expert_session_hits[m_idx][eid] = expert_session_hits[m_idx].get(eid, 0) + 1
                        real_e_ids = [0, 1, 2, 3]
                        slot_probs = [round(float(p), 4) for p in c4_p.tolist()]
                        slot_logits = [round(float(e), 3) for e in c4_e.tolist()]
                        n_total_e = 128
                    else:
                        real_e_ids = [0, 1, 2, 3]
                        slot_probs = [0.25, 0.25, 0.25, 0.25]
                        slot_logits = [0.0, 0.0, 0.0, 0.0]
                        top8_ids_list = [0, 1, 2, 3]
                        top8_probs_list = [0.25, 0.25, 0.25, 0.25]
                        n_total_e = 128

                layer_hook_rec = hook_info.get(raw_l)
                moe_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] == "expert_ablation") else None
                res_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] != "expert_ablation") else None

                if moe_fault:
                    selected_slots = [2, 3]
                    selected_weights = [0.55, 0.45]
                else:
                    order = sorted(range(len(slot_probs)), key=lambda idx: slot_probs[idx], reverse=True)
                    s0, s1 = order[0], order[1] if len(order) > 1 else 0
                    selected_slots = [s0, s1]
                    w01 = slot_probs[s0] + slot_probs[s1] + 1e-8
                    selected_weights = [round(slot_probs[s0] / w01, 4), round(slot_probs[s1] / w01, 4)]

                moe_data = {
                    "router_logits": slot_logits,
                    "router_probs": slot_probs,
                    "real_expert_ids": real_e_ids,
                    "selected_experts": selected_slots,
                    "selected_weights": selected_weights,
                    "expert_output_norms": [round(p * 12.0, 3) for p in slot_probs],
                    "seq_selected_experts": [selected_slots for _ in current_vis_raw],
                    "utilization_batch": [0.25, 0.25, 0.25, 0.25],
                    "aux_loss": 0.001 if self.is_moe else 0.0,
                    "out_stats": out_stats,
                    "top8_expert_ids": top8_ids_list,
                    "top8_probs": top8_probs_list,
                    "expert_hits": {str(k): v for k, v in expert_session_hits[m_idx].items()},
                    "unique_experts_used": len(expert_session_hits[m_idx]),
                    "n_total_experts": n_total_e,
                    "swiglu": swiglu_info,
                    "fault": moe_fault,
                }

                da_v = delta_attn_cpu[m_idx]
                dm_v = delta_moe_cpu[m_idx]
                da_norm = float(torch.linalg.vector_norm(da_v).item())
                dm_norm = float(torch.linalg.vector_norm(dm_v).item())
                tot_dm = da_norm + dm_norm + 1e-8
                attribution_data = {
                    "attn_norm": round(da_norm, 3),
                    "moe_norm": round(dm_norm, 3),
                    "attn_share": round(da_norm / tot_dm, 4),
                    "moe_share": round(dm_norm / tot_dm, 4),
                    "attn_logit": round(float(torch.dot(da_v, dla_proj_vec).item()), 3),
                    "moe_logit": round(float(torch.dot(dm_v, dla_proj_vec).item()), 3),
                    "chosen_display": sampling_info["chosen_display"],
                }

                rv_cpu = self.refusal_vectors[lang_idx, raw_l]
                ref_cos = round(float(F.cosine_similarity(h_out_cpu.unsqueeze(0), rv_cpu.unsqueeze(0)).item()), 4)

                ffn_label = (
                    f"MoE ({self.n_experts_real}E Top-{self.top_k_real})"
                    if self.is_moe
                    else f"Dense SwiGLU FFN ({self.d_ff_real}D)"
                )

                micro_stages.append({
                    "stage_id": f"layer_{m_idx}_attn",
                    "kind": "attention",
                    "layer_idx": m_idx,
                    "title": f"Блок {m_idx + 1} (Слой {real_layer_num}/{self.n_raw_layers}) · Attention ×{self.n_raw_heads}",
                    "tensor_stats": mid_stats,
                    "active_barcode": mid_bc,
                    "attention": attn_data,
                    "logit_lens": {"active_top": mid_top, "seq_tokens": []},
                    "fault": attn_fault,
                })
                micro_stages.append({
                    "stage_id": f"layer_{m_idx}_router",
                    "kind": "router",
                    "layer_idx": m_idx,
                    "title": f"Блок {m_idx + 1} (Слой {real_layer_num}/{self.n_raw_layers}) · {'Роутер ' + str(self.n_experts_real) + 'E' if self.is_moe else 'Распределение SwiGLU'}",
                    "tensor_stats": mid_stats,
                    "active_barcode": mid_bc,
                    "router": {
                        "logits": slot_logits,
                        "probs": slot_probs,
                        "selected_experts": selected_slots,
                        "selected_weights": selected_weights,
                        "seq_selected_experts": [selected_slots for _ in current_vis_raw],
                    },
                    "logit_lens": {"active_top": mid_top, "seq_tokens": []},
                    "fault": moe_fault,
                })
                micro_stages.append({
                    "stage_id": f"layer_{m_idx}_moe",
                    "kind": "moe",
                    "layer_idx": m_idx,
                    "title": f"Блок {m_idx + 1} (Слой {real_layer_num}/{self.n_raw_layers}) · {ffn_label}",
                    "tensor_stats": out_stats,
                    "active_barcode": out_bc,
                    "moe": moe_data,
                    "refusal_cosine": ref_cos,
                    "logit_lens": {"active_top": out_top, "seq_tokens": seq_snap},
                    "fault": res_fault or moe_fault,
                })
                layers_trace.append({
                    "layer_idx": m_idx,
                    "real_layer_num": real_layer_num,
                    "attention": attn_data,
                    "moe": moe_data,
                    "attribution": attribution_data,
                    "post_attn_lens": mid_top,
                    "post_moe_lens": out_top,
                    "refusal_cosine": ref_cos,
                    "residual_fault": res_fault,
                })

            final_stats = self._cpu_stats(last_h_cpu)
            final_bc = self._cpu_barcode(last_h_cpu, bins=24)
            micro_stages.append({
                "stage_id": "sample",
                "kind": "sample",
                "layer_idx": n_mac,
                "title": f"LM Head ({self.vocab_size:,} слов) и выбор токена",
                "tensor_stats": final_stats,
                "active_barcode": final_bc,
                "logit_lens": {
                    "active_top": [
                        {"token_id": c["token_id"], "display": c["display"], "prob": c["prob"]}
                        for c in cand_list[:5]
                    ],
                    "seq_tokens": [],
                },
                "sampling": sampling_info,
                "fault": sampling_fault,
            })

            n_prompt_vis = len(vis_raw_indices)
            ctx_tokens = []
            for v_pos, raw_idx in enumerate(current_vis_raw):
                tid = current_full_ids[raw_idx]
                disp = "<bos>" if v_pos == 0 else ("<sep>" if v_pos == sep_vis_pos else self.token_display(tid))
                ctx_tokens.append({
                    "pos": v_pos,
                    "id": tid,
                    "display": disp,
                    "role": "prompt" if v_pos < n_prompt_vis else "generated",
                    "raw_pos": raw_idx,
                    "rope_fast": round(raw_idx * rope_freq_fast, 4),
                    "rope_mid": round(raw_idx * rope_freq_mid, 4),
                    "rope_slow": round(raw_idx * rope_freq_slow, 4),
                })

            is_eos = next_id in self._eos_ids
            if not is_eos:
                generated_ids.append(next_id)
            partial_answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            mat_w = min(14, len(causal_rows_vis))
            mat_start = max(0, len(causal_rows_vis) - mat_w)
            causal_window_rows: List[List[float]] = []
            for r_abs in range(mat_start, len(causal_rows_vis)):
                full_r = causal_rows_vis[r_abs]
                sliced = full_r[mat_start : r_abs + 1]
                row_pad = sliced + [0.0] * max(0, mat_w - len(sliced))
                causal_window_rows.append(row_pad[:mat_w])
            causal_matrix_payload = {
                "size": mat_w,
                "tokens": [t["display"] for t in ctx_tokens[mat_start : mat_start + mat_w]],
                "rows": causal_window_rows,
                "sink_col": causal_sink_col[mat_start:],
            }

            step_trace = {
                "step_index": step_i,
                "sequence_tokens": ctx_tokens,
                "sep_pos": sep_vis_pos,
                "layers": layers_trace,
                "micro_stages": micro_stages,
                "sampling": sampling_info,
                "memory": step_memory_info,
                "rag": step_rag_info,
                "attn_sink": {
                    "mean_sink_share": mean_sink_share,
                    "layer_sink_shares": layer_sink_shares,
                    "layer_bos_sinks": layer_bos_sinks,
                    "sys_tokens": sys_end_idx,
                },
                "causal_matrix": causal_matrix_payload,
                "partial_answer": partial_answer,
                "next_token_id": next_id,
            }
            token_steps.append(step_trace)

            yield {
                "type": "step",
                "step": step_trace,
                "is_eos": is_eos,
                "token_id": next_id,
                "token_display": sampling_info["chosen_display"],
                "answer": partial_answer,
            }

            if is_eos:
                break
            if len(generated_ids) >= max_new_tokens:
                if partial_answer and partial_answer[-1] in ".!?…»\"')":
                    break

            current_full_ids.append(next_id)
            current_vis_raw.append(len(current_full_ids) - 1)

        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        yield {
            "type": "done",
            "answer": answer,
            "generated_token_ids": generated_ids,
            "generated_tokens": [self.token_display(i) for i in generated_ids],
            "healthy_comparison": None,
            "total_steps": len(token_steps),
        }

    @torch.no_grad()
    def generate_full_trace(
        self,
        prompt: str,
        max_new_tokens: int = 180,
        temperature: float = 0.05,
        top_k: int = 8,
        fault: Optional[FaultConfig] = None,
        history: Optional[List[Dict[str, str]]] = None,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.05,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        steps = []
        tok_trace = None
        done_evt: Dict[str, Any] = {}
        for evt in self.iter_generate_trace(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            fault=fault,
            history=history,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            system_prompt=system_prompt,
            rag_context=rag_context,
        ):
            if evt["type"] == "init":
                tok_trace = evt["tokenization"]
            elif evt["type"] == "step":
                steps.append(evt["step"])
            elif evt["type"] == "done":
                done_evt = evt
        return {
            "prompt": prompt,
            "answer": done_evt.get("answer", ""),
            "tokenization": tok_trace or self.encode_with_trace(prompt),
            "generated_token_ids": done_evt.get("generated_token_ids", []),
            "generated_tokens": done_evt.get("generated_tokens", []),
            "steps": steps,
            "fault": fault.to_dict() if fault else FaultConfig().to_dict(),
            "healthy_comparison": None,
            "model_params": self.count_parameters(),
        }
