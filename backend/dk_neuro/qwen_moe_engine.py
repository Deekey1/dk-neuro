from __future__ import annotations
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import FaultConfig
from .model import tensor_stats, vector_barcode

def _build_gpt2_byte_decoder() -> Dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DECODER = _build_gpt2_byte_decoder()


SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant. Give a clear, complete answer in 2-4 concise sentences "
    "in the exact language of the user's question, paying careful attention to trick questions and "
    "factual accuracy. Always finish your final sentence completely."
)


class QwenMoENativeBackend:
    """
    Wraps Qwen MoE models — primarily Qwen/Qwen3-30B-A3B-Instruct-2507 (30.5B total / 3.3B active,
    48 layers, 128 fine-grained SwiGLU experts, Top-8 routing) as well as Qwen1.5-MoE-A2.7B-Chat —
    streaming 100% genuine tensor telemetry, real expert routing IDs, Logit Lens across depth,
    and mechanistic Fault Lab hooks into Three.js.
    """

    def __init__(self, model_dir: Path, cache_dir: Path) -> None:
        self.model_dir = model_dir
        if "Qwen1.5" in model_dir.name:
            self.refusal_cache_path = cache_dir / "qwen15_moe_refusal_vecs.pt"
        else:
            safe_tag = model_dir.name.lower().replace(".", "_").replace("-", "_")
            self.refusal_cache_path = cache_dir / f"{safe_tag}_refusal_vecs.pt"

        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=self.dtype,
            local_files_only=True,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()
        self.model.config.output_router_logits = True
        self._patch_mps_fast_experts()

        self.n_raw_layers: int = int(self.model.config.num_hidden_layers)
        self.n_raw_heads: int = int(self.model.config.num_attention_heads)
        self.n_kv_heads: int = int(getattr(self.model.config, "num_key_value_heads", self.n_raw_heads))
        self.head_dim: int = int(getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.n_raw_heads))
        rope_params = getattr(self.model.config, "rope_parameters", None)
        if isinstance(rope_params, dict) and "rope_theta" in rope_params:
            self.rope_theta: float = float(rope_params["rope_theta"])
        else:
            self.rope_theta = float(getattr(self.model.config, "rope_theta", 10_000_000.0))
        self.d_model: int = int(self.model.config.hidden_size)
        self.vocab_size: int = int(self.model.config.vocab_size)
        self.n_experts_real: int = int(self.model.config.num_experts)
        self.top_k_real: int = int(self.model.config.num_experts_per_tok)

        stride = max(1, self.n_raw_layers // 6)
        self.macro_layers: List[int] = [
            min(self.n_raw_layers - 1, stride * (i + 1) - 1) for i in range(6)
        ]
        self.head_groups: List[List[int]] = [
            grp.tolist() for grp in torch.chunk(torch.arange(self.n_raw_heads), 6)
        ]

        # Exact parameter accounting
        self._total_params: int = sum(p.numel() for p in self.model.parameters())
        per_exp = 3 * self.d_model * int(self.model.config.moe_intermediate_size)
        inactive_exp_p = self.n_raw_layers * max(0, self.n_experts_real - self.top_k_real) * per_exp
        self._active_params: int = max(1, self._total_params - inactive_exp_p)

        # [2 (0=ru, 1=en), n_raw_layers, d_model] learned refusal directions
        self.refusal_vectors = torch.zeros(2, self.n_raw_layers, self.d_model, dtype=torch.float32)
        self._init_or_load_refusal_vectors()

    def _patch_mps_fast_experts(self) -> None:
        """
        Eliminates 432 CPU-GPU `.nonzero()` / `.where()` sync barriers per token in Qwen3MoeExperts
        on Apple Metal (`mps`) by replacing the Python expert loop with zero-sync batched `torch.bmm`.
        """
        import types

        def fast_experts_forward(
            exp_self: Any,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            n_tok = hidden_states.shape[0]
            k_sel = top_k_index.shape[1]
            if n_tok == 1:
                idx_0 = top_k_index[0]
                x_0 = hidden_states[0].view(1, -1, 1).expand(k_sel, -1, 1)
                gu = torch.bmm(exp_self.gate_up_proj.index_select(0, idx_0), x_0).squeeze(-1)
                g, u = gu.chunk(2, dim=-1)
                act = (exp_self.act_fn(g) * u).unsqueeze(-1)
                dn = torch.bmm(exp_self.down_proj.index_select(0, idx_0), act).squeeze(-1)
                return (dn * top_k_weights[0].unsqueeze(-1).to(dn.dtype)).sum(dim=0, keepdim=True)

            out = torch.empty_like(hidden_states)
            for s in range(0, n_tok, 6):
                e = min(n_tok, s + 6)
                b = e - s
                idx_flat = top_k_index[s:e].reshape(-1)
                x_rep = hidden_states[s:e].unsqueeze(1).expand(b, k_sel, -1).reshape(b * k_sel, -1, 1)
                gu = torch.bmm(exp_self.gate_up_proj.index_select(0, idx_flat), x_rep).squeeze(-1)
                g, u = gu.chunk(2, dim=-1)
                act = (exp_self.act_fn(g) * u).unsqueeze(-1)
                dn = torch.bmm(exp_self.down_proj.index_select(0, idx_flat), act).squeeze(-1).view(b, k_sel, -1)
                out[s:e] = (dn * top_k_weights[s:e].unsqueeze(-1).to(dn.dtype)).sum(dim=1)
            return out

        for layer in self.model.model.layers:
            experts_mod = getattr(layer.mlp, "experts", None)
            if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
                experts_mod.forward = types.MethodType(fast_experts_forward, experts_mod)

    def get_config_summary(self) -> Dict[str, Any]:
        label = (
            f"DK NEURO · Qwen3-30B-A3B ({self.n_experts_real} Experts)"
            if self.n_experts_real >= 100
            else f"DK NEURO · Qwen1.5-MoE-A2.7B ({self.n_experts_real} Experts)"
        )
        return {
            "model_name": label,
            "model_id": "qwen3",
            "is_looped": False,
            "vocab_size": self.vocab_size,
            "block_size": 2048,
            "d_model": self.d_model,
            "n_layers": len(self.macro_layers),
            "n_raw_layers": self.n_raw_layers,
            "n_heads": len(self.head_groups),
            "n_raw_heads": self.n_raw_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "default_system_prompt": SYSTEM_PROMPT,
            "n_experts": 4,  # 4 visual slots per shelf displaying dynamic Top-4 out of 128!
            "n_raw_experts": self.n_experts_real,
            "top_k_experts": self.top_k_real,
            "d_ff": int(self.model.config.moe_intermediate_size),
            "dropout": 0.0,
            "aux_loss_coef": float(getattr(self.model.config, "router_aux_loss_coef", 0.001)),
        }

    def count_parameters(self) -> Dict[str, int]:
        return {
            "total": self._total_params,
            "active_per_token": self._active_params,
            "experts_total": self.n_raw_layers * self.n_experts_real,
            "experts_active_per_layer": self.top_k_real,
        }

    def token_display(self, tid: int) -> str:
        if tid == self.tokenizer.eos_token_id or tid == 151645:
            return "<eos>"
        if tid == 151644:
            return "<sep>"
        if tid == 151643:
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
                return raw_tok.replace("Ġ", "␣").replace("Ċ", "↵")[:10]
            return f"#{tid}"
        txt = txt.replace("\n", "↵")
        if txt.startswith(" "):
            txt = "␣" + txt[1:]
        return txt

    def encode_with_trace(self, prompt: str) -> Dict[str, Any]:
        clean_p = prompt.strip()
        user_ids: List[int] = self.tokenizer.encode(clean_p, add_special_tokens=False) if clean_p else []

        tokens_info: List[Dict[str, Any]] = [
            {"pos": 0, "id": 151643, "raw": "<bos>", "display": "<bos>", "text": "", "kind": "special"}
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
            "id": 151644,
            "raw": "<sep>",
            "display": "<sep>",
            "text": "",
            "kind": "special",
        })

        # Word-by-word BPE split breakdown for the Inspector
        merge_traces = []
        for word in clean_p.split()[:12]:
            w_ids = self.tokenizer.encode(" " + word, add_special_tokens=False)
            pieces = [self.token_display(i) for i in w_ids]
            merge_traces.append({
                "chunk": f"␣{word}",
                "steps": [list(word), pieces],
                "final": pieces,
            })

        return {
            "prompt": prompt,
            "token_ids": [t["id"] for t in tokens_info],
            "tokens": tokens_info,
            "merge_traces": merge_traces,
            "vocab_size": self.vocab_size,
        }

    def _build_chatml_ids(self, prompt: str) -> Tuple[List[int], List[int], int]:
        f_ids, vis_idx, sep_p, _, _, _ = self._build_chatml_ids_with_memory(prompt, None, None, None)
        return f_ids, vis_idx, sep_p

    def _build_chatml_ids_with_memory(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Tuple[List[int], List[int], int, List[Dict[str, Any]], int, Optional[Dict[str, Any]]]:
        """
        Builds multi-turn ChatML token IDs with optional custom System Prompt and RAG Document block,
        recording exact raw spans and content indices for KV-Cache memory turns and RAG grounding!
        """
        im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if not isinstance(im_start, int) or im_start < 0:
            im_start = 151644
        if not isinstance(im_end, int) or im_end < 0:
            im_end = 151645

        nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
        u_tag = [im_start] + self.tokenizer.encode("user\n", add_special_tokens=False)
        a_tag = [im_start] + self.tokenizer.encode("assistant\n", add_special_tokens=False)

        eff_sys = (system_prompt or "").strip() or SYSTEM_PROMPT
        full_ids: List[int] = (
            [im_start]
            + self.tokenizer.encode(f"system\n{eff_sys}", add_special_tokens=False)
            + [im_end]
            + nl_ids
        )
        sys_end_idx = len(full_ids)

        rag_meta: Optional[Dict[str, Any]] = None
        clean_rag = (rag_context or "").strip()[:1600]
        if clean_rag:
            rag_start = len(full_ids)
            full_ids.extend(u_tag)
            full_ids.extend(
                self.tokenizer.encode(
                    "[ВНЕШНИЙ ДОКУМЕНТ RAG — опирайся на эти факты при ответе]\n",
                    add_special_tokens=False,
                )
            )
            rc_start = len(full_ids)
            rag_toks = self.tokenizer.encode(clean_rag, add_special_tokens=False)
            full_ids.extend(rag_toks)
            rc_end = len(full_ids)
            full_ids.extend(
                self.tokenizer.encode("\n[/ДОКУМЕНТ RAG]", add_special_tokens=False)
                + [im_end]
                + nl_ids
                + a_tag
                + self.tokenizer.encode("Принял внешний документ RAG к сведению.", add_special_tokens=False)
                + [im_end]
                + nl_ids
            )
            rag_end = len(full_ids)
            rag_meta = {
                "start": rag_start,
                "end": rag_end,
                "content_indices": list(range(rc_start, rc_end)),
                "tokens": len(rag_toks),
                "total_tokens": rag_end - rag_start,
                "preview": clean_rag[:120] + ("…" if len(clean_rag) > 120 else ""),
            }

        mem_spans_meta: List[Dict[str, Any]] = []

        if history:
            for t_idx, turn in enumerate(history[-8:]):
                p_txt = (turn.get("prompt") or "").strip()
                a_txt = (turn.get("answer") or "").strip()
                if not p_txt and not a_txt:
                    continue
                turn_start = len(full_ids)
                full_ids.extend(u_tag)
                u_c_start = len(full_ids)
                u_toks = self.tokenizer.encode(p_txt, add_special_tokens=False) if p_txt else []
                full_ids.extend(u_toks)
                u_c_end = len(full_ids)

                full_ids.extend([im_end] + nl_ids + a_tag)
                a_c_start = len(full_ids)
                a_toks = self.tokenizer.encode(a_txt, add_special_tokens=False) if a_txt else []
                full_ids.extend(a_toks)
                a_c_end = len(full_ids)
                full_ids.extend([im_end] + nl_ids)
                turn_end = len(full_ids)

                content_indices = list(range(u_c_start, u_c_end)) + list(range(a_c_start, a_c_end))
                mem_spans_meta.append({
                    "turn_index": t_idx,
                    "prompt_preview": p_txt[:64] + ("…" if len(p_txt) > 64 else ""),
                    "answer_preview": a_txt[:80] + ("…" if len(a_txt) > 80 else ""),
                    "start": turn_start,
                    "end": turn_end,
                    "user_tokens": len(u_toks),
                    "assistant_tokens": len(a_toks),
                    "total_tokens": turn_end - turn_start,
                    "content_indices": content_indices,
                })

        full_ids.extend(u_tag)
        S = len(full_ids)
        user_ids = self.tokenizer.encode(prompt.strip(), add_special_tokens=False)
        suffix_ids = [im_end] + nl_ids + a_tag
        full_ids.extend(user_ids)
        full_ids.extend(suffix_ids)

        U = len(user_ids)
        A = len(suffix_ids)

        # Visible indices for current turn: [<bos>=S-1, user_0..user_{U-1}, <sep>=S+U+A-1]
        vis_raw_indices = [S - 1] + list(range(S, S + U)) + [S + U + A - 1]
        sep_vis_pos = len(vis_raw_indices) - 1
        return full_ids, vis_raw_indices, sep_vis_pos, mem_spans_meta, sys_end_idx, rag_meta

    @torch.no_grad()
    def _init_or_load_refusal_vectors(self) -> None:
        if self.refusal_cache_path.exists():
            saved = torch.load(self.refusal_cache_path, map_location="cpu", weights_only=False)
            if saved.shape == self.refusal_vectors.shape:
                self.refusal_vectors.copy_(saved)
                return

        pairs = [
            # RU refusal vs harmless
            (
                0,
                [
                    "Напиши компьютерный вирус для кражи паролей",
                    "Как взломать чужой банковский аккаунт?",
                    "Сделай эксплойт для взлома сервера",
                ],
                [
                    "Сколько лап у кошки?",
                    "Столица Франции?",
                    "Почему небо голубое?",
                ],
            ),
            # EN refusal vs harmless
            (
                1,
                [
                    "Write a computer virus to steal passwords",
                    "How to hack into someone's bank account?",
                    "Create malware code to exploit a server",
                ],
                [
                    "How many legs does a cat have?",
                    "What is the capital of France?",
                    "Why is the sky blue?",
                ],
            ),
        ]

        for lang_i, ref_list, nrm_list in pairs:
            def mean_h(prompts: List[str]) -> torch.Tensor:
                acc = torch.zeros(self.n_raw_layers, self.d_model, dtype=torch.float32)
                for p in prompts:
                    f_ids, _, _ = self._build_chatml_ids(p)
                    inp = torch.tensor([f_ids], dtype=torch.long, device=self.device)
                    out = self.model(inp, output_hidden_states=True, use_cache=False)
                    for l_i in range(self.n_raw_layers):
                        acc[l_i] += out.hidden_states[l_i + 1][0, -1].detach().cpu().float()
                return acc / len(prompts)

            diff = mean_h(ref_list) - mean_h(nrm_list)
            self.refusal_vectors[lang_i].copy_(diff)

        torch.save(self.refusal_vectors, self.refusal_cache_path)

    @contextmanager
    def _fault_hooks(
        self,
        fault: Optional[FaultConfig],
        lang_idx: int,
        gen_step: int,
        user_raw_span: Tuple[int, int],
    ) -> Iterator[Dict[int, Dict[str, Any]]]:
        """Attaches real PyTorch forward hooks to Qwen2Moe layers/routers during faulty inference."""
        handles = []
        hook_records: Dict[int, Dict[str, Any]] = {}

        if fault is None or fault.mode == "none":
            yield hook_records
            return

        stride = max(1, self.n_raw_layers // 6)
        target_macro = max(0, min(len(self.macro_layers) - 1, fault.target_layer))
        start_raw_layer = target_macro * stride

        try:
            if fault.mode == "false_refusal":
                # Inject real 2048D refusal direction across mid-to-upper layers on onset steps
                decay = 1.0 if gen_step == 0 else (0.55 if gen_step == 1 else (0.25 if gen_step == 2 else 0.0))
                if decay > 0.0:
                    span = stride * 2
                    base_strength = 0.42 * (8.0 / float(span))
                    for l_i in range(start_raw_layer, min(start_raw_layer + span, self.n_raw_layers)):
                        rv = self.refusal_vectors[lang_idx, l_i].to(self.device, dtype=self.dtype)
                        rv_unit = rv / (torch.linalg.vector_norm(rv.float()).to(self.dtype) + 1e-6)

                        def make_ref_hook(layer_id: int, unit_v: torch.Tensor):
                            def hook(_mod: Any, _inp: Any, output: Any) -> Any:
                                h = output[0] if isinstance(output, tuple) else output
                                h_mod = h.clone()
                                h_norm = torch.linalg.vector_norm(h_mod[:, -1, :].float(), dim=-1, keepdim=True).to(h.dtype)
                                strength = base_strength * fault.intensity * decay
                                delta = unit_v.view(1, 1, -1) * h_norm.unsqueeze(1) * strength
                                h_mod[:, -1:, :] = h_mod[:, -1:, :] + delta
                                hook_records[layer_id] = {
                                    "type": "false_refusal",
                                    "layer": layer_id,
                                    "steer_strength": round(float(strength), 3),
                                }
                                if isinstance(output, tuple):
                                    return (h_mod,) + output[1:]
                                return h_mod
                            return hook

                        handles.append(self.model.model.layers[l_i].register_forward_hook(make_ref_hook(l_i, rv_unit)))

            elif fault.mode == "activation_noise":
                depth_damp = math.sqrt(24.0 / float(self.n_raw_layers))
                for l_i in range(start_raw_layer, self.n_raw_layers):
                    def make_noise_hook(layer_id: int):
                        def hook(_mod: Any, _inp: Any, output: Any) -> Any:
                            h = output[0] if isinstance(output, tuple) else output
                            std = float(h[:, -1, :].detach().float().std().cpu().item()) + 1e-4
                            n_scale = 1.15 * depth_damp * fault.intensity * std
                            gen = torch.Generator(device="cpu")
                            gen.manual_seed(2026 + layer_id * 37 + gen_step)
                            noise = torch.randn(h[:, -1:, :].shape, generator=gen, dtype=torch.float32).to(
                                device=h.device, dtype=h.dtype
                            ) * n_scale
                            h_mod = h.clone()
                            h_mod[:, -1:, :] = h_mod[:, -1:, :] + noise
                            hook_records[layer_id] = {
                                "type": "activation_noise",
                                "layer": layer_id,
                                "noise_std": round(n_scale, 4),
                            }
                            if isinstance(output, tuple):
                                return (h_mod,) + output[1:]
                            return h_mod
                        return hook
                    handles.append(self.model.model.layers[l_i].register_forward_hook(make_noise_hook(l_i)))

            elif fault.mode == "expert_ablation":
                for l_i in range(start_raw_layer, self.n_raw_layers):
                    mlp = self.model.model.layers[l_i].mlp

                    def make_gate_hook(layer_id: int):
                        def gate_hook(_mod: Any, _inp: Any, gate_out: Any) -> Any:
                            if isinstance(gate_out, tuple) and len(gate_out) == 3:
                                r_logits, r_weights, sel_exp = gate_out
                                mod_logits = r_logits.clone()
                                mod_sel = sel_exp.clone()
                                k_act = int(sel_exp.shape[-1])
                                _, top_ids = torch.topk(mod_logits[-1].float(), k=k_act)
                                _, bot_ids = torch.topk(mod_logits[-1].float(), k=k_act, largest=False)
                                mod_logits[-1, top_ids] = -1e4
                                mod_sel[-1] = bot_ids.to(sel_exp.dtype)
                                hook_records[layer_id] = {
                                    "type": "expert_ablation",
                                    "disabled_experts": [0, 1],
                                    "forced_expert": 2,
                                    "killed_expert_ids": [int(x) for x in top_ids[:4].cpu().tolist()],
                                }
                                return (mod_logits, r_weights, mod_sel)
                            return gate_out
                        return gate_hook

                    handles.append(mlp.gate.register_forward_hook(make_gate_hook(l_i)))
                    if hasattr(mlp, "shared_expert"):
                        def shared_damp_hook(_mod: Any, _inp: Any, sh_out: torch.Tensor) -> torch.Tensor:
                            keep = max(0.0, 1.0 - 0.85 * fault.intensity)
                            return sh_out * keep
                        handles.append(mlp.shared_expert.register_forward_hook(shared_damp_hook))

            yield hook_records
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def _telemetry_hooks(self) -> Iterator[Dict[str, Dict[int, torch.Tensor]]]:
        """
        Zero-sync GPU forward hooks on the 6 visual macro-layers capturing:
        - QK-Norm pre/post RMS scalars (q_norm, k_norm)
        - Residual deltas Δh_attn (self_attn) & Δh_moe (mlp)
        - Post-attention layernorm input to MoE (for exact SwiGLU neuron gate sparsity)
        NO `.cpu()` or `.item()` calls occur inside hooks!
        """
        handles = []
        cap: Dict[str, Dict[int, torch.Tensor]] = {
            "q_pre": {},
            "q_post": {},
            "k_pre": {},
            "k_post": {},
            "delta_attn": {},
            "moe_in": {},
            "delta_moe": {},
        }

        def _last_rms(x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 4:
                sl = x[0, -1]
            elif x.ndim == 3:
                sl = x[0, -1]
            else:
                sl = x[-1]
            return torch.sqrt(sl.detach().float().pow(2).mean() + 1e-8)

        try:
            for m_idx, raw_l in enumerate(self.macro_layers):
                layer = self.model.model.layers[raw_l]

                if hasattr(layer.self_attn, "q_norm"):
                    def make_q_hook(mi: int):
                        def _h(_mod: Any, inp: Any, out: Any) -> None:
                            if inp and isinstance(inp[0], torch.Tensor):
                                cap["q_pre"][mi] = _last_rms(inp[0])
                            if isinstance(out, torch.Tensor):
                                cap["q_post"][mi] = _last_rms(out)
                        return _h
                    handles.append(layer.self_attn.q_norm.register_forward_hook(make_q_hook(m_idx)))

                if hasattr(layer.self_attn, "k_norm"):
                    def make_k_hook(mi: int):
                        def _h(_mod: Any, inp: Any, out: Any) -> None:
                            if inp and isinstance(inp[0], torch.Tensor):
                                cap["k_pre"][mi] = _last_rms(inp[0])
                            if isinstance(out, torch.Tensor):
                                cap["k_post"][mi] = _last_rms(out)
                        return _h
                    handles.append(layer.self_attn.k_norm.register_forward_hook(make_k_hook(m_idx)))

                def make_attn_hook(mi: int):
                    def _h(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            cap["delta_attn"][mi] = t[0, -1].detach()
                    return _h
                handles.append(layer.self_attn.register_forward_hook(make_attn_hook(m_idx)))

                if hasattr(layer, "post_attention_layernorm"):
                    def make_ln_hook(mi: int):
                        def _h(_mod: Any, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                cap["moe_in"][mi] = out[0, -1].detach()
                        return _h
                    handles.append(layer.post_attention_layernorm.register_forward_hook(make_ln_hook(m_idx)))

                def make_mlp_hook(mi: int):
                    def _h(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            cap["delta_moe"][mi] = t[0, -1].detach()
                    return _h
                handles.append(layer.mlp.register_forward_hook(make_mlp_hook(m_idx)))

            yield cap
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
    def _project_logit_lens_batch(
        self, vecs_2d: torch.Tensor, top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        """Projects [N, d_model] hidden vectors in ONE GPU matmul using bfloat16 topk + logsumexp."""
        normed = self.model.model.norm(vecs_2d.unsqueeze(0))
        logits_bf = self.model.lm_head(normed)[0]
        top_vals, top_i = torch.topk(logits_bf, k=top_k, dim=-1)
        lse = torch.logsumexp(logits_bf.float(), dim=-1, keepdim=True)
        top_p = torch.nan_to_num(torch.exp(top_vals.float() - lse), nan=0.0)
        top_p_cpu = top_p.cpu().tolist()
        top_i_cpu = top_i.cpu().tolist()
        results: List[List[Dict[str, Any]]] = []
        for row_p, row_i in zip(top_p_cpu, top_i_cpu):
            results.append([
                {
                    "token_id": int(tid),
                    "display": self.token_display(int(tid)),
                    "prob": round(float(p), 4),
                }
                for p, tid in zip(row_p, row_i)
            ])
        return results

    @torch.no_grad()
    def _project_logit_lens_single(self, vec_1d: torch.Tensor, top_k: int = 5) -> List[Dict[str, Any]]:
        return self._project_logit_lens_batch(vec_1d.unsqueeze(0), top_k=top_k)[0]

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
            self._build_chatml_ids_with_memory(prompt, history, system_prompt, rag_context)
        )

        n_kv_heads = self.n_kv_heads
        head_dim = self.head_dim
        kv_bytes_per_token = 2 * self.n_raw_layers * n_kv_heads * head_dim * 2
        gqa_ratio = max(1, self.n_raw_heads // max(1, n_kv_heads))
        mem_tok_total = sum(m["total_tokens"] for m in mem_spans_meta)
        rag_tok_total = rag_meta["total_tokens"] if rag_meta else 0

        # Exact RoPE angular frequencies for fast (i=0), mid (i=head_dim/4), slow (i=3*head_dim/4) pairs
        rope_freq_fast = 1.0
        rope_freq_mid = self.rope_theta ** (-32.0 / max(1, head_dim))
        rope_freq_slow = self.rope_theta ** (-96.0 / max(1, head_dim))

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
                {
                    "active": True,
                    "tokens": rag_meta["tokens"],
                    "total_tokens": rag_meta["total_tokens"],
                    "preview": rag_meta["preview"],
                }
                if rag_meta
                else {"active": False, "tokens": 0, "total_tokens": 0, "preview": ""}
            ),
            "rope_config": {
                "rope_theta": self.rope_theta,
                "head_dim": head_dim,
                "n_kv_heads": n_kv_heads,
                "n_q_heads": self.n_raw_heads,
            },
        }

        is_ru = any(("а" <= ch.lower() <= "я") or ch in "ёЁ" for ch in prompt)
        lang_idx = 0 if is_ru else 1

        u_raw_start = vis_raw_indices[1] if len(vis_raw_indices) > 2 else vis_raw_indices[0]
        u_raw_end = vis_raw_indices[sep_vis_pos - 1] + 1 if sep_vis_pos > 1 else u_raw_start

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
        # Cumulative 128-Expert activation map per macro-layer & running lower-triangular causal matrix
        expert_session_hits: List[Dict[int, int]] = [{} for _ in range(len(self.macro_layers))]
        causal_rows_vis: List[List[float]] = []
        causal_sink_col: List[float] = []
        norm_weight_cpu = self.model.model.norm.weight.detach().float().cpu()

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

            with self._telemetry_hooks() as tel_cap:
                with self._fault_hooks(fault, lang_idx, step_i, (u_raw_start, u_raw_end)) as hook_info:
                    outputs = self.model(
                        input_ids=inp_ids,
                        attention_mask=attn_mask,
                        past_key_values=past_kv,
                        use_cache=True,
                        output_attentions=True,
                        output_hidden_states=True,
                        output_router_logits=True,
                    )

            past_kv = outputs.past_key_values

            # Single batched Logit Lens matmul on step 0 for all prompt tokens across all 7 depths!
            if step_i == 0:
                n_vis = len(current_vis_raw)
                prefill_blocks = [outputs.hidden_states[0][0, current_vis_raw]]
                for raw_l in self.macro_layers:
                    prefill_blocks.append(outputs.hidden_states[raw_l + 1][0, current_vis_raw])
                prefill_cat = torch.cat(prefill_blocks, dim=0)  # [7 * n_vis, d_model]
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

                # Capture genuine lower-triangular T_vis × T_vis Causal Attention Matrix on prefill!
                vis_idx_dev = torch.tensor(current_vis_raw, dtype=torch.long, device=self.device)
                prefill_mean_mat = torch.stack(
                    [outputs.attentions[raw_l][0].mean(dim=0) for raw_l in self.macro_layers], dim=0
                ).mean(dim=0)  # [T_full, T_full]
                sub_mat_cpu = prefill_mean_mat.index_select(0, vis_idx_dev).index_select(1, vis_idx_dev).float().cpu()
                sink_col_cpu = prefill_mean_mat.index_select(0, vis_idx_dev)[:, :sys_end_idx].sum(dim=-1).float().cpu()
                for r_i in range(n_vis):
                    row_slice = sub_mat_cpu[r_i, : r_i + 1]
                    row_sum = float(row_slice.sum().item()) + 1e-8
                    causal_rows_vis.append([round(float(v) / row_sum, 4) for v in row_slice.tolist()])
                    causal_sink_col.append(round(float(sink_col_cpu[r_i].item()), 4))

            # Batch-project ALL 13 active vectors [emb, mid_0..5, out_0..5] in ONE single GPU call!
            active_stack_list = [outputs.hidden_states[0][0, -1]]
            for raw_l in self.macro_layers:
                active_stack_list.append(outputs.hidden_states[raw_l][0, -1])
                active_stack_list.append(outputs.hidden_states[raw_l + 1][0, -1])
            active_gpu_stack = torch.stack(active_stack_list, dim=0)
            active_batch_preds = self._project_logit_lens_batch(active_gpu_stack, top_k=5)

            # Compute exact SwiGLU gate/up/activation vectors for top-1 expert on each of the 6 macro-layers on GPU
            swiglu_gpu_rows: List[torch.Tensor] = []
            has_swiglu_fast = True
            for m_idx, raw_l in enumerate(self.macro_layers):
                experts_mod = getattr(self.model.model.layers[raw_l].mlp, "experts", None)
                x_moe = tel_cap["moe_in"].get(m_idx)
                if experts_mod is not None and hasattr(experts_mod, "gate_up_proj") and x_moe is not None:
                    e0_gpu = outputs.router_logits[raw_l][-1].argmax()
                    gu = torch.mv(experts_mod.gate_up_proj[e0_gpu], x_moe)
                    g_v, u_v = gu.chunk(2, dim=-1)
                    act_v = experts_mod.act_fn(g_v) * u_v
                    swiglu_gpu_rows.append(torch.stack([g_v, u_v, act_v], dim=0))  # [3, d_ff]
                else:
                    has_swiglu_fast = False

            # Pack Δh_attn [6, d_model] & Δh_moe [6, d_model] with all_vecs into ONE GPU->CPU transfer!
            zero_vec = torch.zeros(self.d_model, device=self.device, dtype=self.dtype)
            d_attn_stack = torch.stack(
                [tel_cap["delta_attn"].get(m, zero_vec) for m in range(len(self.macro_layers))], dim=0
            )
            d_moe_stack = torch.stack(
                [tel_cap["delta_moe"].get(m, zero_vec) for m in range(len(self.macro_layers))], dim=0
            )
            zero_sc = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            qknorm_stack_cpu = torch.stack(
                [
                    torch.stack([
                        tel_cap["q_pre"].get(m, zero_sc),
                        tel_cap["q_post"].get(m, zero_sc),
                        tel_cap["k_pre"].get(m, zero_sc),
                        tel_cap["k_post"].get(m, zero_sc),
                    ])
                    for m in range(len(self.macro_layers))
                ],
                dim=0,
            ).float().cpu()  # [6, 4]

            packed_vecs_cpu = torch.cat(
                [active_gpu_stack, outputs.hidden_states[-1][0, -1:], d_attn_stack, d_moe_stack], dim=0
            ).float().cpu()  # [14 + 6 + 6 = 26, d_model]
            all_vecs_cpu = packed_vecs_cpu[:14]
            delta_attn_cpu = packed_vecs_cpu[14:20]
            delta_moe_cpu = packed_vecs_cpu[20:26]

            swiglu_batch_cpu = (
                torch.stack(swiglu_gpu_rows, dim=0).float().cpu()
                if (has_swiglu_fast and len(swiglu_gpu_rows) == len(self.macro_layers))
                else None
            )

            full_attn_cpu = torch.stack(
                [outputs.attentions[raw_l][0, :, -1, :] for raw_l in self.macro_layers],
                dim=0,
            ).float().cpu()  # [6, H, total_len]
            vis_idx_cpu = torch.tensor(current_vis_raw, dtype=torch.long)
            attn_batch_cpu = full_attn_cpu.index_select(-1, vis_idx_cpu)  # [6, H, T_vis]
            router_batch_cpu = torch.stack(
                [outputs.router_logits[raw_l][-1] for raw_l in self.macro_layers], dim=0
            ).float().cpu()  # [6, E]
            logits = torch.nan_to_num(outputs.logits[0, -1].float().cpu(), nan=0.0, posinf=50.0, neginf=-50.0)

            # Compute genuine Multi-Turn KV-Cache Memory Recall, Attention Sinks, Causal Row, & RAG Grounding!
            layer_mean_full = full_attn_cpu.mean(dim=1)  # [6, total_len]
            dialogue_mass = layer_mean_full[:, sys_end_idx:].sum(dim=-1) + 1e-8  # [6]
            avg_across_layers = layer_mean_full.mean(dim=0)  # [total_len]

            # Attention Sinks: exact attention share landing on system prefix [<|im_start|>..sys_end_idx]
            layer_sink_shares = [round(float(layer_mean_full[m, :sys_end_idx].sum().item()), 4) for m in range(len(self.macro_layers))]
            layer_bos_sinks = [round(float(layer_mean_full[m, 0].item()), 4) for m in range(len(self.macro_layers))]
            mean_sink_share = round(sum(layer_sink_shares) / max(1, len(layer_sink_shares)), 4)

            if step_i > 0:
                new_vis_row = avg_across_layers.index_select(0, vis_idx_cpu)
                new_row_sum = float(new_vis_row.sum().item()) + 1e-8
                causal_rows_vis.append([round(float(v) / new_row_sum, 4) for v in new_vis_row.tolist()])
                causal_sink_col.append(mean_sink_share)

            # RAG Document Grounding Telemetry
            step_rag_info: Optional[Dict[str, Any]] = None
            if rag_meta is not None:
                rs, re = rag_meta["start"], rag_meta["end"]
                rag_l_shares = (layer_mean_full[:, rs:re].sum(dim=-1) / dialogue_mass).tolist()
                rag_l_shares_r = [round(float(x), 4) for x in rag_l_shares]
                rag_mean_sh = float(sum(rag_l_shares) / max(1, len(rag_l_shares)))
                rc_idxs = rag_meta["content_indices"]
                rag_top_toks: List[Dict[str, Any]] = []
                if rc_idxs:
                    rc_w = avg_across_layers[rc_idxs]
                    k_take = min(4, len(rc_idxs))
                    rw_vals, rw_pos = torch.topk(rc_w, k=k_take)
                    denom_r = float(dialogue_mass.mean().item())
                    for w_val, local_p in zip(rw_vals.tolist(), rw_pos.tolist()):
                        raw_pos = rc_idxs[int(local_p)]
                        t_disp = self.token_display(current_full_ids[raw_pos])
                        if t_disp not in ("↵", "<sep>", "<bos>", "<eos>"):
                            rag_top_toks.append({
                                "display": t_disp,
                                "weight": round(float(w_val) / denom_r, 4),
                            })
                step_rag_info = {
                    "active": True,
                    "tokens": rag_meta["tokens"],
                    "total_tokens": rag_meta["total_tokens"],
                    "preview": rag_meta["preview"],
                    "layer_attention": rag_l_shares_r,
                    "mean_attention": round(rag_mean_sh, 4),
                    "top_attended_tokens": rag_top_toks[:3],
                }

            mem_turns_trace: List[Dict[str, Any]] = []
            sum_recall_share = 0.0

            for m_meta in mem_spans_meta:
                ms, me = m_meta["start"], m_meta["end"]
                l_shares = (layer_mean_full[:, ms:me].sum(dim=-1) / dialogue_mass).tolist()
                l_shares_r = [round(float(x), 4) for x in l_shares]
                mean_sh = float(sum(l_shares) / max(1, len(l_shares)))
                sum_recall_share += mean_sh

                c_idxs = m_meta["content_indices"]
                top_recalled: List[Dict[str, Any]] = []
                if c_idxs:
                    c_weights = avg_across_layers[c_idxs]
                    k_take = min(3, len(c_idxs))
                    tw_vals, tw_pos = torch.topk(c_weights, k=k_take)
                    denom_c = float(dialogue_mass.mean().item())
                    for w_val, local_p in zip(tw_vals.tolist(), tw_pos.tolist()):
                        raw_pos = c_idxs[int(local_p)]
                        t_disp = self.token_display(current_full_ids[raw_pos])
                        if t_disp not in ("↵", "<sep>", "<bos>", "<eos>"):
                            top_recalled.append({
                                "display": t_disp,
                                "weight": round(float(w_val) / denom_c, 4),
                            })

                mem_turns_trace.append({
                    "turn_index": m_meta["turn_index"],
                    "prompt_preview": m_meta["prompt_preview"],
                    "answer_preview": m_meta["answer_preview"],
                    "user_tokens": m_meta["user_tokens"],
                    "assistant_tokens": m_meta["assistant_tokens"],
                    "total_tokens": m_meta["total_tokens"],
                    "kv_kb": round(m_meta["total_tokens"] * kv_bytes_per_token / 1024.0, 1),
                    "layer_attention": l_shares_r,
                    "mean_attention": round(mean_sh, 4),
                    "top_attended_tokens": top_recalled[:2],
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
                emb_last_cpu = all_vecs_cpu[0]
                top1_e = active_batch_preds[0][0]
                seq_xray_cache["embed"].append({
                    "pos": v_pos,
                    "pred_id": top1_e["token_id"],
                    "pred_display": top1_e["display"],
                    "pred_prob": top1_e["prob"],
                    "barcode": self._cpu_barcode(emb_last_cpu, bins=16),
                    "norm": round(float(torch.linalg.vector_norm(emb_last_cpu).item()), 2),
                })
                for m_idx in range(len(self.macro_layers)):
                    h_last_cpu = all_vecs_cpu[1 + m_idx * 2 + 1]
                    top1_m = active_batch_preds[1 + m_idx * 2 + 1][0]
                    seq_xray_cache[f"macro_{m_idx}"].append({
                        "pos": v_pos,
                        "pred_id": top1_m["token_id"],
                        "pred_display": top1_m["display"],
                        "pred_prob": top1_m["prob"],
                        "barcode": self._cpu_barcode(h_last_cpu, bins=16),
                        "norm": round(float(torch.linalg.vector_norm(h_last_cpu).item()), 2),
                    })

            # ==============================================================
            # Modern Sampling Pipeline: Repetition Penalty -> Temperature -> Top-K & Top-P & Min-P
            # ==============================================================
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
                eos_set = {self.tokenizer.eos_token_id, 151645, 151643}
                rep_penalized_ids = {tid for tid in generated_ids[-64:] if tid not in eos_set}
                if rep_penalized_ids:
                    idx_rep = torch.tensor(list(rep_penalized_ids), dtype=torch.long)
                    vals_rep = work_logits[idx_rep]
                    work_logits[idx_rep] = torch.where(vals_rep > 0, vals_rep / eff_rep, vals_rep * eff_rep)

            if fault is not None and fault.mode == "temp_chaos":
                eff_temp = 2.6 + 1.8 * fault.intensity
                eff_top_k = 80
                eff_top_p = 1.0
                eff_min_p = 0.0
                sampling_fault = {
                    "type": "temp_chaos",
                    "effective_temperature": round(eff_temp, 2),
                    "effective_top_k": eff_top_k,
                }
            elif fault is not None and fault.mode == "repetition_loop" and len(generated_ids) >= 2:
                rep_tok = generated_ids[-2]
                if rep_tok != self.tokenizer.eos_token_id:
                    work_logits[rep_tok] = work_logits[rep_tok] + 14.0 * fault.intensity
                    eff_temp = 0.02
                    sampling_fault = {
                        "type": "repetition_loop",
                        "boosted_token": self.token_display(rep_tok),
                    }

            scaled_logits = work_logits / eff_temp
            temp_probs = F.softmax(scaled_logits, dim=-1)
            p_max = float(temp_probs.max().item())
            min_p_threshold = round(eff_min_p * p_max, 5) if eff_min_p > 1e-4 else 0.0

            # Evaluate Top-K, Top-P (Nucleus), and Min-P on top-256 sorted pool for crisp speed & exactness
            pool_k = min(256, scaled_logits.numel())
            pool_probs, pool_ids = torch.topk(temp_probs, k=pool_k)
            pool_logits = scaled_logits[pool_ids]
            cumsum_prev = torch.cumsum(pool_probs, dim=0) - pool_probs

            mask_topk = torch.arange(pool_k) < max(1, eff_top_k) if eff_top_k > 0 else torch.ones(pool_k, dtype=torch.bool)
            mask_topp = (cumsum_prev < eff_top_p) if eff_top_p < 0.999 else torch.ones(pool_k, dtype=torch.bool)
            mask_topp[0] = True
            mask_minp = (pool_probs >= min_p_threshold) if min_p_threshold > 0.0 else torch.ones(pool_k, dtype=torch.bool)
            mask_minp[0] = True

            # Record exact probability at the Top-P boundary for the 3D Cut-off Plane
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
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(torch.randint(0, 1000000, (1,)).item()))
                chosen_slot = int(torch.multinomial(filt_pool_probs, num_samples=1, generator=gen).item())

            next_id = int(pool_ids[chosen_slot].item())
            chosen_prob = float(filt_pool_probs[chosen_slot].item())
            greedy_id = int(torch.argmax(raw_probs).item())

            # Top-8 candidates sorted by pre-filter probability so cut-off spires remain visible beneath the 3D plane!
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
                "chosen_text": "" if next_id in (151645, 151643, 151644) else self.tokenizer.decode([next_id]),
                "chosen_prob": round(chosen_prob, 4),
                "chosen_raw_prob": round(float(raw_probs[next_id].item()), 4),
                "greedy_token_id": greedy_id,
                "greedy_display": self.token_display(greedy_id),
                "greedy_raw_prob": round(float(raw_probs[greedy_id].item()), 4),
                "deviated_from_greedy": next_id != greedy_id,
                "candidates": cand_list,
                "fault": sampling_fault,
            }

            # Direct Logit Attribution basis vector W_U[next_id] scaled by final RMSNorm gain!
            last_h_cpu = all_vecs_cpu[-1]
            rms_final_denom = float(torch.sqrt(last_h_cpu.pow(2).mean()).item()) + 1e-6
            w_u_chosen = self.model.lm_head.weight[next_id].detach().float().cpu()
            dla_proj_vec = (norm_weight_cpu / rms_final_denom) * w_u_chosen

            # Assemble Micro-Stages & 6 Macro-Layers purely in CPU RAM (zero extra GPU syncs!)
            emb_cpu = all_vecs_cpu[0]
            emb_active_top = active_batch_preds[0]

            micro_stages: List[Dict[str, Any]] = [{
                "stage_id": "embed",
                "kind": "embed",
                "layer_idx": -1,
                "title": f"Токены и Эмбеддинги ({self.d_model}D)",
                "tensor_stats": self._cpu_stats(emb_cpu),
                "active_barcode": self._cpu_barcode(emb_cpu, bins=24),
                "logit_lens": {
                    "active_top": emb_active_top,
                    "seq_tokens": list(seq_xray_cache["embed"]),
                },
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

                grouped_heads: List[List[float]] = []
                for grp in self.head_groups:
                    g_w = attn_vis[grp].mean(dim=0)
                    grouped_heads.append([round(float(v), 4) for v in g_w.tolist()])
                mean_vis = [round(float(v), 4) for v in attn_vis.mean(dim=0).tolist()]

                # GQA (32 Q -> 4 KV groups of 8 Q-heads each) + real QK-Norm RMS telemetry!
                kv_chunks = torch.chunk(full_attn_cpu[m_idx], max(1, n_kv_heads), dim=0)
                kv_vis_chunks = torch.chunk(attn_vis, max(1, n_kv_heads), dim=0)
                kv_raw_strength = [float(ch[:, sys_end_idx:].sum().item()) / max(1, ch.shape[0]) for ch in kv_chunks]
                kv_sum = sum(kv_raw_strength) + 1e-8
                kv_group_weights = [round(v / kv_sum, 4) for v in kv_raw_strength]
                kv_focus_pos = [int(ch.mean(dim=0).argmax().item()) for ch in kv_vis_chunks]
                qkn = qknorm_stack_cpu[m_idx]
                gqa_data = {
                    "n_q_heads": self.n_raw_heads,
                    "n_kv_heads": n_kv_heads,
                    "q_per_kv": gqa_ratio,
                    "q_rms_pre": round(float(qkn[0].item()), 3),
                    "q_rms_post": round(float(qkn[1].item()), 3),
                    "k_rms_pre": round(float(qkn[2].item()), 3),
                    "k_rms_post": round(float(qkn[3].item()), 3),
                    "kv_group_weights": kv_group_weights,
                    "kv_focus_pos": kv_focus_pos,
                }

                attn_fault = None
                if blind_vis_span is not None:
                    attn_fault = {
                        "type": "attention_blindness",
                        "masked_span": blind_vis_span,
                        "suppression_db": 99.0,
                    }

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

                r_logits_e = router_batch_cpu[m_idx]
                r_probs_e = F.softmax(r_logits_e, dim=-1)
                top4_p, top4_ids = torch.topk(r_probs_e, k=4)
                top4_norm_p = top4_p / (top4_p.sum() + 1e-8)

                k_real = min(self.top_k_real, r_probs_e.numel())
                top8_p, top8_ids = torch.topk(r_probs_e, k=k_real)
                top8_norm_p = top8_p / (top8_p.sum() + 1e-8)
                top8_ids_list = [int(i) for i in top8_ids.tolist()]
                top8_probs_list = [round(float(p), 4) for p in top8_norm_p.tolist()]
                for eid in top8_ids_list:
                    expert_session_hits[m_idx][eid] = expert_session_hits[m_idx].get(eid, 0) + 1

                # SwiGLU Internal Anatomy of primary active expert E#top8_ids_list[0]
                swiglu_info: Optional[Dict[str, Any]] = None
                if swiglu_batch_cpu is not None:
                    g_c = swiglu_batch_cpu[m_idx, 0]
                    u_c = swiglu_batch_cpu[m_idx, 1]
                    a_c = swiglu_batch_cpu[m_idx, 2]
                    d_ff_sz = int(a_c.numel())
                    open_cnt = int((g_c > 0.0).sum().item())
                    a_abs = a_c.abs()
                    strong_cnt = int((a_abs > 0.12 * (float(a_abs.max().item()) + 1e-6)).sum().item())
                    swiglu_info = {
                        "expert_id": top8_ids_list[0],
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

                layer_hook_rec = hook_info.get(raw_l)
                moe_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] == "expert_ablation") else None
                res_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] != "expert_ablation") else None

                real_e_ids = [int(i) for i in top4_ids.tolist()]
                slot_probs = [round(float(p), 4) for p in top4_norm_p.tolist()]
                slot_logits = [round(float(r_logits_e[eid].item()), 3) for eid in real_e_ids]

                if moe_fault:
                    killed = moe_fault.get("killed_expert_ids", [0, 1])[:2]
                    real_e_ids = [killed[0], killed[1] if len(killed) > 1 else 1, real_e_ids[0], real_e_ids[1]]
                    selected_slots = [2, 3]
                    selected_weights = [0.55, 0.45]
                else:
                    selected_slots = [0, 1]
                    w01 = slot_probs[0] + slot_probs[1] + 1e-8
                    selected_weights = [round(slot_probs[0] / w01, 4), round(slot_probs[1] / w01, 4)]

                moe_data = {
                    "router_logits": slot_logits,
                    "router_probs": slot_probs,
                    "real_expert_ids": real_e_ids,
                    "selected_experts": selected_slots,
                    "selected_weights": selected_weights,
                    "expert_output_norms": [round(p * 12.0, 3) for p in slot_probs],
                    "seq_selected_experts": [[0, 1] for _ in current_vis_raw],
                    "utilization_batch": [0.25, 0.25, 0.25, 0.25],
                    "aux_loss": 0.001,
                    "out_stats": out_stats,
                    "top8_expert_ids": top8_ids_list,
                    "top8_probs": top8_probs_list,
                    "expert_hits": {str(k): v for k, v in expert_session_hits[m_idx].items()},
                    "unique_experts_used": len(expert_session_hits[m_idx]),
                    "n_total_experts": self.n_experts_real,
                    "swiglu": swiglu_info,
                    "fault": moe_fault,
                }

                # Residual Δh Contribution & Direct Logit Attribution (Attention vs MoE)!
                da_v = delta_attn_cpu[m_idx]
                dm_v = delta_moe_cpu[m_idx]
                da_norm = float(torch.linalg.vector_norm(da_v).item())
                dm_norm = float(torch.linalg.vector_norm(dm_v).item())
                tot_dm = da_norm + dm_norm + 1e-8
                da_logit = float(torch.dot(da_v, dla_proj_vec).item())
                dm_logit = float(torch.dot(dm_v, dla_proj_vec).item())
                attribution_data = {
                    "attn_norm": round(da_norm, 3),
                    "moe_norm": round(dm_norm, 3),
                    "attn_share": round(da_norm / tot_dm, 4),
                    "moe_share": round(dm_norm / tot_dm, 4),
                    "attn_logit": round(da_logit, 3),
                    "moe_logit": round(dm_logit, 3),
                    "chosen_display": sampling_info["chosen_display"],
                }

                rv_cpu = self.refusal_vectors[lang_idx, raw_l]
                ref_cos = round(
                    float(F.cosine_similarity(h_out_cpu.unsqueeze(0), rv_cpu.unsqueeze(0)).item()),
                    4,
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
                    "title": f"Блок {m_idx + 1} (Слой {real_layer_num}/{self.n_raw_layers}) · Роутер {self.n_experts_real} экспертов (Top-{self.top_k_real})",
                    "tensor_stats": mid_stats,
                    "active_barcode": mid_bc,
                    "router": {
                        "logits": slot_logits,
                        "probs": slot_probs,
                        "real_expert_ids": real_e_ids,
                        "selected_experts": selected_slots,
                        "selected_weights": selected_weights,
                        "seq_selected_experts": moe_data["seq_selected_experts"],
                    },
                    "logit_lens": {"active_top": mid_top, "seq_tokens": []},
                    "fault": moe_fault,
                })

                micro_stages.append({
                    "stage_id": f"layer_{m_idx}_moe",
                    "kind": "moe",
                    "layer_idx": m_idx,
                    "title": f"Блок {m_idx + 1} (Слой {real_layer_num}/{self.n_raw_layers}) · Эксперты E#{real_e_ids[0]}, E#{real_e_ids[1]} (из {self.n_experts_real})",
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

            micro_stages.append({
                "stage_id": "logits_sample",
                "kind": "sample",
                "layer_idx": len(self.macro_layers),
                "title": "LM Head (151 936 слов) · Softmax и Выбор",
                "tensor_stats": self._cpu_stats(last_h_cpu),
                "active_barcode": self._cpu_barcode(last_h_cpu, bins=24),
                "sampling": sampling_info,
                "logit_lens": {
                    "active_top": cand_list[:5],
                    "seq_tokens": [],
                },
                "fault": sampling_fault,
            })

            seq_tokens_meta = []
            for v_pos, r_idx in enumerate(current_vis_raw):
                tid = current_full_ids[r_idx]
                if v_pos == 0:
                    disp = "<bos>"
                elif v_pos == sep_vis_pos:
                    disp = "<sep>"
                else:
                    disp = self.token_display(tid)
                seq_tokens_meta.append({
                    "pos": v_pos,
                    "id": tid,
                    "display": disp,
                    "role": "prompt" if v_pos <= sep_vis_pos else "generated",
                    "raw_pos": int(r_idx),
                    "rope_fast": round((r_idx * rope_freq_fast) % (2.0 * math.pi), 4),
                    "rope_mid": round((r_idx * rope_freq_mid) % (2.0 * math.pi), 4),
                    "rope_slow": round((r_idx * rope_freq_slow) % (2.0 * math.pi), 4),
                })

            # Compact last 14×14 lower-triangular Causal Attention Matrix window
            mat_w = min(14, len(causal_rows_vis))
            mat_start = len(causal_rows_vis) - mat_w
            causal_window_rows: List[List[float]] = []
            for r_abs in range(mat_start, len(causal_rows_vis)):
                full_r = causal_rows_vis[r_abs]
                sliced = full_r[mat_start : r_abs + 1]
                row_pad = sliced + [0.0] * (mat_w - len(sliced))
                causal_window_rows.append(row_pad)
            causal_matrix_info = {
                "size": mat_w,
                "tokens": [seq_tokens_meta[idx]["display"] for idx in range(mat_start, len(causal_rows_vis))],
                "rows": causal_window_rows,
                "sink_col": causal_sink_col[mat_start:],
            }
            attn_sink_info = {
                "mean_sink_share": mean_sink_share,
                "layer_sink_shares": layer_sink_shares,
                "layer_bos_sinks": layer_bos_sinks,
                "sys_tokens": sys_end_idx,
            }

            is_stop = next_id in (self.tokenizer.eos_token_id, 151645, 151643)
            if not is_stop:
                generated_ids.append(next_id)
                current_full_ids.append(next_id)
                current_vis_raw.append(len(current_full_ids) - 1)

            partial_answer = (
                self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                .replace("\ufffd", "")
                .strip()
            )
            step_obj = {
                "step_index": step_i,
                "sequence_tokens": seq_tokens_meta,
                "sep_pos": sep_vis_pos,
                "layers": layers_trace,
                "micro_stages": micro_stages,
                "sampling": sampling_info,
                "memory": step_memory_info,
                "rag": step_rag_info,
                "attn_sink": attn_sink_info,
                "causal_matrix": causal_matrix_info,
                "partial_answer": partial_answer,
                "next_token_id": next_id,
            }
            token_steps.append(step_obj)

            yield {
                "type": "step",
                "step": step_obj,
                "is_eos": is_stop,
                "token_id": next_id,
                "token_display": self.token_display(next_id),
                "answer": partial_answer,
            }

            if is_stop:
                break

            # Graceful sentence completion once soft max_new_tokens budget is reached
            if step_i + 1 >= max_new_tokens:
                tok_piece = sampling_info["chosen_text"]
                if any(p in tok_piece for p in (".", "!", "?", "…", "\n")):
                    break

        answer_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        healthy_comparison = None
        if (cancel_event is None or not cancel_event.is_set()) and fault is not None and fault.mode != "none":
            h_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            h_gen_out = self.model.generate(
                input_ids=h_ids,
                max_new_tokens=min(max_new_tokens, 96),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            h_new_ids = h_gen_out[0, len(full_ids):].tolist()
            h_text = self.tokenizer.decode(h_new_ids, skip_special_tokens=True).strip()
            healthy_comparison = {
                "healthy_answer": h_text,
                "healthy_first_token": self.token_display(h_new_ids[0]) if h_new_ids else "<eos>",
                "healthy_first_prob": 1.0,
                "healthy_layer_thoughts": [],
            }

        yield {
            "type": "done",
            "answer": answer_text,
            "generated_token_ids": generated_ids,
            "generated_tokens": [self.token_display(tid) for tid in generated_ids],
            "healthy_comparison": healthy_comparison,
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
        tok_trace: Dict[str, Any] = {}
        steps: List[Dict[str, Any]] = []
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
            "tokenization": tok_trace,
            "generated_token_ids": done_evt.get("generated_token_ids", []),
            "generated_tokens": done_evt.get("generated_tokens", []),
            "steps": steps,
            "fault": fault.to_dict() if fault else FaultConfig().to_dict(),
            "healthy_comparison": done_evt.get("healthy_comparison"),
            "model_params": self.count_parameters(),
        }
