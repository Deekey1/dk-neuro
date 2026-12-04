from __future__ import annotations
import math
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoTokenizer,
    Inkling2LoopForConditionalGeneration,
)

from .config import FaultConfig
from .qwen_moe_engine import SYSTEM_PROMPT, _BYTE_DECODER


class InklingLoopNativeBackend:
    """
    Wraps Thinking Machines' `thinkingmachines/Inkling-2-Mini` (26.4B stored / 3.4B unique active /
    5.4B effective compute, 24 physical layers -> 6 entry + 3x12 looped core + 6 exit = 48 logical
    layer visits, 128 Softcapped-SwiGLU experts Top-8, 24Q -> 8KV GQA, Hybrid Sliding 1024 + Global 1M
    Attention, Attention Residuals, Cross-Pass MessageGate).

    Loads native NVFP4/MXFP8 safetensors directly into pure bfloat16 via transformers' official
    `Inkling2LoopDequantizeExperts` op and accelerates all 128-expert passes on Apple Metal (`mps`)
    with zero-sync batched `torch.bmm`.
    """

    def __init__(self, model_dir: Path, cache_dir: Path) -> None:
        self.model_dir = model_dir
        self.refusal_cache_path = cache_dir / "inkling2_mini_refusal_vecs.pt"
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

        # Strip NVIDIA ModelOpt NVFP4 quantizer header so transformers 5.25+ runs its built-in
        # `Inkling2LoopDequantizeExperts` (NVFP4 + MXFP8 -> bfloat16) cleanly on Apple Silicon!
        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        if hasattr(cfg, "quantization_config"):
            cfg.quantization_config = None
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "quantization_config"):
            cfg.text_config.quantization_config = None

        self.model = Inkling2LoopForConditionalGeneration.from_pretrained(
            str(model_dir),
            config=cfg,
            dtype=self.dtype,
            local_files_only=True,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()

        self.lm = self.model.model.language_model
        self.tcfg = self.lm.config
        self.tcfg.output_router_logits = True
        self._patch_mps_fast_experts()
        self._patch_mps_fast_short_conv()
        self._init_arch_meta()

        self.refusal_vectors = torch.zeros(2, self.n_logical_layers, self.d_model, dtype=torch.float32)
        self._init_or_load_refusal_vectors()

    def _init_arch_meta(self) -> None:
        self.n_physical_layers: int = int(self.tcfg.num_hidden_layers)  # 24
        self.loop_start: int = int(getattr(self.tcfg, "loop_layer_index_start", 6))
        self.loop_end: int = int(getattr(self.tcfg, "loop_layer_index_end", 18))
        self.loop_num_passes: int = int(getattr(self.tcfg, "loop_num_passes", 3))
        self.n_loop_layers: int = max(1, self.loop_end - self.loop_start)
        self.n_logical_layers: int = (
            self.n_physical_layers + self.n_loop_layers * max(0, self.loop_num_passes - 1)
        )  # 48
        self.n_raw_layers: int = self.n_logical_layers

        self.n_raw_heads: int = int(self.tcfg.num_attention_heads)  # 24
        self.n_kv_heads: int = int(getattr(self.tcfg, "num_key_value_heads", 8))
        self.head_dim: int = int(getattr(self.tcfg, "head_dim", 128))
        self.rope_theta: float = float(getattr(self.tcfg, "rope_theta", 1_000_000.0))
        self.d_model: int = int(self.tcfg.hidden_size)  # 2304
        self.vocab_size: int = int(getattr(self.tcfg, "unpadded_vocab_size", self.tcfg.vocab_size))
        self.n_experts_real: int = int(getattr(self.tcfg, "n_routed_experts", 128))
        self.top_k_real: int = int(getattr(self.tcfg, "num_experts_per_tok", 8))
        self.d_ff_real: int = int(getattr(self.tcfg, "moe_intermediate_size", 1152))
        self.sliding_window_size: int = int(getattr(self.tcfg, "sliding_window_size", 1024))

        # Build exact visit map for all logical layer visits (0..47): (physical_layer_idx, pass_num, zone)
        self.visit_schedule: List[Tuple[int, int, str]] = []
        for l_i in range(0, self.loop_start):
            self.visit_schedule.append((l_i, 1, "entry"))
        for p_i in range(1, self.loop_num_passes + 1):
            for l_i in range(self.loop_start, self.loop_end):
                self.visit_schedule.append((l_i, p_i, "loop"))
        for l_i in range(self.loop_end, self.n_physical_layers):
            self.visit_schedule.append((l_i, 1, "exit"))

        # Map 6 visual shelves to the 6 exact architectural milestones of Inkling-2-Mini:
        # Shelf 0: Entry end (L6 · Global)
        # Shelf 1: Loop Pass 1 end (L18 · Pass 1)
        # Shelf 2: Loop Pass 2 end (L18 · Pass 2 ⟳)
        # Shelf 3: Loop Pass 3 end (L18 · Pass 3 ⟳)
        # Shelf 4: Exit A (L21 · Sliding 1024 + sConv)
        # Shelf 5: Exit B (L24 · Global 1M)
        n_post = max(1, self.n_physical_layers - self.loop_end)
        v_entry = max(0, self.loop_start - 1)
        v_p1 = self.loop_start + self.n_loop_layers - 1
        v_p2 = min(self.n_logical_layers - 1, v_p1 + self.n_loop_layers)
        v_p3 = min(self.n_logical_layers - 1, v_p2 + self.n_loop_layers)
        v_exit_a = min(self.n_logical_layers - 1, v_p3 + max(1, n_post // 2))
        v_exit_b = self.n_logical_layers - 1
        self.macro_visits: List[int] = [v_entry, v_p1, v_p2, v_p3, v_exit_a, v_exit_b]

        self.shelf_meta: List[Dict[str, Any]] = []
        for s_idx, v_idx in enumerate(self.macro_visits):
            phys_l, pass_n, zone = self.visit_schedule[v_idx]
            raw_mod = self.lm.layers[phys_l]
            a_type = "sliding" if "sliding" in str(getattr(raw_mod, "attention_type", "full")) else "global"
            if zone == "entry":
                lbl = f"Вход L1–{self.loop_start} · {a_type.upper()}"
            elif zone == "loop":
                lbl = f"Цикл {pass_n}/{self.loop_num_passes}{' ⟳' if pass_n > 1 else ''} · L{self.loop_start + 1}–{self.loop_end}"
            else:
                lbl = f"Выход L{phys_l + 1} · {'SWA 1024' if a_type == 'sliding' else 'Global 1M'}"
            self.shelf_meta.append({
                "shelf_idx": s_idx,
                "visit_idx": v_idx,
                "physical_layer": phys_l,
                "pass_num": pass_n,
                "zone": zone,
                "attn_type": a_type,
                "label": lbl,
            })

        self.head_groups: List[List[int]] = [
            grp.tolist() for grp in torch.chunk(torch.arange(self.n_raw_heads), 6)
        ]

        # Exact parameter accounting (Inkling-2-Mini: 26.4B stored, 3.4B unique active, 5.4B effective compute)
        self._total_params: int = sum(p.numel() for p in self.lm.parameters()) + sum(
            p.numel() for p in self.model.lm_head.parameters()
        )
        per_exp = 3 * self.d_model * self.d_ff_real
        inactive_exp_p = self.n_physical_layers * max(0, self.n_experts_real - self.top_k_real) * per_exp
        self._active_unique_params: int = max(1, self._total_params - inactive_exp_p)
        loop_active_per_layer = (
            self.top_k_real * per_exp
            + 2 * self.d_model * self.n_raw_heads * self.head_dim
            + 2 * self.d_model * self.n_kv_heads * self.head_dim
        )
        self._effective_compute_params: int = self._active_unique_params + (
            self.n_loop_layers * max(0, self.loop_num_passes - 1) * loop_active_per_layer
        )

    def _patch_mps_fast_experts(self) -> None:
        """
        Zero-sync batched `torch.bmm` expert kernel for `Inkling2LoopExperts` on Metal (`mps`),
        preserving exact SoftcappedSwiGLU (`_apply_gate`) and float32 weighted accumulation.
        """
        def fast_experts_forward(
            exp_self: Any,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            n_tok = hidden_states.shape[0]
            k_sel = top_k_index.shape[1]
            w_dtype = exp_self.gate_up_proj.dtype
            hs_w = hidden_states.to(w_dtype)
            if n_tok == 1:
                idx_0 = top_k_index[0]
                x_0 = hs_w[0].view(1, -1, 1).expand(k_sel, -1, 1)
                gu = torch.bmm(exp_self.gate_up_proj.index_select(0, idx_0), x_0).squeeze(-1)
                act = exp_self._apply_gate(gu).to(exp_self.down_proj.dtype).unsqueeze(-1)
                dn = torch.bmm(exp_self.down_proj.index_select(0, idx_0), act).squeeze(-1)
                out_fp32 = (dn.float() * top_k_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True)
                return out_fp32.to(hidden_states.dtype)

            out = torch.empty_like(hidden_states)
            for s in range(0, n_tok, 6):
                e = min(n_tok, s + 6)
                b = e - s
                idx_flat = top_k_index[s:e].reshape(-1)
                x_rep = hs_w[s:e].unsqueeze(1).expand(b, k_sel, -1).reshape(b * k_sel, -1, 1)
                gu = torch.bmm(exp_self.gate_up_proj.index_select(0, idx_flat), x_rep).squeeze(-1)
                act = exp_self._apply_gate(gu).to(exp_self.down_proj.dtype).unsqueeze(-1)
                dn = torch.bmm(exp_self.down_proj.index_select(0, idx_flat), act).squeeze(-1).view(b, k_sel, -1)
                out_fp32 = (dn.float() * top_k_weights[s:e].float().unsqueeze(-1)).sum(dim=1)
                out[s:e] = out_fp32.to(hidden_states.dtype)
            return out

        for layer in self.lm.layers:
            experts_mod = getattr(layer.mlp, "experts", None)
            if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
                experts_mod.forward = types.MethodType(fast_experts_forward, experts_mod)

    def _patch_mps_fast_short_conv(self) -> None:
        """
        Replaces `F.conv1d(..., groups=hidden_size)` in `Inkling2LoopShortConvolution` with pure
        vectorized multiply-sum dot products over the 4-tap window. Avoids PyTorch's slow
        `causal_conv1d` fallback and MPS/CPU grouped-conv overhead across all 192 conv calls/token.
        """
        def fast_short_conv_forward(
            conv_self: Any,
            hidden_states: torch.Tensor,
            dynamic_input: Optional[torch.Tensor] = None,
            cache: Any = None,
            conv_mask: Optional[torch.Tensor] = None,
            cache_offset: int = 0,
            **kwargs: Any,
        ) -> torch.Tensor:
            cache_layer_idx = conv_self.layer_idx + cache_offset
            input_dtype = hidden_states.dtype
            hs = hidden_states.float()
            residual = hs
            if conv_mask is not None:
                hs = hs * conv_mask[:, :, None].to(hs.dtype)
            hs = hs.transpose(1, 2)  # [B, C, T]

            seq_len = hs.shape[-1]
            conv_state = (
                cache.get_conv_state(cache_layer_idx, state_idx=conv_self.conv_idx)
                if cache is not None
                else None
            )
            weight = conv_self.conv1d.weight.squeeze(1)  # [C, K]
            bias = conv_self.conv1d.bias
            k = weight.shape[-1]

            if conv_state is not None and seq_len == 1 and not cache.is_recording_past(cache_layer_idx):
                cache.increase_count(cache_layer_idx, conv_self.conv_idx)
                state_len = conv_state.shape[-1]
                cat = torch.cat([conv_state, hs], dim=-1).to(weight.dtype)
                conv_state.copy_(cat[:, :, -state_len:])
                out = (cat[:, :, -k:] * weight.unsqueeze(0)).sum(dim=-1, keepdim=True)
                if bias is not None:
                    out = out + bias.view(1, -1, 1)
                hs = out.to(hs.dtype)
            else:
                if cache is not None:
                    hs = cache.update_conv_state(
                        hs, cache_layer_idx, state_idx=conv_self.conv_idx, conv_kernel_size=k
                    )
                x_w = hs.to(weight.dtype)
                x_pad = F.pad(x_w, (k - 1, 0))
                out = (x_pad.unfold(-1, k, 1) * weight[None, :, None, :]).sum(dim=-1)
                if bias is not None:
                    out = out + bias.view(1, -1, 1)
                hs = out.to(hs.dtype)
                if cache is not None:
                    hs = hs[:, :, -seq_len:]

            hs = hs.transpose(1, 2)
            hs = (hs + residual) / math.sqrt(conv_self.conv_kernel_size + 1)
            return hs.to(dtype=input_dtype)

        for mod in self.lm.modules():
            if type(mod).__name__ == "Inkling2LoopShortConvolution" and hasattr(mod, "conv1d"):
                mod.forward = types.MethodType(fast_short_conv_forward, mod)

    def get_config_summary(self) -> Dict[str, Any]:
        return {
            "model_name": f"DK NEURO · Inkling 2 Mini (Loop 3×12 · {self.n_experts_real}E)",
            "model_id": "inkling2",
            "is_looped": True,
            "vocab_size": self.vocab_size,
            "block_size": 1048576,
            "d_model": self.d_model,
            "n_layers": len(self.macro_visits),
            "n_raw_layers": self.n_logical_layers,
            "n_physical_layers": self.n_physical_layers,
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "loop_num_passes": self.loop_num_passes,
            "sliding_window_size": self.sliding_window_size,
            "n_heads": len(self.head_groups),
            "n_raw_heads": self.n_raw_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "default_system_prompt": SYSTEM_PROMPT,
            "n_experts": 4,
            "n_raw_experts": self.n_experts_real,
            "top_k_experts": self.top_k_real,
            "d_ff": self.d_ff_real,
            "dropout": 0.0,
            "aux_loss_coef": 0.001,
        }

    def count_parameters(self) -> Dict[str, int]:
        return {
            "total": self._total_params,
            "active_per_token": self._active_unique_params,
            "effective_compute_per_token": self._effective_compute_params,
            "experts_total": self.n_physical_layers * self.n_experts_real,
            "experts_active_per_layer": self.top_k_real,
        }

    def _stop_ids(self) -> set[int]:
        ids = {200006, 200010, 199999}
        for tok_str in ("<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
        if isinstance(self.tokenizer.eos_token_id, int):
            ids.add(self.tokenizer.eos_token_id)
        return ids

    def _special_id(self, tok_str: str, fallback: int) -> int:
        tid = self.tokenizer.convert_tokens_to_ids(tok_str)
        return tid if isinstance(tid, int) and tid >= 0 else fallback

    def token_display(self, tid: int) -> str:
        stop_ids = self._stop_ids()
        if tid in stop_ids:
            return "<eos>"
        if tid == self._special_id("<|begin_of_text|>", 200011):
            return "<bos>"
        if tid in (
            self._special_id("<|content_text|>", 200004),
            self._special_id("<|message_model|>", 200001),
            self._special_id("<|message_user|>", 200000),
        ):
            return "<sep>"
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
        bos_id = self._special_id("<|begin_of_text|>", 200011)
        sep_id = self._special_id("<|content_text|>", 200004)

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

    def _build_inkling_ids_with_memory(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        rag_context: Optional[str] = None,
    ) -> Tuple[List[int], List[int], int, List[Dict[str, Any]], int, Optional[Dict[str, Any]]]:
        """
        Builds exact Inkling-2-Mini chat template tokens (with Thinking effort level: 0 so latent
        reasoning happens inside the 3x12 Looped Core without verbose CoT preamble), tracking exact
        system prefix, RAG document span, and multi-turn KV-Cache spans.
        """
        msg_sys = self._special_id("<|message_system|>", 200002)
        msg_user = self._special_id("<|message_user|>", 200000)
        msg_model = self._special_id("<|message_model|>", 200001)
        ct_text = self._special_id("<|content_text|>", 200004)
        end_msg = self._special_id("<|end_message|>", 200008)
        end_samp = self._special_id("<|content_model_end_sampling|>", 200006)

        eff_sys = (system_prompt or "").strip() or SYSTEM_PROMPT
        full_ids: List[int] = (
            [msg_sys, ct_text]
            + self.tokenizer.encode(eff_sys, add_special_tokens=False)
            + [end_msg]
            + [msg_sys, ct_text]
            + self.tokenizer.encode("Thinking effort level: 0", add_special_tokens=False)
            + [end_msg]
        )
        sys_end_idx = len(full_ids)

        rag_meta: Optional[Dict[str, Any]] = None
        clean_rag = (rag_context or "").strip()[:1600]
        if clean_rag:
            rag_start = len(full_ids)
            full_ids.extend([msg_user, ct_text])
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
                + [end_msg, msg_model, ct_text]
                + self.tokenizer.encode("Принял внешний документ RAG к сведению.", add_special_tokens=False)
                + [end_msg, end_samp]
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
                full_ids.extend([msg_user, ct_text])
                u_c_start = len(full_ids)
                u_toks = self.tokenizer.encode(p_txt, add_special_tokens=False) if p_txt else []
                full_ids.extend(u_toks)
                u_c_end = len(full_ids)
                full_ids.extend([end_msg, msg_model, ct_text])
                a_c_start = len(full_ids)
                a_toks = self.tokenizer.encode(a_txt, add_special_tokens=False) if a_txt else []
                full_ids.extend(a_toks)
                a_c_end = len(full_ids)
                full_ids.extend([end_msg, end_samp])
                turn_end = len(full_ids)
                mem_spans_meta.append({
                    "turn_index": t_idx,
                    "prompt_preview": p_txt[:64] + ("…" if len(p_txt) > 64 else ""),
                    "answer_preview": a_txt[:80] + ("…" if len(a_txt) > 80 else ""),
                    "start": turn_start,
                    "end": turn_end,
                    "user_tokens": len(u_toks),
                    "assistant_tokens": len(a_toks),
                    "total_tokens": turn_end - turn_start,
                    "content_indices": list(range(u_c_start, u_c_end)) + list(range(a_c_start, a_c_end)),
                })

        full_ids.extend([msg_user, ct_text])
        S = len(full_ids)
        user_ids = self.tokenizer.encode(prompt.strip(), add_special_tokens=False)
        suffix_ids = [end_msg, msg_model, ct_text]
        full_ids.extend(user_ids)
        full_ids.extend(suffix_ids)
        U = len(user_ids)
        A = len(suffix_ids)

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
        for lang_i, ref_list, nrm_list in pairs:
            def mean_h(prompts: List[str]) -> torch.Tensor:
                acc = torch.zeros(self.n_logical_layers, self.d_model, dtype=torch.float32)
                for p in prompts:
                    f_ids, _, _, _, _, _ = self._build_inkling_ids_with_memory(p)
                    inp = torch.tensor([f_ids], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=inp, output_hidden_states=True, use_cache=False)
                    n_hs = min(self.n_logical_layers, len(out.hidden_states) - 1)
                    for l_i in range(n_hs):
                        acc[l_i] += out.hidden_states[l_i + 1][0, -1].detach().cpu().float()
                return acc / len(prompts)

            diff = mean_h(ref_list) - mean_h(nrm_list)
            self.refusal_vectors[lang_i].copy_(diff)
        torch.save(self.refusal_vectors, self.refusal_cache_path)

    @contextmanager
    def _telemetry_hooks(self) -> Iterator[Dict[str, Any]]:
        """
        Zero-sync GPU hooks on Inkling-2-Mini's physical layers corresponding to the 6 macro-shelves!
        Because looped physical layers execute 3 times per token, each hook appends into a per-layer
        list where index 0 = Pass 1, index 1 = Pass 2, index 2 = Pass 3!
        """
        handles = []
        monitored_phys = sorted({sm["physical_layer"] for sm in self.shelf_meta})
        loop_tail_phys = self.shelf_meta[1]["physical_layer"]

        cap: Dict[str, Any] = {
            "delta_attn": {p: [] for p in monitored_phys},
            "moe_in": {p: [] for p in monitored_phys},
            "delta_moe": {p: [] for p in monitored_phys},
            "q_rms": {p: [] for p in monitored_phys},
            "k_rms": {p: [] for p in monitored_phys},
            "msg_gate_delta": [],   # [Pass 2 ratio, Pass 3 ratio] on loop core!
            "msg_gate_retain": [],  # [Pass 2 cosine, Pass 3 cosine]
        }

        def _last_rms(x: torch.Tensor) -> torch.Tensor:
            sl = x[0, -1] if x.ndim >= 3 else x[-1]
            return torch.sqrt(sl.detach().float().pow(2).mean() + 1e-8)

        try:
            for phys_l in monitored_phys:
                layer = self.lm.layers[phys_l]

                def make_attn_h(pl: int):
                    def _h(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            cap["delta_attn"][pl].append(t[0, -1].detach())
                    return _h
                handles.append(layer.self_attn.register_forward_hook(make_attn_h(phys_l)))

                if hasattr(layer.self_attn, "q_proj"):
                    def make_qp_h(pl: int):
                        def _h(_mod: Any, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                cap["q_rms"][pl].append(_last_rms(out))
                        return _h
                    handles.append(layer.self_attn.q_proj.register_forward_hook(make_qp_h(phys_l)))

                if hasattr(layer.self_attn, "k_proj"):
                    def make_kp_h(pl: int):
                        def _h(_mod: Any, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                cap["k_rms"][pl].append(_last_rms(out))
                        return _h
                    handles.append(layer.self_attn.k_proj.register_forward_hook(make_kp_h(phys_l)))

                if hasattr(layer, "post_attention_layernorm"):
                    def make_ln_h(pl: int):
                        def _h(_mod: Any, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                cap["moe_in"][pl].append(out[0, -1].detach())
                        return _h
                    handles.append(layer.post_attention_layernorm.register_forward_hook(make_ln_h(phys_l)))

                def make_mlp_h(pl: int):
                    def _h(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            cap["delta_moe"][pl].append(t[0, -1].detach())
                    return _h
                handles.append(layer.mlp.register_forward_hook(make_mlp_h(phys_l)))

            # Hook MessageGate on the looped core representative layer to measure exact Pass 2 & Pass 3 gating!
            loop_mod = self.lm.layers[loop_tail_phys]
            if hasattr(loop_mod, "mlp_message_gate"):
                def _mg_hook(_mod: Any, inp: Any, out: Any) -> None:
                    if len(inp) >= 2 and isinstance(inp[0], torch.Tensor) and isinstance(out, torch.Tensor):
                        h_in = inp[0][0, -1].detach().float()
                        h_out = out[0, -1].detach().float()
                        ratio = torch.linalg.vector_norm(h_out - h_in) / (torch.linalg.vector_norm(h_in) + 1e-6)
                        cos = F.cosine_similarity(h_out.unsqueeze(0), h_in.unsqueeze(0))[0]
                        cap["msg_gate_delta"].append(ratio)
                        cap["msg_gate_retain"].append(cos)
                handles.append(loop_mod.mlp_message_gate.register_forward_hook(_mg_hook))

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
        target_shelf = max(0, min(len(self.shelf_meta) - 1, fault.target_layer))
        target_phys = self.shelf_meta[target_shelf]["physical_layer"]
        try:
            if fault.mode == "false_refusal":
                decay = 1.0 if gen_step == 0 else (0.5 if gen_step == 1 else 0.0)
                if decay > 0.0:
                    visit_idx = self.shelf_meta[target_shelf]["visit_idx"]
                    rv = self.refusal_vectors[lang_idx, visit_idx].to(self.device, dtype=self.dtype)
                    rv_unit = rv / (torch.linalg.vector_norm(rv.float()).to(self.dtype) + 1e-6)
                    for pl in range(target_phys, min(target_phys + 4, self.n_physical_layers)):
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
                        handles.append(self.lm.layers[pl].register_forward_hook(make_r(pl, rv_unit)))
            elif fault.mode == "activation_noise":
                for pl in range(target_phys, self.n_physical_layers):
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
                    handles.append(self.lm.layers[pl].register_forward_hook(make_n(pl)))
            elif fault.mode == "expert_ablation":
                for pl in range(target_phys, self.n_physical_layers):
                    def make_g(layer_id: int):
                        def _h(_m: Any, _i: Any, gout: Any) -> Any:
                            if isinstance(gout, tuple) and len(gout) == 3:
                                rl, rw, sel = gout
                                ml, ms = rl.clone(), sel.clone()
                                ka = int(sel.shape[-1])
                                _, top_i = torch.topk(ml[-1].float(), k=ka)
                                _, bot_i = torch.topk(ml[-1].float(), k=ka, largest=False)
                                ml[-1, top_i] = -1e4
                                ms[-1] = bot_i.to(sel.dtype)
                                hook_records[layer_id] = {
                                    "type": "expert_ablation",
                                    "disabled_experts": [0, 1],
                                    "forced_expert": 2,
                                    "killed_expert_ids": [int(x) for x in top_i[:4].cpu().tolist()],
                                }
                                return (ml, rw, ms)
                            return gout
                        return _h
                    handles.append(self.lm.layers[pl].mlp.gate.register_forward_hook(make_g(pl)))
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
        norm_dtype = self.lm.norm.weight.dtype
        normed = self.lm.norm(vecs_2d.unsqueeze(0).to(norm_dtype)).to(self.model.lm_head.weight.dtype)
        logits_bf = self.model.lm_head(normed)[0]
        if hasattr(self.model, "logit_softcap"):
            logits_bf = self.model.logit_softcap(logits_bf.float())
        top_vals, top_i = torch.topk(logits_bf, k=top_k, dim=-1)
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
            self._build_inkling_ids_with_memory(prompt, history, system_prompt, rag_context)
        )

        # In Inkling-2-Mini each looped pass maintains its own KV cache (48 logical KV layers)
        kv_bytes_per_token = 2 * self.n_logical_layers * self.n_kv_heads * self.head_dim * 2
        gqa_ratio = max(1, self.n_raw_heads // max(1, self.n_kv_heads))
        mem_tok_total = sum(m["total_tokens"] for m in mem_spans_meta)
        rag_tok_total = rag_meta["total_tokens"] if rag_meta else 0
        stop_ids = self._stop_ids()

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
            **{f"macro_{m}": [] for m in range(len(self.macro_visits))},
        }
        expert_session_hits: List[Dict[int, int]] = [{} for _ in range(len(self.macro_visits))]
        causal_rows_vis: List[List[float]] = []
        causal_sink_col: List[float] = []
        norm_weight_cpu = self.lm.norm.weight.detach().float().cpu()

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
                with self._fault_hooks(fault, lang_idx, step_i) as hook_info:
                    outputs = self.model(
                        input_ids=inp_ids,
                        attention_mask=attn_mask,
                        cache=past_kv,
                        use_cache=True,
                        output_attentions=True,
                        output_hidden_states=True,
                        output_router_logits=True,
                    )

            past_kv = outputs.cache
            n_hs_avail = len(outputs.hidden_states)
            n_att_avail = len(outputs.attentions)
            n_rtr_avail = len(outputs.router_logits)

            def _safe_v(v_i: int, limit: int) -> int:
                return max(0, min(limit - 1, v_i))

            if step_i == 0:
                n_vis = len(current_vis_raw)
                prefill_blocks = [outputs.hidden_states[0][0, current_vis_raw]]
                for v_idx in self.macro_visits:
                    prefill_blocks.append(outputs.hidden_states[_safe_v(v_idx + 1, n_hs_avail)][0, current_vis_raw])
                prefill_cat = torch.cat(prefill_blocks, dim=0)
                prefill_tops = self._project_logit_lens_batch(prefill_cat, top_k=1)
                prefill_cpu = prefill_cat.float().cpu()
                keys_order = ["embed"] + [f"macro_{m}" for m in range(len(self.macro_visits))]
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
                    [outputs.attentions[_safe_v(v_idx, n_att_avail)][0].mean(dim=0) for v_idx in self.macro_visits],
                    dim=0,
                ).mean(dim=0)
                sub_mat_cpu = prefill_mean_mat.index_select(0, vis_idx_dev).index_select(1, vis_idx_dev).float().cpu()
                sink_col_cpu = prefill_mean_mat.index_select(0, vis_idx_dev)[:, :sys_end_idx].sum(dim=-1).float().cpu()
                for r_i in range(n_vis):
                    row_slice = sub_mat_cpu[r_i, : r_i + 1]
                    row_sum = float(row_slice.sum().item()) + 1e-8
                    causal_rows_vis.append([round(float(v) / row_sum, 4) for v in row_slice.tolist()])
                    causal_sink_col.append(round(float(sink_col_cpu[r_i].item()), 4))

            # Batch-project ALL 13 active vectors [emb, in_0..5, out_0..5] in ONE GPU call!
            active_stack_list = [outputs.hidden_states[0][0, -1]]
            for v_idx in self.macro_visits:
                active_stack_list.append(outputs.hidden_states[_safe_v(v_idx, n_hs_avail)][0, -1])
                active_stack_list.append(outputs.hidden_states[_safe_v(v_idx + 1, n_hs_avail)][0, -1])
            active_gpu_stack = torch.stack(active_stack_list, dim=0)
            active_batch_preds = self._project_logit_lens_batch(active_gpu_stack, top_k=5)

            # Retrieve per-shelf GPU captures matching exact pass index (pass_num - 1)
            zero_vec = torch.zeros(self.d_model, device=self.device, dtype=self.dtype)
            zero_sc = torch.tensor(0.0, device=self.device, dtype=torch.float32)

            def _pick_cap(bucket: Dict[int, List[torch.Tensor]], sm: Dict[str, Any], default: torch.Tensor) -> torch.Tensor:
                lst = bucket.get(sm["physical_layer"], [])
                if not lst:
                    return default
                idx = min(len(lst) - 1, max(0, sm["pass_num"] - 1))
                return lst[idx]

            # Exact SoftcappedSwiGLU neuron sparsity for top-1 expert on each shelf!
            swiglu_gpu_rows: List[torch.Tensor] = []
            has_swiglu_fast = True
            for m_idx, sm in enumerate(self.shelf_meta):
                phys_l = sm["physical_layer"]
                v_idx = _safe_v(sm["visit_idx"], n_rtr_avail)
                experts_mod = getattr(self.lm.layers[phys_l].mlp, "experts", None)
                x_moe = _pick_cap(tel_cap["moe_in"], sm, zero_vec)
                if experts_mod is not None and hasattr(experts_mod, "gate_up_proj") and x_moe is not zero_vec:
                    r_vec = outputs.router_logits[v_idx][-1]
                    e0_gpu = r_vec.argmax()
                    gu = torch.mv(
                        experts_mod.gate_up_proj[e0_gpu],
                        x_moe.to(experts_mod.gate_up_proj.dtype),
                    )
                    g_v, u_v = gu.chunk(2, dim=-1)
                    act_v = experts_mod.act_fn(g_v, u_v)
                    swiglu_gpu_rows.append(torch.stack([g_v.float(), u_v.float(), act_v.float()], dim=0))
                else:
                    has_swiglu_fast = False

            d_attn_stack = torch.stack([_pick_cap(tel_cap["delta_attn"], sm, zero_vec).to(self.dtype) for sm in self.shelf_meta], dim=0)
            d_moe_stack = torch.stack([_pick_cap(tel_cap["delta_moe"], sm, zero_vec).to(self.dtype) for sm in self.shelf_meta], dim=0)
            qk_stack_cpu = torch.stack(
                [
                    torch.stack([
                        _pick_cap(tel_cap["q_rms"], sm, zero_sc),
                        _pick_cap(tel_cap["k_rms"], sm, zero_sc),
                    ])
                    for sm in self.shelf_meta
                ],
                dim=0,
            ).float().cpu()

            mg_delta_cpu = (
                torch.stack(tel_cap["msg_gate_delta"]).float().cpu().tolist()
                if tel_cap["msg_gate_delta"]
                else []
            )
            mg_retain_cpu = (
                torch.stack(tel_cap["msg_gate_retain"]).float().cpu().tolist()
                if tel_cap["msg_gate_retain"]
                else []
            )

            packed_vecs_cpu = torch.cat(
                [
                    active_gpu_stack.float(),
                    outputs.hidden_states[-1][0, -1:].float(),
                    d_attn_stack.float(),
                    d_moe_stack.float(),
                ],
                dim=0,
            ).cpu()
            all_vecs_cpu = packed_vecs_cpu[:14]
            delta_attn_cpu = packed_vecs_cpu[14:20]
            delta_moe_cpu = packed_vecs_cpu[20:26]

            swiglu_batch_cpu = (
                torch.stack(swiglu_gpu_rows, dim=0).float().cpu()
                if (has_swiglu_fast and len(swiglu_gpu_rows) == len(self.macro_visits))
                else None
            )

            full_attn_cpu = torch.stack(
                [outputs.attentions[_safe_v(v_idx, n_att_avail)][0, :, -1, :] for v_idx in self.macro_visits],
                dim=0,
            ).float().cpu()
            vis_idx_cpu = torch.tensor(current_vis_raw, dtype=torch.long)
            attn_batch_cpu = full_attn_cpu.index_select(-1, vis_idx_cpu)
            router_batch_cpu = torch.stack(
                [outputs.router_logits[_safe_v(v_idx, n_rtr_avail)][-1] for v_idx in self.macro_visits], dim=0
            ).float().cpu()
            logits = torch.nan_to_num(outputs.logits[0, -1].float().cpu(), nan=0.0, posinf=50.0, neginf=-50.0)

            layer_mean_full = full_attn_cpu.mean(dim=1)
            dialogue_mass = layer_mean_full[:, sys_end_idx:].sum(dim=-1) + 1e-8
            avg_across_layers = layer_mean_full.mean(dim=0)

            # In Inkling-2-Mini, learned sinks absorb weight outside the sequence too (1 - sum(attn))!
            layer_sink_shares = [
                round(
                    min(
                        1.0,
                        float(layer_mean_full[m, :sys_end_idx].sum().item())
                        + max(0.0, 1.0 - float(layer_mean_full[m].sum().item())),
                    ),
                    4,
                )
                for m in range(len(self.macro_visits))
            ]
            layer_bos_sinks = [
                round(max(0.0, 1.0 - float(layer_mean_full[m].sum().item())) + float(layer_mean_full[m, 0].item()), 4)
                for m in range(len(self.macro_visits))
            ]
            mean_sink_share = round(sum(layer_sink_shares) / max(1, len(layer_sink_shares)), 4)

            if step_i > 0:
                new_vis_row = avg_across_layers.index_select(0, vis_idx_cpu)
                new_row_sum = float(new_vis_row.sum().item()) + 1e-8
                causal_rows_vis.append([round(float(v) / new_row_sum, 4) for v in new_vis_row.tolist()])
                causal_sink_col.append(mean_sink_share)

            # RAG Grounding
            step_rag_info: Optional[Dict[str, Any]] = None
            if rag_meta is not None:
                rs, re = rag_meta["start"], rag_meta["end"]
                rag_l_shares = (layer_mean_full[:, rs:re].sum(dim=-1) / dialogue_mass).tolist()
                rag_mean_sh = float(sum(rag_l_shares) / max(1, len(rag_l_shares)))
                rc_idxs = rag_meta["content_indices"]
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

            # Multi-turn KV-Cache memory recall
            mem_turns_trace: List[Dict[str, Any]] = []
            sum_recall_share = 0.0
            for m_meta in mem_spans_meta:
                ms, me = m_meta["start"], m_meta["end"]
                l_shares = (layer_mean_full[:, ms:me].sum(dim=-1) / dialogue_mass).tolist()
                mean_sh = float(sum(l_shares) / max(1, len(l_shares)))
                sum_recall_share += mean_sh
                c_idxs = m_meta["content_indices"]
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
                for m_idx in range(len(self.macro_visits)):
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

            # Sampling pipeline: Repetition Penalty -> Temperature -> Top-K & Top-P & Min-P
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
                rep_penalized_ids = {tid for tid in generated_ids[-64:] if tid not in stop_ids}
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
                if rep_tok not in stop_ids:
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
                "chosen_text": "" if next_id in stop_ids else self.tokenizer.decode([next_id]),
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
            w_u_chosen = self.model.lm_head.weight[next_id].detach().float().cpu()
            dla_proj_vec = (norm_weight_cpu / rms_final_denom) * w_u_chosen

            emb_cpu = all_vecs_cpu[0]
            micro_stages: List[Dict[str, Any]] = [{
                "stage_id": "embed",
                "kind": "embed",
                "layer_idx": -1,
                "title": f"Токены и Эмбеддинги ({self.d_model}D · Inkling-2-Mini)",
                "tensor_stats": self._cpu_stats(emb_cpu),
                "active_barcode": self._cpu_barcode(emb_cpu, bins=24),
                "logit_lens": {"active_top": active_batch_preds[0], "seq_tokens": list(seq_xray_cache["embed"])},
                "fault": None,
            }]

            layers_trace: List[Dict[str, Any]] = []
            loop_passes_summary: List[Dict[str, Any]] = []
            prev_loop_vec: Optional[torch.Tensor] = None

            for m_idx, sm in enumerate(self.shelf_meta):
                phys_l = sm["physical_layer"]
                v_idx = sm["visit_idx"]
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

                # GQA (24Q -> 8KV) + L2-Clipped Q/K RMS telemetry
                kv_chunks = torch.chunk(full_attn_cpu[m_idx], max(1, min(4, self.n_kv_heads)), dim=0)
                kv_vis_chunks = torch.chunk(attn_vis, max(1, min(4, self.n_kv_heads)), dim=0)
                kv_raw_s = [float(ch[:, sys_end_idx:].sum().item()) / max(1, ch.shape[0]) for ch in kv_chunks]
                kv_sum = sum(kv_raw_s) + 1e-8
                q_rms_v = round(float(qk_stack_cpu[m_idx, 0].item()), 3)
                k_rms_v = round(float(qk_stack_cpu[m_idx, 1].item()), 3)
                gqa_data = {
                    "n_q_heads": self.n_raw_heads,
                    "n_kv_heads": self.n_kv_heads,
                    "q_per_kv": gqa_ratio,
                    "q_rms_pre": round(mid_stats["std"], 3),
                    "q_rms_post": q_rms_v,
                    "k_rms_pre": round(mid_stats["std"], 3),
                    "k_rms_post": k_rms_v,
                    "kv_group_weights": [round(v / kv_sum, 4) for v in kv_raw_s],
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

                r_logits_e = router_batch_cpu[m_idx]
                r_probs_e = F.softmax(r_logits_e, dim=-1)
                top4_p, top4_ids = torch.topk(r_probs_e, k=min(4, r_probs_e.numel()))
                top4_norm_p = top4_p / (top4_p.sum() + 1e-8)

                k_real = min(self.top_k_real, r_probs_e.numel())
                top8_p, top8_ids = torch.topk(r_probs_e, k=k_real)
                top8_norm_p = top8_p / (top8_p.sum() + 1e-8)
                top8_ids_list = [int(i) for i in top8_ids.tolist()]
                top8_probs_list = [round(float(p), 4) for p in top8_norm_p.tolist()]
                for eid in top8_ids_list:
                    expert_session_hits[m_idx][eid] = expert_session_hits[m_idx].get(eid, 0) + 1

                swiglu_info: Optional[Dict[str, Any]] = None
                if swiglu_batch_cpu is not None:
                    g_c, u_c, a_c = swiglu_batch_cpu[m_idx, 0], swiglu_batch_cpu[m_idx, 1], swiglu_batch_cpu[m_idx, 2]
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

                layer_hook_rec = hook_info.get(phys_l)
                moe_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] == "expert_ablation") else None
                res_fault = layer_hook_rec if (layer_hook_rec and layer_hook_rec["type"] != "expert_ablation") else None

                real_e_ids = [int(i) for i in top4_ids.tolist()]
                slot_probs = [round(float(p), 4) for p in top4_norm_p.tolist()]
                slot_logits = [round(float(r_logits_e[eid].item()), 3) for eid in real_e_ids]
                if moe_fault:
                    killed = moe_fault.get("killed_expert_ids", [0, 1])[:2]
                    real_e_ids = [killed[0], killed[1] if len(killed) > 1 else 1, real_e_ids[0], real_e_ids[1]]
                    selected_slots, selected_weights = [2, 3], [0.55, 0.45]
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

                da_v, dm_v = delta_attn_cpu[m_idx], delta_moe_cpu[m_idx]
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

                # Track Pass 1 -> Pass 2 -> Pass 3 latent evolution for the Looped Core Inspector & 3D Conduit!
                if sm["zone"] == "loop":
                    shift_val = 0.0
                    if prev_loop_vec is not None:
                        cos_p = float(F.cosine_similarity(h_out_cpu.unsqueeze(0), prev_loop_vec.unsqueeze(0)).item())
                        shift_val = round(max(0.0, 1.0 - cos_p), 4)
                    prev_loop_vec = h_out_cpu
                    p_idx = sm["pass_num"]
                    mg_d = round(float(mg_delta_cpu[p_idx - 2]), 3) if p_idx >= 2 and (p_idx - 2) < len(mg_delta_cpu) else 0.0
                    mg_r = round(float(mg_retain_cpu[p_idx - 2]), 3) if p_idx >= 2 and (p_idx - 2) < len(mg_retain_cpu) else 1.0
                    loop_passes_summary.append({
                        "pass_idx": p_idx,
                        "shelf_idx": m_idx,
                        "top_pred": out_top[0]["display"] if out_top else "",
                        "top_prob": out_top[0]["prob"] if out_top else 0.0,
                        "top3": out_top[:3],
                        "state_norm": out_stats["norm"],
                        "shift_from_prev": shift_val,
                        "msg_gate_delta": mg_d,
                        "msg_gate_retain": mg_r,
                        "top_experts": top8_ids_list[:4],
                    })

                rv_cpu = self.refusal_vectors[lang_idx, _safe_v(v_idx, self.n_logical_layers)]
                ref_cos = round(float(F.cosine_similarity(h_out_cpu.unsqueeze(0), rv_cpu.unsqueeze(0)).item()), 4)

                micro_stages.append({
                    "stage_id": f"layer_{m_idx}_attn",
                    "kind": "attention",
                    "layer_idx": m_idx,
                    "title": f"{sm['label']} · Attention ×{self.n_raw_heads}",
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
                    "title": f"{sm['label']} · Роутер {self.n_experts_real}E (Top-{self.top_k_real})",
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
                    "title": f"{sm['label']} · Эксперты E#{real_e_ids[0]}, E#{real_e_ids[1]}",
                    "tensor_stats": out_stats,
                    "active_barcode": out_bc,
                    "moe": moe_data,
                    "refusal_cosine": ref_cos,
                    "logit_lens": {"active_top": out_top, "seq_tokens": seq_snap},
                    "fault": res_fault or moe_fault,
                })

                layers_trace.append({
                    "layer_idx": m_idx,
                    "real_layer_num": phys_l + 1,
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
                "layer_idx": len(self.macro_visits),
                "title": f"LM Head ({self.vocab_size:,} слов · Softcap 30) · Softmax",
                "tensor_stats": self._cpu_stats(last_h_cpu),
                "active_barcode": self._cpu_barcode(last_h_cpu, bins=24),
                "sampling": sampling_info,
                "logit_lens": {"active_top": cand_list[:5], "seq_tokens": []},
                "fault": sampling_fault,
            })

            seq_tokens_meta = []
            for v_pos, r_idx in enumerate(current_vis_raw):
                tid = current_full_ids[r_idx]
                disp = "<bos>" if v_pos == 0 else ("<sep>" if v_pos == sep_vis_pos else self.token_display(tid))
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

            mat_w = min(14, len(causal_rows_vis))
            mat_start = len(causal_rows_vis) - mat_w
            causal_window_rows = [
                causal_rows_vis[r_abs][mat_start : r_abs + 1] + [0.0] * (mat_w - (r_abs - mat_start + 1))
                for r_abs in range(mat_start, len(causal_rows_vis))
            ]

            loop_core_info = {
                "active": True,
                "physical_layers": self.n_physical_layers,
                "logical_layers": self.n_logical_layers,
                "core_range": [self.loop_start + 1, self.loop_end],
                "num_passes": self.loop_num_passes,
                "stored_params_b": round(self._total_params / 1e9, 1),
                "active_unique_b": round(self._active_unique_params / 1e9, 1),
                "effective_compute_b": round(self._effective_compute_params / 1e9, 1),
                "sliding_window_size": self.sliding_window_size,
                "passes": loop_passes_summary,
                "layer_meta": self.shelf_meta,
            }

            is_stop = next_id in stop_ids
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
                "attn_sink": {
                    "mean_sink_share": mean_sink_share,
                    "layer_sink_shares": layer_sink_shares,
                    "layer_bos_sinks": layer_bos_sinks,
                    "sys_tokens": sys_end_idx,
                },
                "causal_matrix": {
                    "size": mat_w,
                    "tokens": [seq_tokens_meta[idx]["display"] for idx in range(mat_start, len(causal_rows_vis))],
                    "rows": causal_window_rows,
                    "sink_col": causal_sink_col[mat_start:],
                },
                "loop_core": loop_core_info,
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
            if step_i + 1 >= max_new_tokens:
                if any(p in sampling_info["chosen_text"] for p in (".", "!", "?", "…", "\n")):
                    break

        answer_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        healthy_comparison = None
        if (cancel_event is None or not cancel_event.is_set()) and fault is not None and fault.mode != "none":
            h_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            h_gen_out = self.model.generate(
                input_ids=h_ids,
                max_new_tokens=min(max_new_tokens, 64),
                do_sample=False,
                eos_token_id=list(stop_ids),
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
