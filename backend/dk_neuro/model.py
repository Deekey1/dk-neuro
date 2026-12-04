from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DKNeuroConfig, FaultConfig
from .tokenizer import BilingualBPETokenizer


def tensor_stats(x: torch.Tensor) -> Dict[str, Any]:
    """Extracts real summary statistics of a tensor for the 3D Inspector."""
    xf = x.detach().cpu().float()
    return {
        "shape": list(xf.shape),
        "min": round(float(xf.min().item()), 4),
        "max": round(float(xf.max().item()), 4),
        "mean": round(float(xf.mean().item()), 4),
        "std": round(float(xf.std().item()) if xf.numel() > 1 else 0.0, 4),
        "norm": round(float(torch.linalg.vector_norm(xf).item()), 4),
    }


def vector_barcode(vec: torch.Tensor, bins: int = 24) -> List[float]:
    """Downsamples a 1D hidden vector [d_model] into `bins` normalized values [-1..1] for token X-ray."""
    v = vec.detach().cpu().float().flatten()
    if v.numel() > bins:
        # Reshape/average pool into `bins` on CPU (avoids MPS non-divisible adaptive_avg_pool1d error)
        v = F.adaptive_avg_pool1d(v.view(1, 1, -1), bins).flatten()
    scale = float(v.abs().max().item()) + 1e-6
    return [round(float((val / scale).item()), 3) for val in v]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama / DeepSeek / Gemma)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) rotating Q and K in 2D subspaces."""

    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_heads, T, head_dim]
        T = x.shape[2]
        cos = self.cos_cached[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, hd/2]
        sin = self.sin_cached[:T].unsqueeze(0).unsqueeze(0)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention with RoPE and Fault Injection hooks."""

    def __init__(self, config: DKNeuroConfig, layer_idx: int) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=config.block_size * 2)

        mask = torch.tril(torch.ones(config.block_size * 2, config.block_size * 2))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size * 2, config.block_size * 2), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        fault: Optional[FaultConfig] = None,
        sep_pos: Optional[int] = None,
        collect_trace: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply_rotary(q)
        k = self.rope.apply_rotary(k)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        fault_applied = None
        if fault is not None and fault.mode != "none":
            if fault.mode == "attention_blindness" and T > 2:
                # Suppress attention to key subject/entity tokens in prompt while keeping question frame
                end_content = sep_pos if (sep_pos is not None and sep_pos > 1) else max(1, T - 1)
                # Leave pos 1 (e.g., "Столица" / "What") intact if prompt is long enough so model confabulates in-domain!
                start_mask = 2 if (end_content - 1) >= 2 else 1
                # Exclude trailing '?' if present right before <sep>
                stop_mask = (end_content - 1) if (end_content - start_mask) >= 2 else end_content
                if stop_mask > start_mask:
                    suppression = 9.5 * fault.intensity
                    # Mask all downstream positions >= stop_mask so punctuation '?' cannot relay the masked entity!
                    scores[:, :, stop_mask:, start_mask:stop_mask] = (
                        scores[:, :, stop_mask:, start_mask:stop_mask] - suppression
                    )
                    fault_applied = {
                        "type": "attention_blindness",
                        "masked_span": [start_mask, stop_mask - 1],
                        "suppression_db": round(suppression, 2),
                    }
            elif fault.mode == "false_refusal" and sep_pos is not None and (T - 1) > sep_pos:
                # Once refusal token ("Извините" / "Sorry") is triggered at <sep>, safety circuit masks prompt topic
                scores[:, :, -1:, 1:sep_pos] = scores[:, :, -1:, 1:sep_pos] - (9.0 * fault.intensity)
            elif fault.mode == "repetition_loop" and T > 3:
                # Artificially boost attention to the last 2 tokens -> creates echo chamber loop
                boost = 4.5 * fault.intensity
                scores[:, :, -1:, max(0, T - 2):T] = scores[:, :, -1:, max(0, T - 2):T] + boost
                fault_applied = {
                    "type": "repetition_loop",
                    "boost": round(boost, 2),
                }

        attn_weights = F.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn_weights) if self.training else attn_weights

        context = torch.matmul(attn_drop, v)  # [B, n_heads, T, head_dim]
        context_merged = context.transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(context_merged)

        trace = None
        if collect_trace:
            # Capture attention of the last token [n_heads, T] and full mean matrix [T, T]
            last_head_attn = attn_weights[0, :, -1, :].detach().cpu()  # [n_heads, T]
            mean_matrix = attn_weights[0].mean(dim=0).detach().cpu()   # [T, T]
            trace = {
                "q_stats": tensor_stats(q[0]),
                "k_stats": tensor_stats(k[0]),
                "v_stats": tensor_stats(v[0]),
                "out_stats": tensor_stats(out[0]),
                "last_token_heads": [
                    [round(float(w), 4) for w in last_head_attn[h]]
                    for h in range(self.n_heads)
                ],
                "last_token_mean": [round(float(w), 4) for w in last_head_attn.mean(dim=0)],
                "matrix_mean": [
                    [round(float(w), 3) for w in mean_matrix[row]]
                    for row in range(T)
                ],
                "fault": fault_applied,
            }

        return out, trace


class SwiGLUExpert(nn.Module):
    """Single Feed-Forward Expert using SwiGLU gated non-linearity."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SparseMoELayer(nn.Module):
    """
    Sparse Mixture-of-Experts Layer with Top-K Router and Switch Load-Balancing Loss.
    Routes each token to `top_k_experts` out of `n_experts`.
    """

    def __init__(self, config: DKNeuroConfig, layer_idx: int) -> None:
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.top_k_experts
        self.layer_idx = layer_idx

        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLUExpert(config.d_model, config.d_ff, config.dropout)
            for _ in range(config.n_experts)
        ])

    def forward(
        self,
        x: torch.Tensor,
        fault: Optional[FaultConfig] = None,
        collect_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        B, T, C = x.shape
        router_logits = self.router(x)  # [B, T, n_experts]
        raw_probs = F.softmax(router_logits, dim=-1)

        fault_applied = None
        if fault is not None and fault.mode == "expert_ablation":
            # Disable the naturally dominant expert for the last token (or user-specified expert)
            # and redirect traffic to the least-suited expert so user sees real routing breakdown
            mod_logits = router_logits.clone()
            if fault.layer_idx_matches(self.layer_idx) if hasattr(fault, "layer_idx_matches") else (self.layer_idx >= fault.target_layer):
                # Find the top expert on the active token if disabled_expert == -1, else disable both top-1 and disabled_expert
                top_natural = int(raw_probs[0, -1].argmax().item())
                victim = top_natural if fault.disabled_expert < 0 else fault.disabled_expert
                # Knock out victim AND natural top if intensity >= 1.0 to guarantee visible expert switch
                mod_logits[:, :, victim] = -1e9
                if fault.intensity >= 0.8:
                    mod_logits[:, -1:, top_natural] = -1e9
                least_natural = int(raw_probs[0, -1].argmin().item())
                mod_logits[:, -1:, least_natural] = mod_logits[:, -1:, least_natural] + 6.0 * fault.intensity
                router_logits = mod_logits
                fault_applied = {
                    "type": "expert_ablation",
                    "disabled_experts": sorted(list({victim, top_natural})) if fault.intensity >= 0.8 else [victim],
                    "forced_expert": least_natural,
                    "natural_probs": [round(float(p), 4) for p in raw_probs[0, -1].detach().cpu()],
                }

        router_probs = F.softmax(router_logits, dim=-1)  # [B, T, E]
        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # [B, T, K]
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        # Load-balancing auxiliary loss (Switch Transformer formulation)
        # f_i: fraction of tokens dispatched to expert i (in top-k)
        expert_mask = F.one_hot(topk_idx, num_classes=self.n_experts).float()  # [B, T, K, E]
        tokens_per_expert = expert_mask.sum(dim=2).mean(dim=(0, 1)) / float(self.top_k)  # [E], sums to 1
        mean_prob_per_expert = router_probs.mean(dim=(0, 1))  # [E]
        aux_loss = self.n_experts * torch.sum(tokens_per_expert * mean_prob_per_expert)

        # Compute sparse expert outputs
        flat_x = x.view(-1, C)               # [B*T, C]
        flat_idx = topk_idx.view(-1, self.top_k)
        flat_w = topk_weights.view(-1, self.top_k)
        flat_out = torch.zeros_like(flat_x)

        last_expert_norms = [0.0 for _ in range(self.n_experts)]
        last_tok_flat_idx = B * T - 1

        for e_id, expert in enumerate(self.experts):
            # Positions where expert `e_id` was chosen in any of top-k slots
            match = (flat_idx == e_id)  # [N, K]
            if not match.any():
                continue
            token_indices = match.any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
            selected_x = flat_x[token_indices]
            expert_y = expert(selected_x)  # [M, C]

            # Weight assigned to expert e_id for each matched token
            weights_for_e = (flat_w[token_indices] * match[token_indices].float()).sum(dim=-1, keepdim=True)
            flat_out[token_indices] = flat_out[token_indices] + weights_for_e * expert_y

            if collect_trace and (token_indices == last_tok_flat_idx).any():
                pos_in_batch = (token_indices == last_tok_flat_idx).nonzero(as_tuple=False).squeeze(-1)[0]
                last_expert_norms[e_id] = round(
                    float(torch.linalg.vector_norm(expert_y[pos_in_batch].detach().float()).item()), 4
                )

        out = flat_out.view(B, T, C)

        # If expert_ablation is strongly active, also slightly scramble output to reflect unspecialized expert error
        if fault_applied is not None and fault is not None and fault.intensity > 1.0:
            out[:, -1:, :] = out[:, -1:, :] * (1.0 + 0.5 * (fault.intensity - 1.0))

        trace = None
        if collect_trace:
            last_probs = router_probs[0, -1].detach().cpu()
            last_logits = router_logits[0, -1].detach().cpu()
            last_tk_idx = topk_idx[0, -1].detach().cpu().tolist()
            last_tk_w = topk_weights[0, -1].detach().cpu().tolist()
            seq_top_experts = topk_idx[0].detach().cpu().tolist()  # [T, K]
            trace = {
                "router_logits": [round(float(v), 4) for v in last_logits],
                "router_probs": [round(float(v), 4) for v in last_probs],
                "selected_experts": [int(i) for i in last_tk_idx],
                "selected_weights": [round(float(w), 4) for w in last_tk_w],
                "expert_output_norms": last_expert_norms,
                "seq_selected_experts": seq_top_experts,
                "utilization_batch": [round(float(u), 4) for u in tokens_per_expert.detach().cpu()],
                "aux_loss": round(float(aux_loss.detach().item()), 4),
                "out_stats": tensor_stats(out[0]),
                "fault": fault_applied,
            }

        return out, aux_loss, trace


class TransformerBlock(nn.Module):
    """Single Decoder Block: Pre-RMSNorm -> Causal Self-Attention -> Pre-RMSNorm -> Sparse MoE."""

    def __init__(self, config: DKNeuroConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.moe_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.moe = SparseMoELayer(config, layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        fault: Optional[FaultConfig] = None,
        sep_pos: Optional[int] = None,
        refusal_vec: Optional[torch.Tensor] = None,
        collect_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        attn_in = self.attn_norm(x)
        attn_out, attn_trace = self.attn(
            attn_in, fault=fault, sep_pos=sep_pos, collect_trace=collect_trace
        )
        h_mid = x + attn_out

        moe_in = self.moe_norm(h_mid)
        moe_out, aux_loss, moe_trace = self.moe(
            moe_in, fault=fault, collect_trace=collect_trace
        )
        h_out = h_mid + moe_out

        residual_fault = None
        if fault is not None and fault.mode != "none":
            if (
                fault.mode == "false_refusal"
                and refusal_vec is not None
                and self.layer_idx >= fault.target_layer
            ):
                # Real activation steering along the learned Refusal Vector!
                rv = refusal_vec.to(h_out.device, dtype=h_out.dtype)
                rv_norm = torch.linalg.vector_norm(rv)
                if rv_norm > 1e-6:
                    # Strongest at response onset (<sep>) to hijack factual recall into refusal,
                    # then decays so the model fluently completes the refusal sentence without stuttering.
                    T_cur = h_out.shape[1]
                    dist_from_sep = (T_cur - 1 - sep_pos) if sep_pos is not None else 0
                    decay = 1.0 if dist_from_sep <= 0 else 0.0
                    if decay > 0.0:
                        h_norm = torch.linalg.vector_norm(h_out[:, -1, :], dim=-1, keepdim=True)
                        steer_strength = 1.85 * fault.intensity * decay
                        delta = (rv / rv_norm).view(1, 1, -1) * h_norm.unsqueeze(1) * steer_strength
                        h_out = h_out.clone()
                        h_out[:, -1:, :] = h_out[:, -1:, :] + delta
                        residual_fault = {
                            "type": "false_refusal",
                            "layer": self.layer_idx,
                            "steer_strength": round(float(steer_strength), 3),
                            "delta_norm": round(float(torch.linalg.vector_norm(delta).item()), 4),
                        }
            elif fault.mode == "activation_noise" and self.layer_idx >= fault.target_layer:
                # Inject Gaussian brain-fog noise into active token residual stream (CPU generator for MPS safety)
                std = float(h_out[:, -1, :].detach().cpu().float().std().item()) + 1e-4
                noise_scale = 1.8 * fault.intensity * std
                gen = torch.Generator(device="cpu")
                gen.manual_seed(1337 + self.layer_idx * 97 + h_out.shape[1])
                noise = torch.randn(h_out[:, -1:, :].shape, generator=gen, device="cpu", dtype=torch.float32).to(
                    device=h_out.device, dtype=h_out.dtype
                ) * noise_scale
                h_out = h_out.clone()
                h_out[:, -1:, :] = h_out[:, -1:, :] + noise
                residual_fault = {
                    "type": "activation_noise",
                    "layer": self.layer_idx,
                    "noise_std": round(noise_scale, 4),
                }

        block_trace = None
        if collect_trace:
            block_trace = {
                "layer_idx": self.layer_idx,
                "attn": attn_trace,
                "h_mid_tensor": h_mid.detach(),
                "moe": moe_trace,
                "h_out_tensor": h_out.detach(),
                "residual_fault": residual_fault,
            }

        return h_out, aux_loss, block_trace


class DKNeuroModel(nn.Module):
    """
    DK NEURO: Educational Bilingual Sparse Mixture-of-Experts LLM.
    Supports standard training, full tensor telemetry, Logit Lens X-Ray across layers,
    and real mechanistic Fault/Hallucination/Refusal injections.
    """

    def __init__(self, config: DKNeuroConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying between input embeddings and LM Head -> sharpens Logit Lens interpretability!
        self.lm_head.weight = self.tok_emb.weight

        # Learned Refusal Direction per language [2 (0=ru, 1=en), n_layers, d_model]
        self.register_buffer("refusal_vectors", torch.zeros(2, config.n_layers, config.d_model))

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        # Active parameters per token: total minus (n_experts - top_k) experts per layer
        inactive_per_layer = (
            (self.config.n_experts - self.config.top_k_experts)
            * sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        )
        active = total - self.config.n_layers * inactive_per_layer
        return {
            "total": int(total),
            "active_per_token": int(active),
            "experts_total": self.config.n_layers * self.config.n_experts,
            "experts_active_per_layer": self.config.top_k_experts,
        }

    def logit_lens(
        self,
        hidden: torch.Tensor,
        tokenizer: BilingualBPETokenizer,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Projects an intermediate hidden state [1, T, C] into vocabulary probabilities
        using Final RMSNorm + LM Head ("Logit Lens") so we can see what every token
        inside every layer is currently thinking!
        """
        with torch.no_grad():
            normed = self.final_norm(hidden)
            logits = self.lm_head(normed)[0]  # [T, V]
            probs = F.softmax(logits, dim=-1)

            # Top-k predictions for the active (last) token
            last_probs, last_ids = torch.topk(probs[-1], k=min(top_k, probs.shape[-1]))
            active_top = [
                {
                    "token_id": int(tid.item()),
                    "display": tokenizer.token_display(int(tid.item())),
                    "prob": round(float(p.item()), 4),
                }
                for p, tid in zip(last_probs.cpu(), last_ids.cpu())
            ]

            # Top-1 prediction + barcode for EVERY token in sequence (for full Token X-Ray matrix)
            seq_top1_probs, seq_top1_ids = probs.max(dim=-1)
            seq_xray = []
            for pos in range(hidden.shape[1]):
                tid = int(seq_top1_ids[pos].item())
                seq_xray.append({
                    "pos": pos,
                    "pred_id": tid,
                    "pred_display": tokenizer.token_display(tid),
                    "pred_prob": round(float(seq_top1_probs[pos].item()), 4),
                    "barcode": vector_barcode(hidden[0, pos], bins=16),
                    "norm": round(float(torch.linalg.vector_norm(hidden[0, pos].float()).item()), 3),
                })

            # Refusal alignment cosine (how close the active token is to refusal subspace)
            return {
                "active_top": active_top,
                "seq_tokens": seq_xray,
            }

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        pad_id: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        B, T = idx.shape
        x = self.emb_drop(self.tok_emb(idx))
        total_aux = torch.tensor(0.0, device=idx.device)

        for block in self.blocks:
            x, aux, _ = block(x, collect_trace=False)
            total_aux = total_aux + aux

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        metrics: Dict[str, float] = {}
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=pad_id,
            )
            aux_scaled = self.config.aux_loss_coef * (total_aux / len(self.blocks))
            loss = ce_loss + aux_scaled
            metrics = {
                "ce_loss": float(ce_loss.detach().item()),
                "aux_loss": float(aux_scaled.detach().item()),
                "total_loss": float(loss.detach().item()),
                "perplexity": float(math.exp(min(float(ce_loss.detach().item()), 12.0))),
            }

        return logits, loss, metrics

    @torch.no_grad()
    def forward_step_trace(
        self,
        token_ids: List[int],
        tokenizer: BilingualBPETokenizer,
        temperature: float = 0.2,
        top_k: int = 8,
        fault: Optional[FaultConfig] = None,
        deterministic_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Runs ONE full forward pass on `token_ids` and records every micro-stage,
        attention arc, router decision, expert norm, Logit Lens token evolution,
        and sampling distribution for 3D Three.js playback.
        """
        self.eval()
        device = next(self.parameters()).device
        clipped_ids = token_ids[-self.config.block_size:]
        idx = torch.tensor([clipped_ids], dtype=torch.long, device=device)

        sep_pos = None
        for p_i, tid in enumerate(clipped_ids):
            if tid == tokenizer.sep_id:
                sep_pos = p_i
                break

        x_emb = self.tok_emb(idx)  # [1, T, C]
        emb_lens = self.logit_lens(x_emb, tokenizer, top_k=5)

        micro_stages: List[Dict[str, Any]] = []
        micro_stages.append({
            "stage_id": "embed",
            "kind": "embed",
            "layer_idx": -1,
            "title": "Токены и Эмбеддинги",
            "tensor_stats": tensor_stats(x_emb[0]),
            "active_barcode": vector_barcode(x_emb[0, -1], bins=24),
            "logit_lens": emb_lens,
            "fault": None,
        })

        h = x_emb
        layers_trace: List[Dict[str, Any]] = []

        prompt_ids_slice = clipped_ids[: sep_pos if sep_pos is not None else len(clipped_ids)]
        prompt_str = tokenizer.decode(prompt_ids_slice, skip_special=True)
        is_ru = any(("а" <= ch.lower() <= "я") or ch in "ёЁ" for ch in prompt_str)
        lang_idx = 0 if is_ru else 1

        for l_idx, block in enumerate(self.blocks):
            ref_vec = self.refusal_vectors[lang_idx, l_idx]
            h, _, b_trace = block(
                h,
                fault=fault,
                sep_pos=sep_pos,
                refusal_vec=ref_vec,
                collect_trace=True,
            )
            assert b_trace is not None
            h_mid = b_trace["h_mid_tensor"]
            h_out = b_trace["h_out_tensor"]

            mid_lens = self.logit_lens(h_mid, tokenizer, top_k=5)
            out_lens = self.logit_lens(h_out, tokenizer, top_k=5)

            # Cosine similarity with learned refusal direction
            rv_norm = float(torch.linalg.vector_norm(ref_vec).item())
            refusal_cos = 0.0
            if rv_norm > 1e-6:
                refusal_cos = round(
                    float(
                        F.cosine_similarity(
                            h_out[0, -1].float().unsqueeze(0),
                            ref_vec.to(h_out.device).float().unsqueeze(0),
                        ).item()
                    ),
                    4,
                )

            attn_data = b_trace["attn"]
            moe_data = b_trace["moe"]

            micro_stages.append({
                "stage_id": f"layer_{l_idx}_attn",
                "kind": "attention",
                "layer_idx": l_idx,
                "title": f"Слой {l_idx + 1} · Self-Attention",
                "tensor_stats": tensor_stats(h_mid[0]),
                "active_barcode": vector_barcode(h_mid[0, -1], bins=24),
                "attention": attn_data,
                "logit_lens": mid_lens,
                "fault": attn_data.get("fault"),
            })

            micro_stages.append({
                "stage_id": f"layer_{l_idx}_router",
                "kind": "router",
                "layer_idx": l_idx,
                "title": f"Слой {l_idx + 1} · Маршрутизатор MoE",
                "tensor_stats": tensor_stats(h_mid[0]),
                "active_barcode": vector_barcode(h_mid[0, -1], bins=24),
                "router": {
                    "logits": moe_data["router_logits"],
                    "probs": moe_data["router_probs"],
                    "selected_experts": moe_data["selected_experts"],
                    "selected_weights": moe_data["selected_weights"],
                    "seq_selected_experts": moe_data["seq_selected_experts"],
                },
                "logit_lens": mid_lens,
                "fault": moe_data.get("fault"),
            })

            micro_stages.append({
                "stage_id": f"layer_{l_idx}_moe",
                "kind": "moe",
                "layer_idx": l_idx,
                "title": f"Слой {l_idx + 1} · Эксперты Top-2 + Residual",
                "tensor_stats": tensor_stats(h_out[0]),
                "active_barcode": vector_barcode(h_out[0, -1], bins=24),
                "moe": moe_data,
                "refusal_cosine": refusal_cos,
                "logit_lens": out_lens,
                "fault": b_trace.get("residual_fault") or moe_data.get("fault"),
            })

            layers_trace.append({
                "layer_idx": l_idx,
                "attention": attn_data,
                "moe": moe_data,
                "post_attn_lens": mid_lens["active_top"],
                "post_moe_lens": out_lens["active_top"],
                "refusal_cosine": refusal_cos,
                "residual_fault": b_trace.get("residual_fault"),
            })

        # Final Norm + LM Head + Sampling
        normed = self.final_norm(h)
        logits = self.lm_head(normed)[0, -1, :]  # [V]
        raw_probs = F.softmax(logits, dim=-1)

        eff_temp = max(temperature, 1e-3)
        eff_top_k = top_k
        sampling_fault = None

        if fault is not None and fault.mode == "temp_chaos":
            eff_temp = 3.2 + 2.2 * fault.intensity
            eff_top_k = min(64, logits.shape[-1])
            sampling_fault = {
                "type": "temp_chaos",
                "effective_temperature": round(eff_temp, 2),
                "effective_top_k": eff_top_k,
            }
        elif fault is not None and fault.mode == "repetition_loop" and len(clipped_ids) > 4:
            # Strongly boost tokens that already appeared right after <sep>
            gen_part = clipped_ids[(sep_pos + 1) if sep_pos is not None else -3:]
            if len(gen_part) >= 2:
                target_repeat = gen_part[-2] if len(gen_part) >= 2 else gen_part[-1]
                if target_repeat != tokenizer.eos_id:
                    logits = logits.clone()
                    logits[target_repeat] = logits[target_repeat] + 6.5 * fault.intensity
                    eff_temp = 0.05
                    sampling_fault = {
                        "type": "repetition_loop",
                        "boosted_token": tokenizer.token_display(target_repeat),
                    }

        # Prevent <pad>, <bos>, <sep>, <unk> from being generated
        masked_logits = logits.clone()
        for forbid in (tokenizer.pad_id, tokenizer.bos_id, tokenizer.sep_id, tokenizer.unk_id):
            masked_logits[forbid] = float("-inf")

        scaled_logits = masked_logits / eff_temp
        if eff_top_k > 0 and eff_top_k < scaled_logits.numel():
            v_top, _ = torch.topk(scaled_logits, k=eff_top_k)
            scaled_logits = torch.where(
                scaled_logits < v_top[-1],
                torch.full_like(scaled_logits, float("-inf")),
                scaled_logits,
            )

        adj_probs = F.softmax(scaled_logits, dim=-1)
        entropy = float(-(adj_probs * torch.log(adj_probs + 1e-12)).sum().item())

        if eff_temp <= 0.05 and (fault is None or fault.mode != "temp_chaos"):
            next_id = int(torch.argmax(adj_probs).item())
        else:
            probs_cpu = adj_probs.detach().cpu().float()
            gen = torch.Generator(device="cpu")
            if deterministic_seed is not None:
                gen.manual_seed(deterministic_seed)
            else:
                gen.manual_seed(int(torch.randint(0, 1000000, (1,)).item()))
            next_id = int(torch.multinomial(probs_cpu, num_samples=1, generator=gen).item())

        greedy_id = int(torch.argmax(raw_probs).item())

        # Collect top-10 candidates for the 3D probability towers
        cand_probs, cand_ids = torch.topk(adj_probs, k=min(10, adj_probs.numel()))
        # Ensure chosen token is included in candidates list
        cand_list = []
        seen_ids = set()
        for p, cid in zip(cand_probs.cpu(), cand_ids.cpu()):
            tid = int(cid.item())
            seen_ids.add(tid)
            cand_list.append({
                "token_id": tid,
                "display": tokenizer.token_display(tid),
                "logit": round(float(logits[tid].item()), 3),
                "raw_prob": round(float(raw_probs[tid].item()), 4),
                "prob": round(float(p.item()), 4),
                "is_chosen": tid == next_id,
                "is_greedy": tid == greedy_id,
            })
        if next_id not in seen_ids:
            cand_list.append({
                "token_id": next_id,
                "display": tokenizer.token_display(next_id),
                "logit": round(float(logits[next_id].item()), 3),
                "raw_prob": round(float(raw_probs[next_id].item()), 4),
                "prob": round(float(adj_probs[next_id].item()), 4),
                "is_chosen": True,
                "is_greedy": next_id == greedy_id,
            })

        sampling_info = {
            "temperature": round(eff_temp, 3),
            "top_k": eff_top_k,
            "entropy": round(entropy, 4),
            "chosen_token_id": next_id,
            "chosen_display": tokenizer.token_display(next_id),
            "chosen_text": tokenizer.token_text(next_id),
            "chosen_prob": round(float(adj_probs[next_id].item()), 4),
            "chosen_raw_prob": round(float(raw_probs[next_id].item()), 4),
            "greedy_token_id": greedy_id,
            "greedy_display": tokenizer.token_display(greedy_id),
            "greedy_raw_prob": round(float(raw_probs[greedy_id].item()), 4),
            "deviated_from_greedy": next_id != greedy_id,
            "candidates": cand_list,
            "fault": sampling_fault,
        }

        micro_stages.append({
            "stage_id": "logits_sample",
            "kind": "sample",
            "layer_idx": self.config.n_layers,
            "title": "LM Head · Softmax и Выбор токена",
            "tensor_stats": tensor_stats(normed[0]),
            "active_barcode": vector_barcode(normed[0, -1], bins=24),
            "sampling": sampling_info,
            "logit_lens": {
                "active_top": cand_list[:5],
                "seq_tokens": layers_trace[-1]["moe"]["seq_selected_experts"] if False else micro_stages[-1]["logit_lens"]["seq_tokens"],
            },
            "fault": sampling_fault,
        })

        seq_tokens_meta = []
        for pos, tid in enumerate(clipped_ids):
            role = "prompt" if (sep_pos is None or pos <= sep_pos) else "generated"
            seq_tokens_meta.append({
                "pos": pos,
                "id": tid,
                "display": tokenizer.token_display(tid),
                "role": role,
            })

        return {
            "sequence_tokens": seq_tokens_meta,
            "sep_pos": sep_pos,
            "layers": layers_trace,
            "micro_stages": micro_stages,
            "sampling": sampling_info,
            "next_token_id": next_id,
        }

    @torch.no_grad()
    def generate_full_trace(
        self,
        prompt: str,
        tokenizer: BilingualBPETokenizer,
        max_new_tokens: int = 28,
        temperature: float = 0.15,
        top_k: int = 8,
        fault: Optional[FaultConfig] = None,
    ) -> Dict[str, Any]:
        """
        Generates a complete response for `prompt` while capturing full 3D telemetry
        for EVERY generated token, plus a clean healthy baseline comparison when a fault is active.
        """
        tok_trace = tokenizer.encode_with_trace(prompt)
        current_ids = list(tok_trace["token_ids"])
        generated_ids: List[int] = []
        token_steps: List[Dict[str, Any]] = []

        for step_i in range(max_new_tokens):
            step_data = self.forward_step_trace(
                current_ids,
                tokenizer=tokenizer,
                temperature=temperature,
                top_k=top_k,
                fault=fault,
            )
            next_id = step_data["next_token_id"]
            step_data["step_index"] = step_i
            token_steps.append(step_data)

            if next_id == tokenizer.eos_id:
                break

            generated_ids.append(next_id)
            current_ids.append(next_id)

        answer_text = tokenizer.decode(generated_ids, skip_special=True).strip()

        # If a fault mode is active, run a fast healthy baseline pass so the user can compare!
        healthy_comparison = None
        if fault is not None and fault.mode != "none":
            h_ids = list(tok_trace["token_ids"])
            h_gen: List[int] = []
            first_step_healthy = self.forward_step_trace(
                h_ids,
                tokenizer=tokenizer,
                temperature=0.05,
                top_k=5,
                fault=None,
            )
            h_next = first_step_healthy["next_token_id"]
            if h_next != tokenizer.eos_id:
                h_gen.append(h_next)
                h_ids.append(h_next)
                for _ in range(max_new_tokens - 1):
                    idx_t = torch.tensor([h_ids[-self.config.block_size:]], dtype=torch.long, device=next(self.parameters()).device)
                    logits, _, _ = self.forward(idx_t)
                    l_last = logits[0, -1].clone()
                    for forbid in (tokenizer.pad_id, tokenizer.bos_id, tokenizer.sep_id, tokenizer.unk_id):
                        l_last[forbid] = float("-inf")
                    nxt = int(torch.argmax(l_last).item())
                    if nxt == tokenizer.eos_id:
                        break
                    h_gen.append(nxt)
                    h_ids.append(nxt)

            healthy_comparison = {
                "healthy_answer": tokenizer.decode(h_gen, skip_special=True).strip(),
                "healthy_first_token": first_step_healthy["sampling"]["chosen_display"],
                "healthy_first_prob": first_step_healthy["sampling"]["chosen_prob"],
                "healthy_layer_thoughts": [
                    lyr["post_moe_lens"][0]["display"] for lyr in first_step_healthy["layers"]
                ],
            }

        return {
            "prompt": prompt,
            "answer": answer_text,
            "tokenization": tok_trace,
            "generated_token_ids": generated_ids,
            "generated_tokens": [tokenizer.token_display(tid) for tid in generated_ids],
            "steps": token_steps,
            "fault": fault.to_dict() if fault else FaultConfig().to_dict(),
            "healthy_comparison": healthy_comparison,
            "model_params": self.count_parameters(),
        }
