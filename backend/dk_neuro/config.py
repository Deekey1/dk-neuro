from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any


@dataclass
class DKNeuroConfig:
    """Hyperparameters of the DK NEURO Sparse Mixture-of-Experts Transformer (Profile A)."""
    model_name: str = "DK NEURO v1.0 (Bilingual Sparse MoE)"
    vocab_size: int = 1536
    block_size: int = 128          # Maximum sequence length (context window)
    d_model: int = 128             # Residual stream / embedding dimension
    n_layers: int = 4              # Number of Transformer blocks
    n_heads: int = 4               # Number of Attention heads (d_head = 32)
    n_experts: int = 4             # Number of SwiGLU Experts per MoE layer
    top_k_experts: int = 2         # Active experts per token (Top-2 routing)
    d_ff: int = 256                # Hidden size inside each SwiGLU Expert
    dropout: float = 0.05
    norm_eps: float = 1e-5
    aux_loss_coef: float = 0.02    # Load-balancing auxiliary loss weight

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FaultConfig:
    """
    Real mathematical interventions inside DK NEURO's forward pass
    to demonstrate WHY LLMs hallucinate, loop, lose context, or falsely refuse.
    """
    mode: str = "none"
    # Modes:
    # - "none": Healthy model inference
    # - "temp_chaos": Softmax temperature spike -> high-entropy sampling hallucination
    # - "attention_blindness": Dampens attention to prompt content -> context-loss confabulation
    # - "expert_ablation": Disables/hijacks specialized MoE experts -> factual degradation
    # - "false_refusal": Injects the learned Refusal Vector in mid-layers -> refuses despite knowing
    # - "repetition_loop": Boosts recent-token attention & disables penalty -> autoregressive loop
    # - "activation_noise": Injects Gaussian noise into residual stream -> representation drift

    intensity: float = 1.0          # 0.0 .. 2.0 multiplier for fault severity
    target_layer: int = 1           # Layer index (0..3) primarily targeted by mid-layer faults
    disabled_expert: int = 0        # Which expert (0..3) is knocked out in expert_ablation
    forced_expert: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
