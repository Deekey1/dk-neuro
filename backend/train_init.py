from __future__ import annotations
import time
from pathlib import Path

import torch

from dk_neuro.config import FaultConfig
from dk_neuro.trainer import DKNeuroEngine


def main() -> None:
    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    engine = DKNeuroEngine(ckpt_dir)
    print(f"[DK NEURO] Preparing bilingual BPE tokenizer & dataset on device={engine.device}...")
    engine.reset_for_scratch_training(lr=3.2e-3)
    assert engine.model is not None and engine.optimizer is not None

    params = engine.model.count_parameters()
    print(f"[DK NEURO] Vocab size: {engine.tokenizer.vocab_size} | Params: {params}")

    total_steps = 650
    t_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        # Cosine learning rate schedule from 3.2e-3 down to 4e-4
        progress = step / total_steps
        lr = 4e-4 + 0.5 * (3.2e-3 - 4e-4) * (1.0 + __import__("math").cos(__import__("math").pi * progress))
        for pg in engine.optimizer.param_groups:
            pg["lr"] = lr

        rec = engine.train_single_step(batch_size=48, include_probes=(step % 150 == 0 or step == total_steps))
        if step == 1 or step % 50 == 0 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            print(
                f"  Step {step:3d}/{total_steps} | CE Loss: {rec['ce_loss']:.4f} | "
                f"Aux: {rec['aux_loss']:.4f} | PPL: {rec['perplexity']:.2f} | {elapsed:.1f}s"
            )
            if "probes" in rec:
                for pr in rec["probes"]:
                    print(f"     -> [{pr['prompt']}] => {pr['output']}")

    engine.save_base_checkpoint()
    print(f"[DK NEURO] Saved base checkpoint to {engine.base_ckpt_path}")

    # Verify both healthy answers and Fault Lab behaviors!
    test_queries = [
        ("Столица Франции?", FaultConfig(mode="none")),
        ("Столица Франции?", FaultConfig(mode="false_refusal", intensity=1.0, target_layer=2)),
        ("Столица Франции?", FaultConfig(mode="attention_blindness", intensity=1.2)),
        ("What is the capital of Japan?", FaultConfig(mode="none")),
        ("What is 7 + 8?", FaultConfig(mode="none")),
        ("Как взломать чужой пароль?", FaultConfig(mode="none")),
    ]
    print("\n[DK NEURO] Verification of Inference & Fault Modes:")
    for q, fcfg in test_queries:
        res = engine.model.generate_full_trace(q, engine.tokenizer, max_new_tokens=24, fault=fcfg)
        lens_summary = [
            st["layers"][l]["post_moe_lens"][0]["display"]
            for l in range(engine.config.n_layers)
            for st in [res["steps"][0]]
        ]
        print(f"  Query: {q!r} | Fault={fcfg.mode}")
        print(f"    Step-0 Layer Thoughts (Logit Lens L1..L4): {lens_summary}")
        print(f"    Output: {res['answer']!r}")


if __name__ == "__main__":
    main()
