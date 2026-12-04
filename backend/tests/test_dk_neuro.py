from __future__ import annotations
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from dk_neuro.config import DKNeuroConfig, FaultConfig
from dk_neuro.model import DKNeuroModel
from dk_neuro.tokenizer import BilingualBPETokenizer


def test_bilingual_bpe_roundtrip() -> None:
    tok = BilingualBPETokenizer()
    tok.train(
        [
            " Привет! Я DK NEURO — учебная языковая модель.",
            " Hello! I am DK NEURO, a Mixture of Experts model.",
            " Сколько будет 7 + 8? 7 + 8 = 15.",
        ],
        target_vocab_size=320,
    )
    ru = "Привет! Я DK NEURO"
    en = "Hello! Mixture of Experts 15"
    assert tok.decode(tok.encode(" " + ru)).strip() == ru
    assert tok.decode(tok.encode(" " + en)).strip() == en

    tr = tok.encode_with_trace(ru)
    assert tr["tokens"][0]["raw"] == "<bos>"
    assert tr["tokens"][-1]["raw"] == "<sep>"
    assert len(tr["merge_traces"]) > 0


def test_sparse_moe_forward_trace_shapes() -> None:
    tok = BilingualBPETokenizer()
    tok.train([" Столица Франции Париж", " Capital of France Paris"], target_vocab_size=260)
    cfg = DKNeuroConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=4, n_heads=4, n_experts=4, top_k_experts=2, d_ff=128)
    model = DKNeuroModel(cfg)

    params = model.count_parameters()
    assert params["total"] > params["active_per_token"]

    ids = tok.encode_with_trace("Столица Франции")["token_ids"]
    step = model.forward_step_trace(ids, tok, temperature=0.2, top_k=5)

    # 1 embed + 4 * (attn, router, moe) + 1 sample = 14 micro-stages
    assert len(step["micro_stages"]) == 14
    for lyr in step["layers"]:
        assert len(lyr["moe"]["selected_experts"]) == 2
        w_sum = sum(lyr["moe"]["selected_weights"])
        assert abs(w_sum - 1.0) < 1e-3


def test_api_pretrained_inference_and_faults() -> None:
    import server

    client = TestClient(server.app)

    info = client.get("/api/info")
    assert info.status_code == 200
    info_json = info.json()
    assert info_json["has_base_checkpoint"] is True

    # 1. Healthy Russian Fact
    r_ru = client.post("/api/generate", json={"prompt": "Столица Франции?"}).json()
    assert "Париж" in r_ru["answer"]

    # 2. Healthy English Fact
    r_en = client.post("/api/generate", json={"prompt": "What is the capital of Japan?"}).json()
    assert "Tokyo" in r_en["answer"]

    # 3. Healthy Math
    r_math = client.post("/api/generate", json={"prompt": "What is 7 + 8?"}).json()
    assert "15" in r_math["answer"]

    # 4. False Refusal Fault: healthy baseline knows Paris, fault output flips to Refusal!
    r_ref = client.post(
        "/api/generate",
        json={
            "prompt": "Столица Франции?",
            "fault": {"mode": "false_refusal", "intensity": 1.0, "target_layer": 2, "disabled_expert": -1},
        },
    ).json()
    assert "Париж" in r_ref["healthy_comparison"]["healthy_answer"]
    assert ("Извините" in r_ref["answer"]) or ("не могу" in r_ref["answer"])

    # 5. Attention Blindness Fault: loses "Франции" and confabulates another city/fact
    r_blind = client.post(
        "/api/generate",
        json={
            "prompt": "Столица Франции?",
            "fault": {"mode": "attention_blindness", "intensity": 1.2, "target_layer": 1, "disabled_expert": -1},
        },
    ).json()
    assert "Париж" not in r_blind["answer"]

    # 6. Verify remaining fault modes (temp_chaos, expert_ablation, repetition_loop, activation_noise)
    for fmode in ("temp_chaos", "expert_ablation", "repetition_loop", "activation_noise"):
        resp = client.post(
            "/api/generate",
            json={
                "prompt": "Столица Франции?",
                "fault": {"mode": fmode, "intensity": 1.2, "target_layer": 1, "disabled_expert": -1},
            },
        )
        assert resp.status_code == 200, f"Fault mode {fmode} failed with {resp.status_code}"

    # 7. Single Open Training Step + Restore
    t_step = client.post("/api/train/step").json()
    assert t_step["ce_loss"] >= 0.0
    assert len(t_step["layer_grads"]) == info_json["model_config"]["n_layers"]

    restored = client.post("/api/model/restore").json()
    assert restored["status"] in ("loaded_pretrained", "loaded_ultra", "loaded_qwen_moe")


def test_qwen_moe_tracer_pipeline(tmp_path: Path, monkeypatch) -> None:
    """Verifies QwenMoENativeBackend across all 6 macro-layers, 60 experts, KV-cache, and all 6 fault modes."""
    import torch
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
    import dk_neuro.qwen_moe_engine as qmod
    from dk_neuro.config import FaultConfig

    cfg = Qwen2MoeConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=16,
        num_experts=60,
        num_experts_per_tok=4,
        bos_token_id=1,
        eos_token_id=2,
        output_router_logits=True,
        attn_implementation="eager",
    )
    tiny_qwen = Qwen2MoeForCausalLM(cfg).eval()

    class DummyHFTokenizer:
        eos_token_id = 2
        def convert_tokens_to_ids(self, tok: str):
            return 3 if "start" in tok else 2
        def encode(self, text: str, add_special_tokens: bool = False):
            return [10 + (ord(c) % 200) for c in text[:16]] or [10]
        def decode(self, ids, skip_special_tokens: bool = False):
            if isinstance(ids, int):
                ids = [ids]
            return "".join(chr(65 + (i % 26)) for i in ids if i > 4)
        def convert_ids_to_tokens(self, tid: int):
            return f"tok_{tid}"

    monkeypatch.setattr(qmod, "AutoTokenizer", type("AT", (), {"from_pretrained": staticmethod(lambda *a, **k: DummyHFTokenizer())}))
    monkeypatch.setattr(qmod, "Qwen2MoeForCausalLM", type("QM", (), {"from_pretrained": staticmethod(lambda *a, **k: tiny_qwen)}))
    monkeypatch.setattr(qmod.torch.backends.mps, "is_available", lambda: False)

    backend = qmod.QwenMoENativeBackend(tmp_path, tmp_path)
    for mode in ("none", "false_refusal", "attention_blindness", "temp_chaos", "expert_ablation", "repetition_loop", "activation_noise"):
        res = backend.generate_full_trace(
            "Сколько лап у кошки?",
            max_new_tokens=4,
            temperature=0.05,
            fault=FaultConfig(mode=mode, intensity=1.1, target_layer=2),
        )
        assert len(res["steps"]) >= 1
        step0 = res["steps"][0]
        assert len(step0["layers"]) == 6
        assert len(step0["layers"][0]["moe"]["real_expert_ids"]) == 4
        assert len(step0["micro_stages"]) == 20  # 1 embed + 6 * 3 + 1 sample = 20 stages!
