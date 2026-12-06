# DK NEURO

**Interactive 3D Lab for LLM Mechanistic Interpretability, Vision (`ViT + mmproj`) & Multi-Agent Coding (`Coder + Reviewer`)**

[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](./LICENSE)
[![Live Demo](https://img.shields.io/badge/Live-dkneuro.agentsboard.net-34d399.svg)](https://dkneuro.agentsboard.net)
[![UI Languages](https://img.shields.io/badge/UI-EN%20%7C%20RU-a78bfa.svg)](https://dkneuro.agentsboard.net)
[![Author](https://img.shields.io/badge/Author-Dmitri%20Kiselev%20%C2%B7%202026-f59e0b.svg)](https://github.com/Deekey1/dk-neuro)

> **Live Web App (free open access, zero model weights hosted on server):** [https://dkneuro.agentsboard.net](https://dkneuro.agentsboard.net)  
> **AI Agent Integration Guide:** [https://dkneuro.agentsboard.net/agent-guide.md](https://dkneuro.agentsboard.net/agent-guide.md)  
> **Promo Video (74s, 1080p):** Built right into the app via **About → Promo Video** (and attached to the [v1.0.0 GitHub Release](https://github.com/Deekey1/dk-neuro/releases)).

---

## Overview

**DK NEURO** turns the "black box" of modern Large Language Models into a live, interactive **Three.js 3D architecture** in your browser. Trace the complete journey of every token — from BPE tokenization and `RoPE` phase rings, through `Grouped-Query Attention`, `Mixture of Experts (MoE)` routing, `Logit Lens`, `KV-Cache` dialogue memory, `RAG` grounding, and `Top-K / Top-P / Min-P` sampling planes — all the way to native **Vision (`ViT + mmproj`)** and an autonomous **Multi-Agent Coding Studio (`Coder + Reviewer`)** with isolated per-agent KV-Cache capsules.

The interface is **100% bilingual (`EN | RU`)** with an instant top-bar language switcher and includes a built-in **About** dialog with feature overview, embedded presentation video, MIT license, and Terms & Disclaimer.

---

## Zero-Weight "3-in-1" Privacy Architecture

**No model weights are ever stored in this repository or on the Cloudflare server.** Your local weights and prompts stay on your machine:

| Mode | Download / Setup | Engine | Best For |
| --- | --- | --- | --- |
| **1. Interactive Demo** | **0 MB** (instant) | Client-side trace synthesizer | Exploring all 3D layers, Logit Lens, Fault Lab & Multi-Agent flow in seconds |
| **2. Browser `.gguf` (WASM)** | Local file (`≤ 3.5 GB`) | `@wllama/wllama` (`llama.cpp` WASM via `File.slice()`) | Running lightweight `.gguf` files directly from disk with zero installs — file never leaves your PC |
| **3. Local GPU Server (`127.0.0.1`)** | Native GPU (`7B–70B+`) | **Ollama**, **LM Studio**, **llama-server**, or **DK NEURO Local Bridge** | Full Metal / CUDA / ROCm speed, Vision `mmproj`, honest PyTorch activations, Open Training, Python/Node/Rust sandboxes |

---

## Main Sections

1. **Inference & Tokens (`19 toggleable 3D blocks`)**  
   Synchronous chat with real-time `Token Runway`, `RoPE` phase dials, `GQA` + `QK-Norm`, `Causal Mask` & `Attention Sinks`, up to **128-expert `MoE` atlas (`8×16`) + `SwiGLU`**, `Residual Stream`, `Δh` attribution (`Attention ⇄ MoE`), `KV-Cache` dialogue memory stack (with instant "amnesia" toggle), `System Prompt` & `RAG` column, dual probability spires with `Top-K / Top-P / Min-P / Repetition Penalty` cutoff plane, **`Logit Lens`**, and a clickable **Inspector** with plain-language explanations and formulas.
2. **3D Vision (`ViT + mmproj`)**  
   Drag-and-drop or paste (`Ctrl/Cmd+V`) images into chat. DK NEURO decomposes the image into a live **ViT patch grid** with saliency heatmap (contrast, edges, dominant colors), routes visual tokens through the 3D `mmproj` projector, and feeds them into the Transformer tower.
3. **Code · Sandbox + Multi-Agents (`Coder + Reviewer`)**  
   Live code streaming straight into editor tabs, targeted file edits (`<read_file>`, `<search_in_file>`, `<edit_file>`, `<create_file>`), auto-testing, and auto-fix loops. Supports **HTML / Three.js** & **JavaScript** directly in browser; **Python 3 (`numpy`, `matplotlib`, `Pillow`)**, **Node.js**, and native **Rust (`rustc -O` + `#[cfg(test)]` with SVG/HTML/PPM preview)** via the Local Bridge.  
   Toggle **`◈ 3D-Agent`** for a split 3D orbit view above the editor: shared GPU weight tower in the center, **⚡ Coder** and **👁 Reviewer** capsules with **isolated KV-Cache columns**, top Message Bus handoff orb (`REVISE → fix → APPROVE`), 4 physical tool nodes (`Files · Editor · Sandbox · Vision`), and a clickable step timeline.
4. **Fault Lab**  
   Interactive diagnostics for 6 LLM failure modes: *False Refusal*, *Attention Blindness*, *Temperature Chaos*, *MoE Expert Ablation*, *Repetition Loop*, and *Activation Noise* — with adjustable intensity, target layer, and healthy-vs-broken side-by-side comparison.
5. **Open Training**  
   Live PyTorch MoE Transformer training visualization (`Forward → Loss → Backprop → AdamW`, requires Local Bridge): layer/expert gradient pulses, `CE Loss` / `Perplexity` chart, and probe answers evolving from random noise to coherent text.
6. **Connect Weights Hub (`🔌 Connect Weights`)**  
   5-tab wizard featuring **System & VRAM Advisor** (compatibility matrix for 10 curated models from `0.39 GB` to `37.1 GB` with explicit OOM & download-size warnings), **Browser `.gguf`**, **Local GPU**, OS-tailored **Add-ons**, and **AI Agent** prompt generator for Claude, ChatGPT, Antigravity, Cursor, and Codex.

---

## Hardware & VRAM Compatibility Guide

Always verify free memory and disk space before downloading large models:

| Model Example | Quant | Approx. Download | Browser WASM | Recommended Local GPU / Unified RAM |
| --- | --- | --- | --- | --- |
| `SmolLM2-360M-Instruct` | `Q8_0` | `0.39 GB` | Yes | 4+ GB RAM |
| `Qwen2.5-0.5B-Instruct` | `Q4_K_M` | `0.49 GB` | Yes | 4+ GB RAM |
| `Qwen2.5-Coder-1.5B-Instruct` | `Q4_K_M` | `1.12 GB` | Yes | 6+ GB RAM |
| `Qwen2.5-3B-Instruct` | `Q4_K_M` | `1.93 GB` | Tight (~3.5 GB RAM) | 8+ GB RAM / 4–6 GB VRAM |
| `Qwen2.5-Coder-7B-Instruct` | `Q4_K_M` | `4.68 GB` | No | 8–12 GB VRAM / Mac 16 GB |
| `Qwen2.5-VL-7B (+ mmproj)` | `Q4_K_M` | `6.05 GB` | No | 12 GB VRAM / Mac 16 GB |
| `Qwen2.5-Coder-14B-Instruct` | `Q4_K_M` | `8.99 GB` | No | 16 GB VRAM / Mac 24–32 GB |
| `Qwen3-30B-A3B (MoE · 128 exp.)` | `Q4_K_M` | `18.6 GB` | No | 24+ GB VRAM / Mac 32+ GB |
| `Qwen3.5/Qwen4-35B-A3B + Vision` | `UD-Q4_K_XL` | `37.1 GB` | No | 48 GB VRAM / Mac 64–128 GB |

---

## Quick Start

### Option A — Use the Public Web App (No Install)

1. Open **[https://dkneuro.agentsboard.net](https://dkneuro.agentsboard.net)**.
2. Explore in **Demo Mode (0 MB)** or click **`🔌 Connect Weights`** to:
   - load a local `.gguf` file (`≤ 3.5 GB`) directly in your browser tab, or
   - connect a local **Ollama** instance with CORS enabled:
     ```bash
     # macOS / Linux
     OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,http://localhost:*,http://127.0.0.1:*" ollama serve
     ollama pull qwen2.5-coder:7b
     ```
     ```powershell
     # Windows (PowerShell — restart Ollama afterward)
     setx OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,*"
     ollama pull qwen2.5-coder:7b
     ```

### Option B — Full Local Stack (FastAPI + PyTorch + Local GPU Bridge)

**Prerequisites:** Python `3.11+`, Node.js `18+` (optional `rustc` for native Rust sandbox).

```bash
git clone https://github.com/Deekey1/dk-neuro.git
cd dk-neuro

# 1. Python backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Frontend dependencies & offline vendor sync (Three.js + wllama WASM)
cd frontend
npm install
npm run build
cd ..

# 3. Launch backend (:8000) + Vite dev server (:5173)
./start.sh
```

Or run only the **Local Bridge** for `https://dkneuro.agentsboard.net`:

```bash
.venv/bin/uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000
```

> `backend/server.py` already sends CORS and `Access-Control-Allow-Private-Network: true` headers so the public HTTPS site can connect cleanly to `http://127.0.0.1:8000`.

### Option C — Deploy Frontend to Cloudflare Workers (Static Assets)

```bash
cd frontend
npm install
npm run build
npx wrangler deploy --config ./wrangler.jsonc
```

All static assets (including `/vendor/three`, `/vendor/wllama/wllama.wasm`, and `/media/dk_neuro_promo.mp4`) stay under Cloudflare Workers' 25 MiB per-file limit, with `COOP: same-origin` / `COEP: credentialless` headers configured in [`frontend/public/_headers`](./frontend/public/_headers).

---

## Working with External AI Agents

Point **Claude**, **ChatGPT**, **Antigravity**, **Cursor**, or **Codex** to [`frontend/public/agent-guide.md`](./frontend/public/agent-guide.md) (live at `https://dkneuro.agentsboard.net/agent-guide.md`), or use **Connect Weights → AI Agent** inside the app to copy a hardware-aware setup prompt.

---

## Project Structure

```text
dk-neuro/
├── backend/                  # FastAPI Local Bridge, PyTorch/GGUF backends, multi-lang sandbox
│   ├── dk_neuro/             # Core model backends (Qwen MoE, Looped Core, GGUF, HF Native, Vision)
│   ├── server.py             # REST + NDJSON stream + WebSocket training API (PNA/CORS enabled)
│   └── requirements.txt
├── frontend/                 # Three.js + TypeScript + Vite web application
│   ├── public/
│   │   ├── _headers          # COOP/COEP, vendor CORS, and media cache headers
│   │   ├── agent-guide.md    # Machine-readable guide for external AI agents
│   │   └── media/            # Web-optimized 1080p promo video for About modal
│   ├── scripts/              # sync-vendor.mjs (Three.js & @wllama/wllama offline sync)
│   ├── src/
│   │   ├── data/             # Fallback knowledge base (24 components + 7 faults)
│   │   ├── i18n/             # Complete RU <-> EN translation engine & EN knowledge cards
│   │   ├── runtime/          # RuntimeManager (3-in-1), HardwareAdvisor, TraceSynth
│   │   ├── scene/            # Three.js 3D tower, AgentOrbit3D, VisionStage3D, TokenRunway
│   │   └── ui/               # AppUI, CodeStudioPanel, ConnectModal, AboutModal, ModelBrowserModal
│   └── wrangler.jsonc        # Cloudflare Workers Static Assets configuration
├── promo/
│   └── PRESS_RELEASE.md      # Bilingual press release (RU + EN)
├── start.sh                  # Portable local dev launcher
├── LICENSE                   # MIT License (Copyright 2026 Dmitri Kiselev)
└── README.md
```

---

## User Agreement & Disclaimer

DK NEURO is an educational, research, and developer visualization tool provided **"AS IS"**, without warranty of any kind. Users are solely responsible for:

- verifying third-party model licenses and regulatory compliance before downloading or using external weights;
- validating their own hardware limits (VRAM, RAM, disk space, thermals) before loading large models;
- reviewing and testing any AI-generated text, advice, or code before executing it in sensitive or production environments.

Full Terms & Disclaimer are available in-app under **About → Terms & Disclaimer** (`О программе → Соглашение`).

---

## License & Author

Created by **Dmitri Kiselev** (2026).  
Released under the **[MIT License](./LICENSE)**.

Third-party open-source technologies used include `Three.js` (MIT), `@wllama/wllama` / `llama.cpp` (MIT), `FastAPI` (MIT), `PyTorch` (BSD-3-Clause), and `Vite` (MIT).

---

## Кратко на русском

**DK NEURO** — открытая интерактивная 3D-лаборатория механистической интерпретируемости LLM, компьютерного зрения (`ViT + mmproj`) и мульти-агентного кодинга (**Кодер + Ревьюер**).

- **Открытый сайт (без весов на сервере):** [https://dkneuro.agentsboard.net](https://dkneuro.agentsboard.net)
- **Языки интерфейса:** полный перевод **RU ⇄ EN** (переключатель в верхнем меню).
- **Раздел «О программе» (`About`):** описание функционала, встроенный презентационный видеоролик (`1:14`, 1080p), текст лицензии MIT и пользовательское соглашение с отказом от ответственности.
- **Режимы «3-в-1»:** мгновенный демо-режим (`0 МБ`), запуск локальных `.gguf` прямо в браузере (`wllama` WASM), либо подключение к локальному GPU (`Ollama`, `LM Studio`, `llama-server`, `DK NEURO Local Bridge`).
- **Лицензия:** MIT · **Автор:** Dmitri Kiselev, 2026.
