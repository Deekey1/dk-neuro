# DK NEURO — Интерактивная 3D-лаборатория LLM (Three.js + PyTorch Metal GPU)

**DK NEURO** — интерактивная 3D-лаборатория механистической интерпретируемости реальных языковых моделей на **Apple Silicon (Metal GPU / MPS)**, **CUDA** и **CPU**. Каждый токен, матрица внимания, роутинг MoE-экспертов, активация SwiGLU, проходы циклического ядра Looped Transformer, Logit Lens и распределение сэмплинга вычисляются в реальном времени в PyTorch и транслируются в Three.js (`WebGLRenderer` + `CSS3DRenderer` + `CSS2DRenderer`).

> **Важно**: веса моделей (`backend/checkpoints/`, `*.safetensors`, `*.pt`) намеренно исключены из Git-репозитория. Все модели скачиваются напрямую из встроенного браузера моделей (**«Модели»** в верхней панели) с Hugging Face или GitHub.

## Ключевые возможности

### 1. Библиотека моделей и загрузчик в стиле LM Studio (Hugging Face + GitHub)
- **Каталог проверенных моделей** (MoE, Looped 3×12, Dense SwiGLU, Reasoning, Code): `Qwen3-30B-A3B`, `Inkling-2-Mini (Looped 3×12)`, `Qwen3-0.6B / 1.7B / 4B / 8B`, `OLMoE-1B-7B`, `DeepSeek-R1-Distill-Qwen`, `Qwen2.5-Coder-7B`, `Phi-4-mini`, `SmolLM2-1.7B`.
- **Живой поиск и инспектор** по **Hugging Face Hub** и **GitHub** (прямые релизы, репозитории и официальные чекпоинты из README) с предварительным чтением `config.json`, размеров файлов и проверкой совместимости с вашей RAM/GPU.
- **Многопоточный HTTP Range загрузчик** (6 потоков на шард, докачка, прогресс-бар в МБ/с и ETA, очередь загрузок, отмена и удаление весов).
- **Универсальный движок `UniversalHFNativeBackend`** + специализированные ускоренные ядра для **Qwen3-MoE** (batched `torch.bmm`) и **Inkling-2-Mini** (декомпрессия `NVFP4/MXFP8 → BF16` + векторизованные `sConv` + 3 прохода `MessageGate`).

### 2. 18 отключаемых 3D-блоков современных механизмов LLM
- **Циклическое ядро (Looped Core 3×12)** с арками рециркуляции, кристаллами `MessageGate #1/#2` и метками `Hybrid SWA 1024 / Global 1M`.
- **RoPE** (фазовые кольца позиционного кодирования `θ=10⁷`), **GQA + QK-Norm** (группировка KV-голов и RMS-нормализация).
- **Causal Attention Mask + Attention Sinks** (живая треугольная теплокарта + колонка стока внимания).
- **Атлас 128 экспертов (8×16) и SwiGLU** (тепловая карта экспертов или кластеров нейронов Dense-моделей + разреженность гейта).
- **Двойные шпили кандидатов на вершине** (до температуры и после фильтров `Temperature / Top-K / Top-P / Min-P / Repetition Penalty`), плоскость среза 3D, мгновенный 60 FPS превью, пресеты `Факты / Баланс / Креатив` и поиск спорных шагов (`⚡ Спорный шаг`).
- **Residual Δh + Direct Logit Attribution (Attention ⇄ MoE)**, **Logit Lens**, **Многоходовая 3D-память KV-Cache**, **Интерактивный System Prompt + RAG-колонна**.
- **Лаборатория поломок (6 режимов)** и **Открытое обучение с нуля в реальном времени**.

## Быстрый старт

### 1. Установка зависимостей

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd frontend
npm install
npm run build
cd ..
```

### 2. Запуск

```bash
./start.sh
```

Откройте в браузере **http://localhost:5173** (или **http://localhost:8000**).
Нажмите **«Модели»** в верхней панели, чтобы скачать проверенную модель с Hugging Face или GitHub (например, `Qwen3-0.6B` на 1.5 ГБ для мгновенного старта, `Qwen3-30B-A3B` или `Inkling-2-Mini`) и подключить её в 3D-лабораторию.
