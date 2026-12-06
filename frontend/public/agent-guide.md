# DK NEURO — Инструкция для AI-агентов (Claude, ChatGPT, Antigravity, Cursor, Codex)

> **Public URL:** `https://dkneuro.agentsboard.net` (свободный вход, **без весов моделей** на сервере — все веса хранятся и исполняются строго локально у пользователя).

Этот файл предназначен для внешних LLM и AI-агентов, когда пользователь просит:
1. Подобрать и безопасно подключить локальные веса к `https://dkneuro.agentsboard.net`.
2. Установить необходимые дополнения (`Ollama`, `LM Studio`, `llama.cpp`, `Python`, `Node.js`, `Rust`).
3. Поднять полный локальный мост `DK NEURO Local Bridge` (`http://127.0.0.1:8000`).
4. Автоматизировать работу с API или мульти-агентным циклом «Кодер + Ревьюер».

---

## ⚠️ ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА БЕЗОПАСНОСТИ ДЛЯ АГЕНТА

1. **Сначала проверь железо пользователя!** Никогда не рекомендуй и не скачивай модель вслепую — уточни тип системы (Apple Silicon / NVIDIA / AMD / CPU), объём **VRAM** (или Unified RAM на Mac), системной **RAM** и **свободное место на диске**.
2. **Всегда предупреждай о точном размере скачивания (в ГБ)** и запрашивай явное подтверждение пользователя ДО запуска `ollama pull` / `hf download`.
3. **Не скачивай модель, которая не помещается в память** (считай `Вес .gguf + mmproj + KV-Cache (1–5 ГБ) + запас ОС`).
4. **Не пытайся загружать `.gguf` крупнее ~3.5 ГБ в браузерный WASM-режим (`wllama`)** — вкладка браузера упадёт по Out-Of-Memory. Для моделей ≥ 4 ГБ всегда используй локальный GPU-мост (`Ollama` / `LM Studio` / `llama-server` / `DK NEURO server.py`).

### Команды быстрой диагностики системы

- **macOS (Apple Silicon / Intel):**
  ```bash
  uname -m && sysctl -n machdep.cpu.brand_string && echo "RAM GB: $(( $(sysctl -n hw.memsize) / 1073741824 ))" && df -h ~
  ```
  *Доступный пул Metal GPU ≈ 68% Unified RAM (при ≤16 ГБ), 75% (при 24–48 ГБ), 80% (при 64–128 ГБ).*

- **Linux / Windows (NVIDIA GPU):**
  ```bash
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  df -h ~
  ```

- **Linux (AMD GPU):**
  ```bash
  rocm-smi --showmeminfo vram
  ```

- **Windows PowerShell (RAM + GPU + диск):**
  ```powershell
  Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM
  [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
  Get-PSDrive C | Select-Object Free
  ```

---

## 📊 Таблица совместимости моделей (ориентир по весам Q4_K_M)

| Модель | Размер скачивания | Мин. VRAM / Unified RAM | Режим запуска | Vision (`mmproj`) |
| :--- | ---: | ---: | :--- | :--- |
| `SmolLM2-360M-Instruct` (`Q8_0`) | **0.39 ГБ** | 4 ГБ RAM | Браузер WASM / Локально | Нет |
| `Qwen2.5-0.5B-Instruct` | **0.49 ГБ** | 4 ГБ RAM | Браузер WASM / Локально | Нет |
| `Llama-3.2-1B-Instruct` | **0.81 ГБ** | 4–8 ГБ RAM | Браузер WASM / Локально | Нет |
| `Qwen2.5-Coder-1.5B-Instruct` | **1.12 ГБ** | 8 ГБ RAM | Браузер WASM / Локально | Нет |
| `Qwen2.5-3B-Instruct` | **1.93 ГБ** | 8–16 ГБ RAM | Браузер WASM (граница) / Ollama | Нет |
| `Qwen2.5-Coder-7B-Instruct` | **4.68 ГБ** | 8 ГБ VRAM / 16 ГБ Mac | Только Ollama / LM Studio / Bridge | Нет |
| `Qwen2.5-VL-7B-Instruct` | **6.05 ГБ** *(+1.35 mmproj)* | 12 ГБ VRAM / 16 ГБ Mac | Ollama / LM Studio / Bridge | **Да** |
| `Qwen2.5-Coder-14B-Instruct` | **8.99 ГБ** | 16 ГБ VRAM / 24 ГБ Mac | Ollama / LM Studio / Bridge | Нет |
| `Qwen3-30B-A3B` (MoE, 128 эксп.) | **18.6 ГБ** | 24 ГБ VRAM / 32 ГБ Mac | Ollama / LM Studio / Bridge | Нет |
| `Qwen3.5/Qwen4-35B-A3B` (MoE + VL) | **37.1 ГБ** *(+1.74 mmproj)* | 48 ГБ VRAM / 64–128 ГБ Mac | Local Bridge / llama-server | **Да** |

---

## 🚀 Три способа работы с `https://dkneuro.agentsboard.net`

### Способ A — Быстрое подключение через Ollama (рекомендуется для большинства пользователей)

**Важно:** Чтобы браузер на `https://dkneuro.agentsboard.net` мог обращаться к локальному `http://127.0.0.1:11434`, нужно разрешить CORS через `OLLAMA_ORIGINS`.

- **macOS:**
  ```bash
  brew install ollama
  launchctl setenv OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,http://localhost:*,http://127.0.0.1:*"
  # Перезапустите приложение Ollama или запустите в терминале:
  OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install Ollama.Ollama
  setx OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,*"
  # Закройте Ollama в трее и откройте заново
  ```
- **Linux:**
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve
  ```

Скачайте подходящую модель (после подтверждения размера!):
```bash
ollama pull qwen2.5-coder:7b   # пример: 4.68 ГБ
```

Затем в веб-интерфейсе: **`🔌 Подключить веса` → `⚡ Локальный GPU` → `Ollama (127.0.0.1:11434)` → `Проверить и подключить`**.

*Альтернативы:*
- **LM Studio** (`http://127.0.0.1:1234`): вкладка *Developer → Local Server → Enable CORS → Start Server*.
- **llama.cpp (`llama-server`)** (`http://127.0.0.1:8080`):
  ```bash
  llama-server -m /path/to/model.gguf --port 8080 --host 127.0.0.1 --ctx-size 16384 -ngl 99
  ```

### Способ B — Прямой запуск `.gguf` во вкладке браузера (0 установок, модели ≤ 3.5 ГБ)

1. Откройте `https://dkneuro.agentsboard.net` в Chrome, Edge, Firefox или Safari.
2. Нажмите **`🔌 Подключить веса` → `📂 В браузере (.gguf)`**.
3. Выберите локальный файл `.gguf` (до ~2.2 ГБ комфортно, до ~3.6 ГБ максимум).
4. Файл читается локально через `File.slice()` движком `llama.cpp` (WebAssembly / `wllama`) и **никогда не отправляется в интернет**.

*Ограничения браузерного режима:*
- Нет доступа к Metal / CUDA (генерация идёт на CPU через WASM).
- Внутренние матрицы Attention / активации слоёв аппроксимируются по реальным токенам и `top-k` логитам.
- В песочнице кода без локального моста работают `HTML / Three.js` и `JavaScript` (Python — через опциональный Pyodide, нативный `Rust` требует Local Bridge).

### Способ C — Полный локальный мост `DK NEURO Local Bridge` (`http://127.0.0.1:8000`)

Даёт **100% возможностей**: честные тензоры и `Logit Lens`, Vision `mmproj`, `Лабораторию Поломок`, `Открытое обучение (Backprop)`, нативную песочницу `Python + matplotlib`, `Node.js` и `Rust (rustc -O)`.

Требуемые дополнения:
- **Python 3.11+** + `venv`
- `fastapi`, `uvicorn`, `pydantic`, `torch`, `numpy`, `matplotlib`, `pillow`
- `llama-cpp-python` с GPU-ускорением:
  - Apple Silicon: `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`
  - NVIDIA CUDA: `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python`
  - AMD / Vulkan: `CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python`
- *(Опционально)* **Rust** (`rustup` / `rustc`) для компиляции Rust-программ в песочнице.
- *(Опционально)* **Node.js 20+** для Node-песочницы.

Запуск сервера (при наличии доступа к репозиторию `dk-neuro`):
```bash
uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000
```
Проверка здоровья и заголовков CORS / Private Network Access:
```bash
curl -s http://127.0.0.1:8000/api/health
```
*(Chrome при подключении с HTTPS `https://dkneuro.agentsboard.net` на `http://127.0.0.1:8000` требует заголовок `Access-Control-Allow-Private-Network: true` — он встроен в `backend/server.py`.)*

---

## 🔌 Справочник REST API (`DK NEURO Local Bridge`)

| Метод и путь | Назначение |
| :--- | :--- |
| `GET /api/health` | Проверка доступности моста, версии и активной модели |
| `GET /api/info` | Конфигурация модели, параметры, история `loss`, база знаний `components`/`faults` |
| `POST /api/tokenize` | `{ "prompt": "..." }` → реальные BPE-токены и шаги склейки |
| `POST /api/generate_stream` | NDJSON-стрим (`init` / `step` / `delta` / `done`). Параметры: `prompt`, `system_prompt`, `history`, `images` (data URLs), `max_new_tokens` (до `8192`), `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `compact_trace` (`true` для O(1) быстрого кодинга), `fault` |
| `POST /api/vision/analyze` | `{ "image": "data:image/...;base64,..." }` → разбор на ViT-патчи и saliency |
| `GET /api/models/library` | Список установленных и каталожных моделей + оценка совместимости `fit` |
| `POST /api/model/switch` | `{ "target": "<model_id>" }` — переключение модели в GPU |
| `POST /api/model/unload` | Выгрузка текущей модели из GPU/RAM (Eject) |
| `POST /api/sandbox/session` | `{ "template": "python|web|node|rust" }` — создание изолированной сессии |
| `GET /api/sandbox/{id}/files` | Список файлов в сессии |
| `PUT /api/sandbox/{id}/file` | `{ "path": "...", "content": "..." }` — запись файла |
| `POST /api/sandbox/{id}/run` | NDJSON-стрим выполнения (`stdout`, `stderr`, `artifact`, `done`) |
| `WS /ws/train` | WebSocket живого обучения (Forward + Backprop градиенты) |

---

## 🤖 Протокол XML-инструментов (режим «Код · Песочница» / «Кодер + Ревьюер»)

Если вы подключаете внешнюю LLM (через OpenAI-совместимый API / Ollama / LM Studio) для работы с **3D-орбитой агентов**, модель управляет редактором через компактные XML-теги:

- **Чтение строк файла:**
  `<read_file path="index.html" start_line="1" end_line="120" />`
- **Поиск по файлу:**
  `<search_in_file path="index.html" query="requestAnimationFrame" />`
- **Список файлов сессии:**
  `<list_files />`
- **Создание нового файла (стримится прямо во вкладку редактора):**
  `<create_file path="scene.html">...код...</create_file>`
- **Точечная правка по диапазону строк (или `SEARCH/REPLACE`):**
  `<edit_file path="index.html" start_line="40" end_line="45">...новый код...</edit_file>`
- **Запуск и инспекция превью (DOM/Canvas + скриншот для Vision):**
  `<run_and_inspect />`
- **Вердикт независимого агента-Ревьюера (QA):**
  - `<verdict status="APPROVE">Краткое подтверждение.</verdict>`
  - `<verdict status="REVISE">1) Конкретный баг\n2) Что исправить Кодеру</verdict>`
