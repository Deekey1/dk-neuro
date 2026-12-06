# Пресс-релиз: DK NEURO v1.0.0 — открытая интерактивная 3D-лаборатория LLM, Vision и AI-агентов

**Открытая веб-версия (вход свободный, без весов на сервере):** https://dkneuro.agentsboard.net  
**Открытый исходный код (MIT License, GitHub):** https://github.com/Deekey1/dk-neuro  
**Спецификация для AI-агентов (Claude, ChatGPT, Antigravity, Cursor, Codex):** https://dkneuro.agentsboard.net/agent-guide.md  
**Автор и лицензия:** Dmitri Kiselev · 2026 · MIT License

---

## Что нового в публичном релизе v1.0.0

- **Открытый исходный код под лицензией MIT:** проект **DK NEURO** опубликован в открытом GitHub-репозитории ([github.com/Deekey1/dk-neuro](https://github.com/Deekey1/dk-neuro)) с полной документацией `README.md`, файлом `LICENSE` (`Copyright © 2026 Dmitri Kiselev`) и портативным запуском для macOS / Windows / Linux.
- **Полная локализация интерфейса (`RU ⇄ EN`):** переведён весь интерфейс приложения — все 4 режима работы, 19 управляемых 3D-слоёв и CSS2D-подписи, `Logit Lens`, 24 карточки базы знаний и 7 описаний сбоев в правом Инспекторе, мастер подключения весов (все 5 вкладок, включая генератор промптов для AI-агентов) и демо-ответы. В верхнее меню добавлен лаконичный переключатель языков **`RU | EN`**.
- **Раздел «О программе» / «About» в верхнем меню:**
  - структурированный обзор всего функционала приложения;
  - **встроенный презентационный ролик (`1:14`, Full HD 1080p)** с макро-анимацией входа на сайт, разбором всех ключевых механизмов LLM, 3D-переходами через оптические боке-партиклы и быстрыми кнопками перехода по главам;
  - полный текст **лицензии MIT** и список open-source зависимостей;
  - **пользовательское соглашение и отказ от ответственности (Terms & Disclaimer)** по работе с локальными весами, аппаратными ограничениями, приватностью и кодом, сгенерированным AI.

---

## Короткий лид (1 абзац для анонса / Telegram / СМИ)

**DK NEURO** — открытая (MIT) интерактивная 3D-лаборатория механистической интерпретируемости LLM, компьютерного зрения (Vision) и мульти-агентной разработки прямо в браузере с полным интерфейсом на **русском и английском языках**. Приложение превращает «чёрный ящик» нейросети в живую трёхмерную сцену на Three.js: видно, как текст распадается на BPE-токены, проходит через слои `Self-Attention` и экспертов `Mixture of Experts (MoE)`, читает изображения через `ViT + mmproj`, а два автономных агента (**Кодер + Ревьюер**) пишут, тестируют и проверяют код. Веб-версия размещена на Cloudflare **без весов моделей** — вход свободный, сразу работает демо-режим (`0 МБ`), а реальные веса подключаются строго локально с диска пользователя.

---

## Ключевые особенности

- **19 управляемых 3D-блоков архитектуры:** `Token Runway`, `RoPE` (фазы позиций), `GQA` и `QK-Norm`, `Causal Mask` и `Attention Sinks`, атлас до 128 экспертов `MoE` и `SwiGLU`, остаточный поток (`Residual Stream`), вклад `Δh (Attention ⇄ MoE)`, стек памяти `KV-Cache`, колонна `RAG` и плоскость отсечения сэмплинга (`Top-K / Top-P / Min-P`).
- **Приватность и ноль весов на сервере («3-в-1»):**
  1. **Демо-режим (0 МБ)** — мгновенный запуск в браузере без скачивания и установки.
  2. **Локальный `.gguf` прямо во вкладке (`wllama` / `llama.cpp` WASM)** — файл читается кусками с диска через `File.slice()` и никогда не отправляется в интернет (для лёгких моделей до ~3.6 ГБ).
  3. **Локальный GPU-мост (`127.0.0.1`)** — прямое подключение к **Ollama**, **LM Studio**, **llama-server** или полному **DK NEURO Local Bridge** для моделей 7B–70B+ на Metal / CUDA / ROCm.
- **Двуязычный интерфейс (`RU | EN`) и встроенная видео-презентация:** мгновенное переключение языка без перезагрузки страницы и просмотр 74-секундного ролика-экскурсии прямо внутри раздела **«О программе / About»**.
- **Умная проверка системы и VRAM до скачивания:** встроенный мастер уточняет ОС, тип GPU, объём VRAM / Unified RAM и свободное место на диске, показывает точный размер скачиваемых весов (включая `mmproj` для Vision) и **предупреждает, если модель не запустится**, чтобы пользователь не тратил трафик и время впустую.
- **Готово к работе с внешними AI-агентами:** встроенный генератор промптов (на RU и EN) и открытый файл `/agent-guide.md` позволяют попросить Claude, ChatGPT, Antigravity или Cursor автоматически проверить железо, установить нужные дополнения и подключить модель.

---

## Основные разделы приложения

1. **Инференс и Токены (`Inference & Tokens`)**  
   Главный 3D-режим в реальном времени. Синхронный чат, живой ввод BPE-токенов, управление параметрами выборки (`Temperature`, `Top-K`, `Top-P`, `Min-P`, `Repetition Penalty`), управление памятью `KV-Cache` (включая наглядную проверку эффекта «амнезии»), подключение `System Prompt` и `RAG`-контекста. **Logit Lens («Рентген токенов»)** показывает, как ответ формируется от первого слоя к последнему, а правый Инспектор выдаёт понятные описания и точные формулы по клику на любой 3D-узел.

2. **3D Vision (`ViT + mmproj`)**  
   Перетащите или вставьте (`Cmd+V` / `Ctrl+V`) любое изображение в чат: оно разбивается на сетку ViT-патчей с тепловой картой значимости (`saliency`, контраст, границы, доминирующие цвета), проходит через 3D-блок проектора `mmproj` и поступает в башню Transformer в виде визуальных токенов.

3. **Код · Песочница + Мульти-агенты (`Кодер + Ревьюер` / `Coder + Reviewer`)**  
   Встроенный редактор с живым стримингом кода прямо во вкладки, точечными правками (`<read_file>`, `<search_in_file>`, `<edit_file>`, `<create_file>`) и авто-тестированием. Поддерживаются **HTML / Three.js** и **JavaScript** прямо в браузере, а через локальный мост — **Python 3 (`numpy`, `matplotlib`, `Pillow`)**, **Node.js** и нативный **Rust (`rustc -O` + `#[cfg(test)]` с визуальным превью SVG/HTML/PPM)**.  
   Кнопка **`◈ 3D-Агент`** открывает живое Split-3D окно над редактором: центральная башня весов общая, по бокам парят две капсулы — **⚡ Кодер** и **👁 Ревьюер** — со своими **изолированными столбиками KV-Cache**, верхней шиной передачи сообщений (`REVISE → правка → APPROVE`), 4 физическими узлами инструментов (`Файлы · Редактор · Песочница · Vision`) и кликабельным таймлайном шагов.

4. **Лаборатория Поломок (`Fault Lab`)**  
   Интерактивный стенд диагностики 6 реальных сбоев LLM: *ложный отказ*, *слепота внимания*, *хаос температуры*, *отключение MoE-эксперта*, *петля повторов* и *шум активаций* — с регулировкой интенсивности, выбором слоя и сравнением сломанного ответа с нормой.

5. **Открытое Обучение (`Open Training`)**  
   Визуализация живого обучения MoE-трансформера на PyTorch (`Forward + Backprop`, доступно с локальным мостом): градиенты по слоям и экспертам, график `CE Loss` / `Perplexity` и эволюция ответов модели от случайного шума к осмысленным фразам.

6. **Хаб подключения весов (`🔌 Подключить веса` / `Connect Weights`)**  
   Пять вкладок: *«Система и VRAM»* (матрица совместимости 10 моделей от `0.39 ГБ` до `37.1 ГБ`), *«.gguf в браузере»*, *«Локальный GPU»* (Ollama / LM Studio / llama-server / Local Bridge), *«Дополнения»* (команды установки под macOS / Windows / Linux) и *«Для AI-агента»* (`/agent-guide.md` + персональный промпт).

7. **О программе (`About`)**  
   Четыре вкладки: полный список функционала, встроенный презентационный видеоролик (`1:14`, 1080p) с навигацией по главам, полный текст лицензии MIT (`Dmitri Kiselev, 2026`) и пользовательское соглашение с отказом от ответственности.

---

## Кому будет полезно

- **Инженерам и исследователям AI** — быстро объяснять и отлаживать `MoE`, `GQA`, `KV-Cache`, сэмплинг, `Vision` и агентные петли.
- **Преподавателям и студентам** — наглядно показывать устройство современных трансформеров вместо сухих схем на слайдах.
- **Разработчикам с локальными LLM** — тестировать свои `.gguf` и Ollama-модели в приватной визуальной среде с автономным ревью кода.

---

## Как попробовать (30 секунд)

1. Откройте **https://dkneuro.agentsboard.net** (регистрация не требуется; выберите язык **`RU | EN`** вверху).
2. Посмотрите 74-секундную презентацию в меню **`О программе` → `Презентация`**, покрутите 3D-башню или запустите **«Код · Песочница» → `◈ 3D-Агент`** в демо-режиме (`0 МБ`).
3. Для работы со своими весами нажмите **`🔌 Подключить веса`**, укажите вашу ОС и объём VRAM и выберите запуск `.gguf` в браузере или подключение к `Ollama` / локальному GPU-мосту.

---

# Press Release (English Summary)

**DK NEURO v1.0.0 — Open-Source Interactive 3D Lab for LLM Interpretability, Vision & Multi-Agent Coding**

- **Live Web App (free access, zero weights on server):** https://dkneuro.agentsboard.net
- **Source Code (MIT License):** https://github.com/Deekey1/dk-neuro
- **AI Agent Spec:** https://dkneuro.agentsboard.net/agent-guide.md
- **Creator:** Dmitri Kiselev (2026)

**DK NEURO** turns the "black box" of modern Large Language Models into a live, interactive **Three.js 3D scene** running directly in your browser. Explore 19 toggleable Transformer blocks — `Token Runway`, `RoPE`, `GQA + QK-Norm`, `Causal Mask`, `Attention Sinks`, up to **128-expert `MoE` atlases**, `SwiGLU`, `Residual Δh` attribution, `KV-Cache` dialogue memory, `RAG` grounding, `Logit Lens`, and `Top-K / Top-P / Min-P` sampling cutoff planes — alongside **3D Vision (`ViT + mmproj`)**, a **6-mode Fault Lab**, **Open Training (`Backprop`)**, and an autonomous **Multi-Agent Code Studio (`Coder + Reviewer`)** with isolated per-agent KV-Cache columns.

### What's New in v1.0.0
- **Open-source public GitHub release** under the **MIT License** (`Copyright © 2026 Dmitri Kiselev`).
- **Complete English & Russian localization (`RU | EN`)** with an instant top-bar language selector covering every view, 3D label, Inspector knowledge card, formula, modal, and AI-agent setup prompt.
- **Built-in `About` dialog** featuring a structured feature list, **embedded 74-second 1080p presentation video** with chapter jump buttons, full **MIT License**, and **User Agreement & Disclaimer of Liability**.
- **Privacy-first "3-in-1" Zero-Weight Architecture:** instant `0 MB` Demo mode, direct in-browser `.gguf` execution via `@wllama/wllama` (`llama.cpp` WASM, `File.slice()`), or local GPU connection (`127.0.0.1`) to **Ollama**, **LM Studio**, **llama-server**, or **DK NEURO Local Bridge** — backed by an upfront **System & VRAM Compatibility Advisor** that warns users before downloading models that won't fit their hardware.
