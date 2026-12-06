import { getLang, isEn, onLangChange, setLang, tr } from '../i18n/i18n';
import { SITE_PUBLIC_URL } from '../runtime/hardwareAdvisor';

export type AboutTab = 'features' | 'video' | 'license' | 'terms';

export const APP_VERSION = 'v1.0.0';
export const APP_AUTHOR = 'Dmitri Kiselev';
export const APP_YEAR = '2026';
export const GITHUB_REPO_URL = 'https://github.com/Deekey1/dk-neuro';
export const PROMO_VIDEO_URL = '/media/dk_neuro_promo.mp4';

interface VideoChapter {
  sec: number;
  timeLabel: string;
  ru: string;
  en: string;
}

const VIDEO_CHAPTERS: VideoChapter[] = [
  { sec: 0, timeLabel: '0:00', ru: 'Вход на сайт', en: 'Browser Intro' },
  { sec: 9.6, timeLabel: '0:10', ru: 'Обзор 3D-башни', en: '3D Overview' },
  { sec: 16.0, timeLabel: '0:16', ru: '01 · Путь токена и Logit Lens', en: '01 · Token Path & Logit Lens' },
  { sec: 26.2, timeLabel: '0:26', ru: '02 · KV-Cache и сэмплинг', en: '02 · KV-Cache & Sampling' },
  { sec: 33.0, timeLabel: '0:33', ru: '03 · 3D Vision (ViT)', en: '03 · 3D Vision (ViT)' },
  { sec: 39.6, timeLabel: '0:40', ru: '04 · Мульти-агенты в коде', en: '04 · Multi-Agent Coding' },
  { sec: 52.9, timeLabel: '0:53', ru: '05 · Поломки и обучение', en: '05 · Fault Lab & Training' },
  { sec: 60.4, timeLabel: '1:00', ru: '06 · VRAM, WASM и приватность', en: '06 · VRAM, WASM & Privacy' },
];

const MIT_LICENSE_TEXT = `MIT License

Copyright (c) ${APP_YEAR} ${APP_AUTHOR}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;

export class AboutModal {
  private overlayEl: HTMLDivElement;
  private isOpen = false;
  private tab: AboutTab = 'features';
  private copyToast = '';
  private copyToastTimer: number | null = null;

  constructor() {
    this.overlayEl = document.createElement('div');
    this.overlayEl.className = 'cm-overlay ab-overlay';
    this.overlayEl.id = 'about-modal-overlay';
    this.overlayEl.setAttribute('aria-hidden', 'true');
    // AboutModal renders native idiomatic RU and EN directly
    this.overlayEl.setAttribute('data-no-i18n', 'true');
    document.body.appendChild(this.overlayEl);

    this.overlayEl.addEventListener('click', (e) => {
      if (e.target === this.overlayEl) this.close();
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isOpen) {
        this.close();
      }
    });

    onLangChange(() => {
      if (this.isOpen) {
        const video = this.overlayEl.querySelector<HTMLVideoElement>('#ab-promo-video');
        const savedTime = video ? video.currentTime : 0;
        const wasPlaying = video ? !video.paused : false;
        this.render();
        if (this.tab === 'video' && savedTime > 0) {
          const v2 = this.overlayEl.querySelector<HTMLVideoElement>('#ab-promo-video');
          if (v2) {
            v2.currentTime = savedTime;
            if (wasPlaying) void v2.play().catch(() => {});
          }
        }
      }
    });
  }

  public open(initialTab: AboutTab = 'features'): void {
    this.tab = initialTab;
    this.isOpen = true;
    this.overlayEl.classList.add('open');
    this.overlayEl.setAttribute('aria-hidden', 'false');
    this.render();
  }

  public close(): void {
    this.pauseVideo();
    this.isOpen = false;
    this.overlayEl.classList.remove('open');
    this.overlayEl.setAttribute('aria-hidden', 'true');
  }

  private pauseVideo(): void {
    const vid = this.overlayEl.querySelector<HTMLVideoElement>('#ab-promo-video');
    if (vid && !vid.paused) {
      vid.pause();
    }
  }

  private esc(s: string): string {
    return s
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private async copyText(text: string, msg: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    this.copyToast = msg;
    if (this.copyToastTimer !== null) window.clearTimeout(this.copyToastTimer);
    this.copyToastTimer = window.setTimeout(() => {
      this.copyToast = '';
      const el = this.overlayEl.querySelector('#ab-toast');
      if (el) el.textContent = '';
    }, 2600);
    const el = this.overlayEl.querySelector('#ab-toast');
    if (el) el.textContent = msg;
  }

  private renderFeaturesTab(): string {
    const en = isEn();
    const cards = en
      ? [
          {
            icon: '🧠',
            title: '19 Toggleable 3D LLM Blocks',
            accent: '#38bdf8',
            body: 'Live Token Runway, RoPE phase dials (θ=10⁷), GQA & QK-Norm, Causal Mask & Attention Sinks, up to 128-expert MoE atlas (8×16) + SwiGLU sparsity, Residual Stream, Δh attribution (Attention ⇄ MoE), Looped Core (3×12), RAG column, and 3D sampling cutoff plane.',
          },
          {
            icon: '🔬',
            title: 'Logit Lens & KV-Cache Memory',
            accent: '#34d399',
            body: 'Inspect how the next token emerges layer by layer with intermediate Logit Lens heatmaps. Track multi-turn KV-Cache capsules in GPU memory with live recall beams and an instant "Amnesia" toggle, plus Temperature / Top-K / Top-P / Min-P / Repetition Penalty sliders.',
          },
          {
            icon: '👁',
            title: '3D Vision Stage (ViT + mmproj)',
            accent: '#a78bfa',
            body: 'Drag-and-drop or paste (Ctrl/Cmd+V) any image into chat. Decomposes the frame into a 3D ViT patch grid with saliency heatmap (contrast, edges, color palette), routes tokens through the mmproj projector, and injects them alongside text tokens.',
          },
          {
            icon: '⚡',
            title: 'Code · Sandbox + Multi-Agents',
            accent: '#fbbf24',
            body: 'Live code streaming directly into editor tabs, targeted file edits (read_file, search_in_file, edit_file, create_file), and auto-test loops. HTML / Three.js & JS run right in browser; Python 3, Node.js & native Rust (rustc -O + #[test]) via Local Bridge. Split 3D orbit (Coder + Reviewer) with isolated KV-Cache columns and Message Bus.',
          },
          {
            icon: '🧪',
            title: 'Fault Lab & Open Training',
            accent: '#fb7185',
            body: 'Simulate 6 classic LLM failures (False Refusal, Attention Blindness, Temperature Chaos, MoE Expert Ablation, Repetition Loop, Activation Noise) with healthy-vs-broken comparison. Visualize live PyTorch Forward + Backprop gradient pulses and CE Loss curves via Local Bridge.',
          },
          {
            icon: '🔌',
            title: 'Zero-Weight "3-in-1" Hub & AI Agent Spec',
            accent: '#2dd4bf',
            body: 'Zero model weights hosted on server. Instant 0 MB Demo, direct browser .gguf execution via @wllama/wllama WASM (File.slice), or local 127.0.0.1 GPU connection to Ollama, LM Studio, llama-server, or Local Bridge — with upfront VRAM advisor & /agent-guide.md.',
          },
        ]
      : [
          {
            icon: '🧠',
            title: '19 управляемых 3D-блоков LLM',
            accent: '#38bdf8',
            body: 'Дорожка BPE-токенов, фазовые кольца RoPE (θ=10⁷), GQA и QK-Norm, Causal Mask и Attention Sinks, атлас до 128 экспертов MoE (8×16) + SwiGLU, остаточный поток, вклад Δh (Attention ⇄ MoE), циклическое ядро (3×12), колонна RAG и 3D-плоскость среза сэмплинга.',
          },
          {
            icon: '🔬',
            title: 'Logit Lens и память KV-Cache',
            accent: '#34d399',
            body: '«Рентген токенов» показывает, как ответ формируется от первого слоя к последнему. Стек капсул KV-Cache отображает многоходовую память в GPU с лучами вспоминания и проверкой «амнезии», плюс живые ползунки Temperature / Top-K / Top-P / Min-P / Repetition Penalty.',
          },
          {
            icon: '👁',
            title: '3D Vision (ViT + mmproj)',
            accent: '#a78bfa',
            body: 'Перетащите или вставьте (Cmd+V / Ctrl+V) любое изображение в чат: кадр разбивается на 3D-сетку ViT-патчей с тепловой картой значимости (контраст, границы, палитра), проходит через проектор mmproj и поступает в башню Transformer.',
          },
          {
            icon: '⚡',
            title: 'Код · Песочница + Мульти-агенты',
            accent: '#fbbf24',
            body: 'Живой стриминг кода сразу во вкладки редактора, точечные правки (read_file, search_in_file, edit_file, create_file) и авто-тесты. HTML / Three.js и JS работают прямо в браузере; Python 3, Node.js и нативный Rust (rustc -O + #[test]) — через Local Bridge. Split-3D орбита «Кодер + Ревьюер» с изолированными KV-Cache.',
          },
          {
            icon: '🧪',
            title: 'Лаборатория Поломок и Обучение',
            accent: '#fb7185',
            body: 'Диагностика 6 реальных сбоев LLM (ложный отказ, слепота внимания, хаос температуры, отключение MoE-эксперта, петля повторов, шум активаций) со сравнением с нормой. Живое обучение PyTorch (Forward + Backprop) с градиентами и графиком CE Loss через Local Bridge.',
          },
          {
            icon: '🔌',
            title: 'Приватный хаб «3-в-1» и /agent-guide.md',
            accent: '#2dd4bf',
            body: 'На сервере нет весов моделей. Мгновенное демо (0 МБ), запуск локальных .gguf прямо в браузере (@wllama/wllama WASM, File.slice), или подключение к 127.0.0.1 (Ollama, LM Studio, llama-server, Local Bridge) с предварительной проверкой VRAM и промптом для AI-агента.',
          },
        ];

    return `
      <div class="ab-hero">
        <div class="ab-hero-left">
          <div class="ab-hero-kicker">${tr('ИНТЕРАКТИВНАЯ 3D-ЛАБОРАТОРИЯ LLM · OPEN SOURCE', 'INTERACTIVE 3D LLM LAB · OPEN SOURCE')}</div>
          <h2 class="ab-hero-title">DK NEURO <span class="ab-ver-pill">${APP_VERSION}</span></h2>
          <p class="ab-hero-desc">
            ${tr(
              'Создано, чтобы наглядно показать изнутри, как работают современные большие языковые модели, компьютерное зрение и автономные AI-агенты — от ввода промпта до финального токена, с полной приватностью локальных весов.',
              'Built to reveal from the inside how modern Large Language Models, Vision encoders, and autonomous AI agents actually work — from raw prompt to final token, keeping all model weights strictly local.',
            )}
          </p>
          <div class="ab-meta-strip">
            <span><strong>${tr('Автор', 'Creator')}:</strong> ${APP_AUTHOR}</span>
            <span><strong>${tr('Год', 'Year')}:</strong> ${APP_YEAR}</span>
            <span><strong>${tr('Лицензия', 'License')}:</strong> MIT</span>
            <span><strong>${tr('Языки UI', 'UI Languages')}:</strong> EN / RU</span>
          </div>
        </div>
        <div class="ab-hero-actions">
          <button type="button" class="cm-btn primary ab-watch-btn" data-ab-jump="video">
            ▶ ${tr('Смотреть презентацию (1:14)', 'Watch Promo Video (1:14)')}
          </button>
          <a class="cm-btn ghost" href="${GITHUB_REPO_URL}" target="_blank" rel="noopener">
            GitHub · Deekey1/dk-neuro ↗
          </a>
          <a class="cm-btn ghost" href="/agent-guide.md" target="_blank" rel="noopener">
            /agent-guide.md ↗
          </a>
        </div>
      </div>

      <div class="ab-modes-bar">
        <div class="ab-mode-chip">
          <span class="ab-mode-dot" style="background:#fbbf24;"></span>
          <strong>${tr('1. Демо (0 МБ)', '1. Demo (0 MB)')}</strong>
          <span>${tr('Мгновенный старт в браузере', 'Instant zero-install tour')}</span>
        </div>
        <div class="ab-mode-chip">
          <span class="ab-mode-dot" style="background:#38bdf8;"></span>
          <strong>${tr('2. Browser .gguf', '2. Browser .gguf')}</strong>
          <span>${tr('WASM llama.cpp ≤ 3.5 ГБ с диска', 'WASM llama.cpp ≤ 3.5 GB local')}</span>
        </div>
        <div class="ab-mode-chip">
          <span class="ab-mode-dot" style="background:#34d399;"></span>
          <strong>${tr('3. Local GPU (127.0.0.1)', '3. Local GPU (127.0.0.1)')}</strong>
          <span>Ollama · LM Studio · Local Bridge</span>
        </div>
      </div>

      <div class="ab-feature-grid">
        ${cards
          .map(
            (c) => `
          <div class="ab-feature-card" style="--ab-accent:${c.accent};">
            <div class="ab-fc-head">
              <span class="ab-fc-icon">${c.icon}</span>
              <span class="ab-fc-title">${this.esc(c.title)}</span>
            </div>
            <p class="ab-fc-body">${this.esc(c.body)}</p>
          </div>`,
          )
          .join('')}
      </div>
    `;
  }

  private renderVideoTab(): string {
    const en = isEn();
    return `
      <div class="ab-video-lead">
        <div>
          <strong>🎬 ${tr('Официальный видео-тур DK NEURO (1:14 · Full HD 1080p)', 'Official DK NEURO Presentation Reel (1:14 · Full HD 1080p)')}</strong>
          <p>
            ${tr(
              'Обзор всех ключевых разделов приложения: вход на сайт, 3D-башня архитектуры, путь токена и Logit Lens, KV-Cache, 3D Vision, мульти-агентный кодинг (Кодер + Ревьюер), Fault Lab и проверка VRAM.',
              'Guided showcase of every core workflow: browser entry, 3D architecture tower, token path & Logit Lens, KV-Cache, 3D Vision, multi-agent coding (Coder + Reviewer), Fault Lab, and VRAM advisor.',
            )}
          </p>
        </div>
        <a class="cm-btn sm ghost" href="${PROMO_VIDEO_URL}" download="dk_neuro_promo.mp4">
          ⬇ ${tr('Скачать MP4 (16 МБ)', 'Download MP4 (16 MB)')}
        </a>
      </div>

      <div class="ab-video-frame">
        <video
          id="ab-promo-video"
          controls
          playsinline
          preload="metadata"
          src="${PROMO_VIDEO_URL}"
        ></video>
      </div>

      <div class="ab-chapters-head">
        <span>${tr('Быстрый переход по главам:', 'Jump to chapter:')}</span>
        <span class="ab-video-note">${tr('Титры в ролике на русском · 1920×1080 · 30 FPS · звук AAC', '1920×1080 · 30 FPS · stereo audio · Russian on-screen captions')}</span>
      </div>
      <div class="ab-chapters-grid" id="ab-chapters-grid">
        ${VIDEO_CHAPTERS.map(
          (ch, idx) => `
          <button type="button" class="ab-chap-btn ${idx === 0 ? 'active' : ''}" data-seek-sec="${ch.sec}">
            <span class="ab-chap-time">${ch.timeLabel}</span>
            <span class="ab-chap-name">${this.esc(en ? ch.en : ch.ru)}</span>
          </button>`,
        ).join('')}
      </div>
      <div class="ab-video-foot">
        ${tr(
          'Мастер-версия ролика высокого битрейта (46 МБ) также доступна в разделе',
          'High-bitrate master video (46 MB) is also attached to',
        )}
        <a href="${GITHUB_REPO_URL}/releases" target="_blank" rel="noopener">GitHub Releases (${APP_VERSION}) ↗</a>.
      </div>
    `;
  }

  private renderLicenseTab(): string {
    return `
      <div class="ab-lic-summary">
        <div class="ab-lic-badges">
          <span class="cm-fit-pill optimal">✓ ${tr('Коммерческое использование', 'Commercial use')}</span>
          <span class="cm-fit-pill optimal">✓ ${tr('Модификация', 'Modification')}</span>
          <span class="cm-fit-pill optimal">✓ ${tr('Распространение', 'Distribution')}</span>
          <span class="cm-fit-pill optimal">✓ ${tr('Частное использование', 'Private use')}</span>
          <span class="cm-fit-pill tight">⚠ ${tr('Без гарантий', 'No warranty')}</span>
          <span class="cm-fit-pill tight">⚠ ${tr('Без ответственности автора', 'No liability')}</span>
        </div>
        <button type="button" class="cm-btn sm ghost" id="ab-copy-license">
          📋 ${tr('Копировать MIT', 'Copy MIT')}
        </button>
      </div>

      <div class="ab-lic-meta">
        <span>${tr('Правообладатель', 'Copyright Holder')}: <strong>${APP_AUTHOR}</strong></span>
        <span>${tr('Год создания', 'Year')}: <strong>${APP_YEAR}</strong></span>
        <span>${tr('Репозиторий', 'Repository')}: <a href="${GITHUB_REPO_URL}/blob/main/LICENSE" target="_blank" rel="noopener">LICENSE (MIT) ↗</a></span>
      </div>

      <pre class="ab-lic-pre">${this.esc(MIT_LICENSE_TEXT)}</pre>

      <div class="ab-section-title">${tr('Сторонние открытые компоненты (Third-Party Attributions)', 'Third-Party Open-Source Components')}</div>
      <div class="ab-tp-grid">
        <div class="ab-tp-item"><strong>Three.js</strong><span>MIT License · WebGL / CSS2D 3D Engine</span></div>
        <div class="ab-tp-item"><strong>@wllama/wllama &amp; llama.cpp</strong><span>MIT License · In-browser WASM GGUF runtime</span></div>
        <div class="ab-tp-item"><strong>Vite &amp; TypeScript</strong><span>MIT / Apache-2.0 · Frontend build toolchain</span></div>
        <div class="ab-tp-item"><strong>FastAPI &amp; Uvicorn</strong><span>MIT / BSD-3 · Optional Local Bridge server</span></div>
        <div class="ab-tp-item"><strong>PyTorch</strong><span>BSD-3-Clause · Local GPU activations &amp; Open Training</span></div>
        <div class="ab-tp-item"><strong>Cloudflare Workers</strong><span>Static Assets hosting (zero weights stored)</span></div>
      </div>
    `;
  }

  private renderTermsTab(): string {
    const en = isEn();
    const sections = en
      ? [
          {
            n: '1',
            title: 'Purpose & Acceptance ("AS IS")',
            body: `DK NEURO (available at ${SITE_PUBLIC_URL} and ${GITHUB_REPO_URL}) is an independent educational, research, and visualization software tool created by ${APP_AUTHOR} (${APP_YEAR}). By accessing the web app or running the source code, you accept these Terms. The software is provided strictly "AS IS" and "AS AVAILABLE", without express or implied warranties of accuracy, completeness, merchantability, fitness for a particular purpose, or uninterrupted availability.`,
          },
          {
            n: '2',
            title: 'Disclaimer of Liability',
            body: `To the fullest extent permitted by applicable law, ${APP_AUTHOR} and any contributors shall NOT be liable for any direct, indirect, incidental, special, consequential, or exemplary damages — including loss of data, hardware instability, memory crashes (OOM), network traffic costs, security incidents, downtime, or business losses — arising out of or related to the use or inability to use DK NEURO, any downloaded third-party model weights, or any code/output generated by language models.`,
          },
          {
            n: '3',
            title: 'Third-Party Model Weights & Licensing',
            body: 'DK NEURO does NOT host, distribute, or monetize any AI model weights on its servers or in its Git repository. Any .gguf, safetensors, Ollama, or mmproj weights you download or load locally remain the property of their respective authors (e.g., Qwen, Meta, HuggingFaceTB, DeepSeek, etc.). You are solely responsible for reading and complying with each third-party model\'s license, acceptable-use policy, and local laws.',
          },
          {
            n: '4',
            title: 'Hardware, Memory (VRAM / RAM) & Bandwidth Responsibility',
            body: 'Modern LLM weights range from ~0.4 GB to 40+ GB. The built-in System & VRAM Advisor provides approximate guidance only. You are solely responsible for verifying free RAM, GPU VRAM, disk space, cooling, and network data limits before downloading or loading weights. Loading oversized .gguf files inside a browser tab (WASM) may freeze or crash the tab due to browser memory caps.',
          },
          {
            n: '5',
            title: 'AI Outputs & Code Execution Safety',
            body: 'Large Language Models can hallucinate, produce biased or inaccurate statements, and write defective or insecure code. Never rely on LLM outputs as medical, legal, financial, or safety-critical advice. Always review, test, and audit generated code before running it outside an isolated sandbox or deploying it to production. When running DK NEURO Local Bridge (127.0.0.1), never expose the local port directly to the public internet without authentication.',
          },
          {
            n: '6',
            title: 'Privacy & Zero Server Storage',
            body: 'The public web edition runs 100% client-side in your browser as static files. Your prompts, uploaded images, local .gguf files (read via File.slice), source code, and localhost endpoints are NEVER uploaded to or stored on DK NEURO\'s server. Only lightweight UI settings (selected language, hardware profile, connection URL, and optional user-entered API key) are saved locally in your browser\'s localStorage, which you can clear at any time.',
          },
          {
            n: '7',
            title: '3D Visualization & Telemetry Honesty',
            body: 'Exact internal Attention matrices, MoE router logits, SwiGLU sparsity, tensor Fault Lab interventions, and live Backprop gradients require a connected DK NEURO Local Bridge running native PyTorch/GGUF backends. In Browser WASM and OpenAI-compatible modes (Ollama / LM Studio), generated tokens (and logprobs where exposed) are real while inner hidden-layer flows are approximated for visual clarity. In 0 MB Demo mode, replies and traces are synthetic.',
          },
        ]
      : [
          {
            n: '1',
            title: 'Назначение и принятие условий («КАК ЕСТЬ»)',
            body: `DK NEURO (доступно по адресу ${SITE_PUBLIC_URL} и в репозитории ${GITHUB_REPO_URL}) — независимое образовательное, исследовательское и визуализационное ПО, созданное ${APP_AUTHOR} (${APP_YEAR}). Используя веб-версию или исходный код, вы принимаете настоящее Соглашение. Программа предоставляется исключительно на условиях «КАК ЕСТЬ» (AS IS), без каких-либо явных или подразумеваемых гарантий точности, полноты, пригодности для конкретной цели или бесперебойной работы.`,
          },
          {
            n: '2',
            title: 'Отказ от ответственности (Disclaimer)',
            body: `В максимальной степени, допускаемой применимым законодательством, ${APP_AUTHOR} и контрибьюторы НЕ несут ответственности за любые прямые, косвенные, случайные, штрафные или последующие убытки — включая потерю данных, зависание или сбой ОС/браузера (OOM), расход интернет-трафика, износ оборудования, инциденты безопасности или упущенную выгоду, — возникшие в результате использования или невозможности использования DK NEURO, сторонних весов моделей либо сгенерированного текста и кода.`,
          },
          {
            n: '3',
            title: 'Сторонние веса моделей и их лицензии',
            body: 'DK NEURO НЕ хранит, НЕ распространяет и НЕ размещает на сервере или в Git-репозитории веса нейросетей. Все файлы .gguf, safetensors, модели Ollama и проекторы mmproj, которые вы загружаете и подключаете локально, принадлежат их правообладателям (Qwen, Meta, HuggingFaceTB, DeepSeek и др.). Вы самостоятельно обязаны ознакомиться и соблюдать лицензии и ограничения соответствующих моделей.',
          },
          {
            n: '4',
            title: 'Ответственность за оборудование, VRAM и трафик',
            body: 'Размер весов LLM может составлять от ~0.4 ГБ до 40+ ГБ. Встроенный советник «Система и VRAM» носит ориентировочный справочный характер. Перед скачиванием и запуском моделей пользователь самостоятельно проверяет доступную RAM, видеопамять VRAM, свободное место на диске, охлаждение и лимиты трафика. Попытка открыть слишком крупный .gguf во вкладке браузера (WASM) может привести к её аварийному закрытию из-за лимитов памяти браузера.',
          },
          {
            n: '5',
            title: 'Безопасность ответов AI и запускаемого кода',
            body: 'Языковые модели склонны к галлюцинациям, фактическим ошибкам и генерации небезопасного или неработоспособного кода. Не используйте ответы LLM как медицинские, юридические, финансовые или критически важные рекомендации. Обязательно проверяйте и тестируйте любой сгенерированный код перед запуском вне изолированной песочницы. При запуске DK NEURO Local Bridge (127.0.0.1) не публикуйте локальный порт в открытый интернет без аутентификации.',
          },
          {
            n: '6',
            title: 'Приватность и отсутствие хранения данных на сервере',
            body: 'Публичная веб-версия состоит исключительно из статических файлов и исполняется на стороне вашего браузера. Ваши промпты, изображения, локальные .gguf-файлы (читаются через File.slice), исходный код и локальные запросы НИКОГДА не отправляются и не сохраняются на сервере DK NEURO. Только технические настройки интерфейса (язык, профиль VRAM, адрес локального сервера и опционально введённый вами API-ключ) хранятся локально в localStorage вашего браузера.',
          },
          {
            n: '7',
            title: 'Прозрачность 3D-телеметрии',
            body: 'Реальные внутренние матрицы Attention, логиты маршрутизатора MoE, разреженность SwiGLU, вмешательство в тензоры (Fault Lab) и живые градиенты Backprop доступны при подключении локального сервера DK NEURO Local Bridge. В режимах Browser WASM и OpenAI-совместимого API (Ollama / LM Studio) сами токены (и logprobs, где поддерживается) реальные, а внутренние слои аппроксимируются. В демо-режиме (0 МБ) ответы и трассы синтетические.',
          },
        ];

    return `
      <div class="ab-terms-banner">
        <strong>⚖️ ${tr('Пользовательское соглашение и отказ от ответственности', 'User Agreement & Disclaimer of Liability')}</strong>
        <span>${tr(`Редакция: ${APP_YEAR} · Версия ${APP_VERSION} · Применимо совместно с лицензией MIT`, `Effective: ${APP_YEAR} · Version ${APP_VERSION} · Applies alongside the MIT License`)}</span>
      </div>
      <div class="ab-terms-list">
        ${sections
          .map(
            (s) => `
          <section class="ab-terms-sec">
            <h4><span class="ab-terms-num">${s.n}</span>${this.esc(s.title)}</h4>
            <p>${this.esc(s.body)}</p>
          </section>`,
          )
          .join('')}
      </div>
    `;
  }

  private render(): void {
    const lang = getLang();
    const tabs: Array<{ id: AboutTab; label: string; tag?: string }> = [
      { id: 'features', label: tr('✨ Функционал', '✨ Features') },
      { id: 'video', label: tr('🎬 Презентация', '🎬 Promo Video'), tag: '1:14' },
      { id: 'license', label: tr('📄 Лицензия MIT', '📄 MIT License') },
      { id: 'terms', label: tr('⚖️ Соглашение', '⚖️ Terms & Disclaimer') },
    ];

    const bodyHtml =
      this.tab === 'features'
        ? this.renderFeaturesTab()
        : this.tab === 'video'
          ? this.renderVideoTab()
          : this.tab === 'license'
            ? this.renderLicenseTab()
            : this.renderTermsTab();

    this.overlayEl.innerHTML = `
      <div class="cm-modal ab-modal" role="dialog" aria-modal="true" aria-label="${tr('О программе DK NEURO', 'About DK NEURO')}">
        <div class="cm-header">
          <div>
            <div class="cm-title">
              ⓘ ${tr('О программе · DK NEURO', 'About · DK NEURO')}
              <span class="cm-pill" style="border-color:rgba(56,189,248,0.45);color:#7dd3fc;">${APP_VERSION} · MIT</span>
            </div>
            <div class="cm-sub">
              © ${APP_YEAR} ${APP_AUTHOR} ·
              <a href="${GITHUB_REPO_URL}" target="_blank" rel="noopener" style="color:#7dd3fc;text-decoration:none;">github.com/Deekey1/dk-neuro</a>
              · <code>dkneuro.agentsboard.net</code>
            </div>
          </div>
          <div class="cm-header-right">
            <div class="lang-switch ab-lang-switch" role="group" aria-label="Language">
              <button type="button" class="lang-btn ${lang === 'ru' ? 'active' : ''}" data-ab-lang="ru">RU</button>
              <button type="button" class="lang-btn ${lang === 'en' ? 'active' : ''}" data-ab-lang="en">EN</button>
            </div>
            <button type="button" class="cm-close" id="ab-btn-close" title="${tr('Закрыть (Esc)', 'Close (Esc)')}">✕</button>
          </div>
        </div>

        <div class="cm-tabs">
          ${tabs
            .map(
              (t) => `
            <button type="button" class="cm-tab ${this.tab === t.id ? 'active' : ''}" data-ab-tab="${t.id}">
              <span>${t.label}</span>
              ${t.tag ? `<span class="cm-tab-tag">${t.tag}</span>` : ''}
            </button>`,
            )
            .join('')}
        </div>

        <div class="cm-body ab-body">
          ${bodyHtml}
        </div>

        <div class="cm-footer">
          <div class="cm-foot-link">
            MIT License · Copyright © ${APP_YEAR} <strong>${APP_AUTHOR}</strong> ·
            <a href="${SITE_PUBLIC_URL}" target="_blank" rel="noopener">dkneuro.agentsboard.net</a>
          </div>
          <div class="cm-toast" id="ab-toast">${this.esc(this.copyToast)}</div>
        </div>
      </div>
    `;

    this.bindEvents();
  }

  private bindEvents(): void {
    this.overlayEl.querySelector('#ab-btn-close')?.addEventListener('click', () => this.close());

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-ab-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.abTab as AboutTab;
        if (!next || next === this.tab) return;
        if (this.tab === 'video') this.pauseVideo();
        this.tab = next;
        this.render();
      });
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-ab-jump]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.abJump as AboutTab;
        if (!next) return;
        this.tab = next;
        this.render();
        if (next === 'video') {
          const vid = this.overlayEl.querySelector<HTMLVideoElement>('#ab-promo-video');
          if (vid) void vid.play().catch(() => {});
        }
      });
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-ab-lang]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const l = btn.dataset.abLang;
        if (l === 'ru' || l === 'en') setLang(l);
      });
    });

    this.overlayEl.querySelector('#ab-copy-license')?.addEventListener('click', () => {
      void this.copyText(
        MIT_LICENSE_TEXT,
        tr('Текст лицензии MIT скопирован!', 'MIT License text copied!'),
      );
    });

    const vid = this.overlayEl.querySelector<HTMLVideoElement>('#ab-promo-video');
    if (vid) {
      const chapBtns = Array.from(this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-seek-sec]'));
      chapBtns.forEach((btn) => {
        btn.addEventListener('click', () => {
          const sec = parseFloat(btn.dataset.seekSec || '0');
          if (!Number.isNaN(sec)) {
            vid.currentTime = sec;
            void vid.play().catch(() => {});
          }
        });
      });
      vid.addEventListener('timeupdate', () => {
        const t = vid.currentTime;
        let activeIdx = 0;
        for (let i = VIDEO_CHAPTERS.length - 1; i >= 0; i--) {
          if (t + 0.15 >= VIDEO_CHAPTERS[i].sec) {
            activeIdx = i;
            break;
          }
        }
        chapBtns.forEach((b, i) => b.classList.toggle('active', i === activeIdx));
      });
    }
  }
}
