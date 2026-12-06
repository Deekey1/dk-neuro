import { onLangChange } from '../i18n/i18n';
import {
  BROWSER_WASM_MAX_GB,
  BROWSER_WASM_SAFE_GB,
  CURATED_MODELS,
  SITE_PUBLIC_URL,
  buildPersonalizedAgentPrompt,
  detectBrowserCapabilities,
  evaluateLocalFileForBrowser,
  evaluateModelFit,
  loadHardwareProfile,
  pickRecommendedModels,
  probeStorageEstimateGb,
  saveHardwareProfile,
  systemTypeLabel,
  type CuratedModelSpec,
  type DetectedBrowserCaps,
  type UserHardwareProfile,
  type UserOS,
  type UserSystemType,
} from '../runtime/hardwareAdvisor';
import {
  OPENAI_PRESETS,
  runtimeManager,
  type OpenAIPresetId,
} from '../runtime/runtimeManager';

export type ConnectTab = 'hardware' | 'browser' | 'local' | 'addons' | 'agent';

export interface ConnectModalCallbacks {
  onConnectionChanged: () => Promise<void>;
}

const VRAM_CHOICES = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128];
const RAM_CHOICES = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192];

export class ConnectModal {
  private overlayEl: HTMLDivElement;
  private callbacks: ConnectModalCallbacks;
  private isOpen = false;
  private tab: ConnectTab = 'hardware';
  private caps: DetectedBrowserCaps;
  private profile: UserHardwareProfile;

  // Browser GGUF picker state
  private pendingFiles: File[] = [];
  private wasmCtx = 4096;
  private wasmUseWebGPU = false;
  private overrideOomBlock = false;
  private wasmStatusMsg = '';
  private wasmErrorMsg = '';

  // Local / OpenAI state
  private bridgeInput = 'http://127.0.0.1:8000';
  private bridgeStatus = '';
  private bridgeErr = '';
  private bridgeBusy = false;

  private oaiPreset: OpenAIPresetId = 'ollama';
  private oaiUrl = 'http://127.0.0.1:11434';
  private oaiModel = '';
  private oaiKey = '';
  private oaiVision = false;
  private oaiDiscoveredModels: string[] = [];
  private oaiStatus = '';
  private oaiErr = '';
  private oaiBusy = false;

  // Model warning confirmation modal (inline inside ConnectModal)
  private pendingWarnAction: {
    model: CuratedModelSpec;
    kind: 'hf' | 'ollama';
    message: string;
    detail: string;
  } | null = null;

  // Agent guide scenario
  private agentScenario: 'ollama' | 'bridge' | 'api' = 'ollama';
  private copyToast = '';
  private copyToastTimer: number | null = null;

  constructor(callbacks: ConnectModalCallbacks) {
    this.callbacks = callbacks;
    this.caps = detectBrowserCapabilities();
    this.profile = loadHardwareProfile(this.caps);

    const cfg = runtimeManager.getConfig();
    this.bridgeInput = cfg.bridgeUrl || 'http://127.0.0.1:8000';
    this.oaiPreset = cfg.openaiPreset || 'ollama';
    this.oaiUrl = cfg.openaiBaseUrl || OPENAI_PRESETS[this.oaiPreset].baseUrl;
    this.oaiModel = cfg.openaiModel || '';
    this.oaiKey = cfg.openaiApiKey || '';
    this.oaiVision = cfg.openaiSupportsVision;

    this.overlayEl = document.createElement('div');
    this.overlayEl.className = 'cm-overlay';
    this.overlayEl.id = 'connect-hub-overlay';
    this.overlayEl.setAttribute('aria-hidden', 'true');
    document.body.appendChild(this.overlayEl);

    this.overlayEl.addEventListener('click', (e) => {
      if (e.target === this.overlayEl) this.close();
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isOpen) {
        if (this.pendingWarnAction) {
          this.pendingWarnAction = null;
          this.render();
        } else {
          this.close();
        }
      }
    });

    void probeStorageEstimateGb().then((gb) => {
      if (gb !== null) {
        this.caps.storageFreeGbHint = gb;
        if (this.isOpen) this.render();
      }
    });

    onLangChange(() => {
      if (this.isOpen) this.render();
    });
  }

  public getProfile(): UserHardwareProfile {
    return { ...this.profile };
  }

  public isProfileConfigured(): boolean {
    return this.profile.configured;
  }

  public open(initialTab?: ConnectTab): void {
    if (initialTab) {
      this.tab = initialTab;
    } else if (!this.profile.configured && !this.caps.isLocalhost) {
      this.tab = 'hardware';
    } else {
      this.tab = 'browser';
    }
    this.pendingWarnAction = null;
    this.isOpen = true;
    this.overlayEl.classList.add('open');
    this.overlayEl.setAttribute('aria-hidden', 'false');
    this.render();
  }

  public close(): void {
    this.isOpen = false;
    this.pendingWarnAction = null;
    this.overlayEl.classList.remove('open');
    this.overlayEl.setAttribute('aria-hidden', 'true');
  }

  private esc(s: string): string {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private async copyText(text: string, label = 'Скопировано в буфер обмена'): Promise<void> {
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
    this.copyToast = `✓ ${label}`;
    if (this.copyToastTimer !== null) window.clearTimeout(this.copyToastTimer);
    this.render();
    this.copyToastTimer = window.setTimeout(() => {
      this.copyToast = '';
      if (this.isOpen) this.render();
    }, 2400);
  }

  private render(): void {
    const mode = runtimeManager.getMode();
    const badge = runtimeManager.getModeBadgeText();
    const { bestLocal, bestBrowser } = pickRecommendedModels(this.profile);

    const tabs: Array<{ id: ConnectTab; label: string; tag?: string }> = [
      { id: 'hardware', label: '💻 Система и VRAM', tag: this.profile.configured ? `${this.profile.vramGb || this.profile.ramGb} ГБ` : 'Настроить' },
      { id: 'browser', label: '📂 .gguf в браузере', tag: `≤ ${BROWSER_WASM_MAX_GB} ГБ` },
      { id: 'local', label: '⚡ Локальный GPU', tag: '7B–70B+' },
      { id: 'addons', label: '📦 Дополнения' },
      { id: 'agent', label: '🤖 Для AI-агента', tag: '.md' },
    ];

    let bodyHtml = '';
    if (this.tab === 'hardware') bodyHtml = this.renderHardwareTab(bestLocal, bestBrowser);
    else if (this.tab === 'browser') bodyHtml = this.renderBrowserTab();
    else if (this.tab === 'local') bodyHtml = this.renderLocalTab();
    else if (this.tab === 'addons') bodyHtml = this.renderAddonsTab();
    else bodyHtml = this.renderAgentTab();

    const warnOverlay = this.pendingWarnAction
      ? `
        <div class="cm-warn-backdrop" id="cm-warn-backdrop">
          <div class="cm-warn-dialog">
            <div class="cm-warn-title">⚠️ Предупреждение о размере и совместимости весов</div>
            <div class="cm-warn-model">${this.esc(this.pendingWarnAction.model.name)} · <strong>${(this.pendingWarnAction.model.downloadGb + this.pendingWarnAction.model.mmprojGb).toFixed(2)} ГБ</strong></div>
            <div class="cm-warn-msg">${this.esc(this.pendingWarnAction.message)}</div>
            <div class="cm-warn-det">${this.esc(this.pendingWarnAction.detail)}</div>
            <div class="cm-warn-btns">
              <button class="cm-btn ghost" id="cm-warn-cancel">Отмена (подобрать легче)</button>
              <button class="cm-btn danger" id="cm-warn-confirm">
                ${this.pendingWarnAction.kind === 'hf' ? 'Всё равно открыть Hugging Face ↗' : 'Всё равно скопировать команду'}
              </button>
            </div>
          </div>
        </div>
      `
      : '';

    this.overlayEl.innerHTML = `
      <div class="cm-modal" role="dialog" aria-modal="true" aria-label="Подключение локальных весов и проверка системы">
        <div class="cm-header">
          <div>
            <div class="cm-title">🔌 DK NEURO · Подключение локальных весов <span class="cm-pill" style="border-color:${badge.color}55;color:${badge.color};">${this.esc(badge.short)}</span></div>
            <div class="cm-sub">Веб-версия на <code>dkneuro.agentsboard.net</code> работает <strong>без весов на сервере</strong>. Ваши модели остаются строго на вашем диске.</div>
          </div>
          <div class="cm-header-right">
            ${mode !== 'demo' ? '<button class="cm-btn ghost sm" id="cm-btn-demo">🎬 В демо (0 МБ)</button>' : ''}
            <button class="cm-close" id="cm-btn-close" title="Закрыть (Esc)">✕</button>
          </div>
        </div>

        <div class="cm-tabs">
          ${tabs
            .map(
              (t) => `
              <button class="cm-tab ${this.tab === t.id ? 'active' : ''}" data-cm-tab="${t.id}">
                <span>${t.label}</span>
                ${t.tag ? `<span class="cm-tab-tag">${this.esc(t.tag)}</span>` : ''}
              </button>
            `,
            )
            .join('')}
        </div>

        <div class="cm-body">
          ${bodyHtml}
        </div>

        <div class="cm-footer">
          <span class="cm-foot-note">
            Профиль: <strong>${this.profile.os === 'macos' ? 'macOS' : this.profile.os === 'windows' ? 'Windows' : 'Linux'}</strong> ·
            ${this.esc(systemTypeLabel(this.profile.systemType))} ·
            ${this.profile.systemType === 'apple_silicon' ? `${this.profile.vramGb} ГБ Unified RAM` : this.profile.systemType === 'cpu_only' ? `${this.profile.ramGb} ГБ RAM` : `${this.profile.vramGb} ГБ VRAM / ${this.profile.ramGb} ГБ RAM`} ·
            диск ≈ ${this.profile.diskFreeGb} ГБ
          </span>
          ${this.copyToast ? `<span class="cm-toast">${this.esc(this.copyToast)}</span>` : `<span class="cm-foot-link"><a href="/agent-guide.md" target="_blank" rel="noopener">agent-guide.md ↗</a></span>`}
        </div>
        ${warnOverlay}
      </div>
    `;

    this.bindEvents();
  }

  private renderHardwareTab(bestLocal: CuratedModelSpec, bestBrowser: CuratedModelSpec): string {
    const isMac = this.profile.systemType === 'apple_silicon';
    const isCpu = this.profile.systemType === 'cpu_only';

    const rowsHtml = CURATED_MODELS.map((m) => {
      const fit = evaluateModelFit(m, this.profile);
      const clsLocal = fit.localLevel;
      const clsBrowser = fit.browserLevel;
      const dlText = m.mmprojGb > 0
        ? `${fit.totalDownloadGb.toFixed(2)} ГБ (${m.downloadGb}+${m.mmprojGb} mmproj)`
        : `${m.downloadGb.toFixed(2)} ГБ`;
      return `
        <tr class="cm-fit-row ${clsLocal === 'incompatible' && clsBrowser === 'incompatible' ? 'is-bad' : ''}">
          <td>
            <div class="cm-m-name">
              ${this.esc(m.name)}
              ${m.supportsVision ? '<span class="cm-tag vis">👁 Vision</span>' : ''}
              ${m.goodForAgents ? '<span class="cm-tag ag">⚡ Агенты</span>' : ''}
            </div>
            <div class="cm-m-meta">${this.esc(m.paramsLabel)} · ${this.esc(m.quant)} · ctx ${m.contextK}K</div>
            <div class="cm-m-sum">${this.esc(m.summary)}</div>
            ${m.caution ? `<div class="cm-m-caut">⚠ ${this.esc(m.caution)}</div>` : ''}
          </td>
          <td class="cm-col-size">
            <strong>${dlText}</strong>
            <div class="cm-m-meta">Диск ≥ ${fit.diskRecommendedGb} ГБ ${fit.diskOk ? '' : '<span style="color:#fb7185;">(мало!)</span>'}</div>
            <div class="cm-m-meta">Память ≈ ${fit.minMemoryNeededGb} ГБ</div>
          </td>
          <td>
            <span class="cm-fit-pill ${clsBrowser}">${this.esc(fit.browserBadge)}</span>
            <div class="cm-m-meta">${this.esc(fit.browserReason)}</div>
          </td>
          <td>
            <span class="cm-fit-pill ${clsLocal}">${this.esc(fit.localBadge)}</span>
            <div class="cm-m-meta">${this.esc(fit.localReason)}</div>
          </td>
          <td class="cm-col-act">
            <button class="cm-btn sm ${fit.localLevel === 'incompatible' ? 'ghost' : 'primary'}" data-model-ollama="${m.id}" title="Скопировать команду ollama pull">
              📋 ollama pull
            </button>
            <button class="cm-btn sm ghost" data-model-hf="${m.id}" title="Открыть страницу .gguf на Hugging Face">
              HF .gguf ↗
            </button>
          </td>
        </tr>
      `;
    }).join('');

    return `
      <div class="cm-banner info">
        <strong>🔍 Сначала уточните вашу систему и объём видеопамяти (VRAM / Unified RAM)</strong>
        <p>Браузеры из соображений приватности скрывают точный объём RAM и VRAM (например, Chrome всегда сообщает ≤ 8 ГБ). Укажите реальные параметры вашего ПК, чтобы <strong>не скачать десятки гигабайт модели, которая не запустится</strong>.</p>
      </div>

      <div class="cm-detect-strip">
        <span><strong>Авто-детектор:</strong> ${this.esc(this.caps.osLabel)} · ${this.esc(this.caps.browserName)}</span>
        <span>GPU: <code>${this.esc(this.caps.gpuRenderer.slice(0, 56))}</code></span>
        <span>CPU: <strong>${this.caps.cpuThreads}</strong> пот.</span>
        <span>WebGPU: <strong style="color:${this.caps.hasWebGPU ? '#6ee7b7' : '#fbbf24'};">${this.caps.hasWebGPU ? 'Да' : 'Нет'}</strong></span>
        <span>Multi-thread WASM: <strong style="color:${this.caps.crossOriginIsolated ? '#6ee7b7' : '#fbbf24'};">${this.caps.crossOriginIsolated ? 'Да (SAB)' : '1 поток'}</strong></span>
        ${this.caps.deviceMemoryHintGb ? `<span>Hint RAM: ~${this.caps.deviceMemoryHintGb}+ ГБ (лимит API)</span>` : ''}
      </div>

      <div class="cm-hw-grid">
        <label class="cm-field">
          <span>Операционная система</span>
          <select id="cm-hw-os">
            <option value="macos" ${this.profile.os === 'macos' ? 'selected' : ''}>🍎 macOS</option>
            <option value="windows" ${this.profile.os === 'windows' ? 'selected' : ''}>🪟 Windows</option>
            <option value="linux" ${this.profile.os === 'linux' ? 'selected' : ''}>🐧 Linux</option>
          </select>
        </label>

        <label class="cm-field">
          <span>Тип системы / GPU</span>
          <select id="cm-hw-type">
            <option value="apple_silicon" ${this.profile.systemType === 'apple_silicon' ? 'selected' : ''}>Apple Silicon M1/M2/M3/M4 (Unified RAM)</option>
            <option value="nvidia_cuda" ${this.profile.systemType === 'nvidia_cuda' ? 'selected' : ''}>NVIDIA GeForce / RTX (CUDA)</option>
            <option value="amd_gpu" ${this.profile.systemType === 'amd_gpu' ? 'selected' : ''}>AMD Radeon (ROCm / Vulkan)</option>
            <option value="cpu_only" ${this.profile.systemType === 'cpu_only' ? 'selected' : ''}>Только CPU (без дискретной GPU)</option>
          </select>
        </label>

        ${
          !isCpu
            ? `
          <label class="cm-field">
            <span>${isMac ? 'Unified RAM Mac (ГБ)' : 'Видеопамять GPU · VRAM (ГБ)'}</span>
            <select id="cm-hw-vram">
              ${VRAM_CHOICES.map((g) => `<option value="${g}" ${this.profile.vramGb === g ? 'selected' : ''}>${g} ГБ${isMac && g >= 64 ? ' (Pro/Max/Ultra)' : ''}</option>`).join('')}
            </select>
          </label>
        `
            : ''
        }

        ${
          !isMac
            ? `
          <label class="cm-field">
            <span>Оперативная память · RAM (ГБ)</span>
            <select id="cm-hw-ram">
              ${RAM_CHOICES.map((g) => `<option value="${g}" ${this.profile.ramGb === g ? 'selected' : ''}>${g} ГБ</option>`).join('')}
            </select>
          </label>
        `
            : ''
        }

        <label class="cm-field">
          <span>Свободно на диске (ГБ)</span>
          <input type="number" id="cm-hw-disk" min="1" max="10000" step="5" value="${this.profile.diskFreeGb}" />
        </label>
      </div>

      <div class="cm-rec-row">
        <div class="cm-rec-card">
          <div class="cm-rec-lbl">📂 Лучшая прямо в браузере (без установки)</div>
          <div class="cm-rec-name">${this.esc(bestBrowser.name)} <span>(${bestBrowser.downloadGb.toFixed(2)} ГБ)</span></div>
          <div class="cm-rec-act">
            <button class="cm-btn sm ghost" data-jump-tab="browser">Открыть .gguf вкладку →</button>
          </div>
        </div>
        <div class="cm-rec-card hi">
          <div class="cm-rec-lbl">⚡ Оптимальная для вашего ПК (через Ollama / Local Bridge)</div>
          <div class="cm-rec-name">${this.esc(bestLocal.name)} <span>(${(bestLocal.downloadGb + bestLocal.mmprojGb).toFixed(2)} ГБ)</span></div>
          <div class="cm-rec-act">
            <button class="cm-btn sm primary" data-jump-tab="local">Подключить GPU-мост →</button>
            <button class="cm-btn sm ghost" data-jump-tab="agent">Настроить через AI-агента 🤖</button>
          </div>
        </div>
      </div>

      <div class="cm-section-title">
        <span>Матрица совместимости и точный размер скачиваемых весов</span>
        <span class="cm-section-hint">Учтён запас под KV-Cache, mmproj (Vision) и ОС</span>
      </div>
      <div class="cm-table-wrap">
        <table class="cm-fit-table">
          <thead>
            <tr>
              <th>Модель</th>
              <th>Скачать / Память</th>
              <th>В браузере (WASM)</th>
              <th>На вашем ПК (GPU/CPU)</th>
              <th>Действия</th>
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
          </tbody>
        </table>
      </div>
    `;
  }

  private renderBrowserTab(): string {
    const g = runtimeManager.getBrowserGgufState();
    const totalPending = this.pendingFiles.reduce((a, f) => a + f.size, 0);
    const check = this.pendingFiles.length > 0 ? evaluateLocalFileForBrowser(totalPending, this.profile) : null;
    const isBlocked = Boolean(check && check.level === 'incompatible' && !this.overrideOomBlock);

    const lightModels = CURATED_MODELS.filter((m) => m.browserWasmCapable);

    return `
      <div class="cm-banner warn">
        <strong>⚠️ Честные ограничения запуска .gguf прямо в браузере (WASM)</strong>
        <ul>
          <li><strong>Лимит размера файла:</strong> комфортно до <strong>${BROWSER_WASM_SAFE_GB} ГБ</strong>, максимум <strong>~${BROWSER_WASM_MAX_GB} ГБ</strong> (0.5B–3B Q4). Модели 7B / 14B / 35B уронят вкладку по <code>Out-Of-Memory</code> — их нужно запускать через вкладку <button class="cm-inline-link" data-jump-tab="local">«⚡ Локальный GPU»</button>.</li>
          <li><strong>Приватность:</strong> файл читается локально кусками (<code>File.slice</code>) движком <code>llama.cpp</code> WebAssembly и <strong>никогда не отправляется на сервер</strong>. При первой загрузке скачается только WASM-ядро (~10 МБ, кэшируется).</li>
          <li><strong>Скорость и 3D-телеметрия:</strong> инференс идёт на CPU в браузере (${this.caps.crossOriginIsolated ? `многопоточно · до ${Math.max(1, Math.min(8, this.caps.cpuThreads - 1))} пот.` : '1 поток — SharedArrayBuffer недоступен'}) — в 5–15× медленнее нативного GPU. Токены и <code>top-k</code> логиты реальные, внутренние слои Attention/MoE аппроксимируются.</li>
          <li><strong>Перезагрузка страницы:</strong> браузер не разрешает сайтам хранить постоянный доступ к файлам на диске — после <code>F5</code> нужно выбрать <code>.gguf</code> заново.</li>
        </ul>
      </div>

      ${
        g.loaded
          ? `
        <div class="cm-loaded-box">
          <div>
            <div style="font-weight:700;color:#6ee7b7;">● Активна браузерная модель: ${this.esc(g.modelName)}</div>
            <div style="font-size:11.5px;color:#94a3b8;margin-top:3px;">
              Файлы: <code>${this.esc(g.fileNames.join(', '))}</code> · ${(g.totalBytes / 1024 ** 3).toFixed(2)} ГБ ·
              ${g.nLayer} слоёв · d=${g.nEmbd} · ctx=${g.nCtx} · ${g.useWebGPU ? 'WebGPU' : `WASM ${g.numThreads}T`}
              ${g.supportsVision ? ' · 👁 Vision' : ''}
            </div>
          </div>
          <button class="cm-btn danger sm" id="cm-unload-wasm">⏏ Выгрузить из RAM</button>
        </div>
      `
          : ''
      }

      <div class="cm-dropzone" id="cm-gguf-dropzone">
        <input type="file" id="cm-gguf-input" accept=".gguf" multiple style="display:none;" />
        <div class="cm-dz-ico">📂</div>
        <div class="cm-dz-title">Перетащите локальный <code>.gguf</code> сюда или нажмите для выбора</div>
        <div class="cm-dz-sub">Поддерживаются одиночные и split-файлы <code>.gguf</code> (до ~${BROWSER_WASM_MAX_GB} ГБ), а также опциональный <code>mmproj.gguf</code>.</div>
        <button class="cm-btn primary" id="cm-gguf-pick-btn">Выбрать .gguf с диска...</button>
      </div>

      ${
        check
          ? `
        <div class="cm-file-check ${check.level}">
          <div class="cm-fc-title">${this.esc(check.title)}</div>
          <div class="cm-fc-files">${this.pendingFiles.map((f) => `<code>${this.esc(f.name)}</code> (${(f.size / 1024 ** 3).toFixed(2)} ГБ)`).join(' + ')}</div>
          <div class="cm-fc-det">${this.esc(check.detail)}</div>
          ${
            check.level === 'incompatible'
              ? `
            <label class="cm-check-row" style="margin-top:8px;color:#fecdd3;">
              <input type="checkbox" id="cm-override-oom" ${this.overrideOomBlock ? 'checked' : ''} />
              <span>Я понимаю высокий риск зависания/падения вкладки (OOM) и всё равно хочу попробовать</span>
            </label>
          `
              : ''
          }
          <div class="cm-wasm-opts">
            <label>
              Контекст (KV-Cache):
              <select id="cm-wasm-ctx">
                <option value="2048" ${this.wasmCtx === 2048 ? 'selected' : ''}>2048 (минимум RAM)</option>
                <option value="4096" ${this.wasmCtx === 4096 ? 'selected' : ''}>4096 (рекомендуемо)</option>
                <option value="8192" ${this.wasmCtx === 8192 ? 'selected' : ''}>8192 (больше RAM)</option>
              </select>
            </label>
            <label class="cm-check-row" title="Экспериментальное ускорение через WebGPU в wllama v4">
              <input type="checkbox" id="cm-wasm-gpu" ${this.wasmUseWebGPU ? 'checked' : ''} ${!this.caps.hasWebGPU ? 'disabled' : ''} />
              <span>WebGPU (эксп.${this.caps.hasWebGPU ? '' : ', недоступен'})</span>
            </label>
            <button class="cm-btn primary" id="cm-wasm-load-btn" ${isBlocked || g.loading ? 'disabled' : ''}>
              ${g.loading ? '⏳ Загрузка в память...' : '▶ Запустить модель в браузере'}
            </button>
          </div>
        </div>
      `
          : ''
      }

      ${this.wasmStatusMsg ? `<div class="cm-status ok">${this.esc(this.wasmStatusMsg)}</div>` : ''}
      ${this.wasmErrorMsg ? `<div class="cm-status err">${this.esc(this.wasmErrorMsg)}</div>` : ''}

      <div class="cm-section-title" style="margin-top:14px;">
        <span>Где взять лёгкий .gguf для браузера (проверенные модели ≤ 2 ГБ)</span>
      </div>
      <div class="cm-mini-grid">
        ${lightModels
          .map(
            (m) => `
          <div class="cm-mini-card">
            <div class="cm-m-name">${this.esc(m.name)}</div>
            <div class="cm-m-meta">${this.esc(m.quant)} · <strong>${m.downloadGb.toFixed(2)} ГБ</strong> · ${this.esc(m.estTokSNote.split('·')[0])}</div>
            <div class="cm-m-sum">${this.esc(m.summary)}</div>
            <button class="cm-btn sm ghost" style="margin-top:6px;" data-model-hf="${m.id}">Скачать .gguf с Hugging Face (${m.downloadGb.toFixed(2)} ГБ) ↗</button>
          </div>
        `,
          )
          .join('')}
      </div>
    `;
  }

  private renderLocalTab(): string {
    const presetMeta = OPENAI_PRESETS[this.oaiPreset];
    const isHttps = window.location.protocol === 'https:';
    return `
      <div class="cm-banner ok">
        <strong>⚡ Рекомендуемо для моделей 7B–70B+, Vision и высокой скорости (Metal / CUDA / ROCm)</strong>
        <p>Сайт на <code>dkneuro.agentsboard.net</code> подключается напрямую из вашего браузера к локальному порту <code>127.0.0.1</code> на этом же компьютере. <strong>Веса, код и промпты не покидают ваш ПК.</strong></p>
      </div>

      <div class="cm-split-two">
        <div class="cm-card">
          <div class="cm-card-head">
            <span class="cm-card-title">1. Ollama / LM Studio / llama-server</span>
            <span class="cm-tag ag">Быстрый старт</span>
          </div>
          <p class="cm-card-desc">Идеально, если у вас уже стоит Ollama, LM Studio или <code>llama.cpp</code>. Поддерживает 3D-токены, стриминг кода, «Кодер + Ревьюер», Vision (для VL-моделей) и HTML/Three.js + JS песочницу.</p>

          <div class="cm-preset-bar">
            ${(Object.keys(OPENAI_PRESETS) as OpenAIPresetId[])
              .map(
                (pid) => `
              <button class="cm-chip ${this.oaiPreset === pid ? 'active' : ''}" data-oai-preset="${pid}">
                ${this.esc(OPENAI_PRESETS[pid].label)}
              </button>
            `,
              )
              .join('')}
          </div>

          <label class="cm-field">
            <span>URL сервера (${this.esc(presetMeta.hint)})</span>
            <input type="text" id="cm-oai-url" value="${this.esc(this.oaiUrl)}" placeholder="http://127.0.0.1:11434" />
          </label>

          ${
            this.oaiPreset === 'custom'
              ? `
            <label class="cm-field" style="margin-top:8px;">
              <span>API Key (опционально, хранится только в localStorage браузера)</span>
              <input type="password" id="cm-oai-key" value="${this.esc(this.oaiKey)}" placeholder="sk-..." />
            </label>
          `
              : ''
          }

          <div class="cm-inline-row" style="margin-top:8px;">
            <button class="cm-btn ghost sm" id="cm-oai-probe" ${this.oaiBusy ? 'disabled' : ''}>
              ${this.oaiBusy ? '⏳ Поиск...' : '🔍 Проверить и найти модели'}
            </button>
          </div>

          <label class="cm-field" style="margin-top:8px;">
            <span>Имя модели</span>
            ${
              this.oaiDiscoveredModels.length > 0
                ? `<select id="cm-oai-model-sel">
                    ${this.oaiDiscoveredModels.map((m) => `<option value="${this.esc(m)}" ${this.oaiModel === m ? 'selected' : ''}>${this.esc(m)}</option>`).join('')}
                  </select>`
                : `<input type="text" id="cm-oai-model" value="${this.esc(this.oaiModel)}" placeholder="например: qwen2.5-coder:7b" />`
            }
          </label>

          <label class="cm-check-row" style="margin-top:8px;">
            <input type="checkbox" id="cm-oai-vision" ${this.oaiVision ? 'checked' : ''} />
            <span>Модель мультимодальная (принимает изображения / скриншоты превью)</span>
          </label>

          <div class="cm-cors-hint">
            <div style="font-size:10.5px;color:#fbbf24;margin-bottom:3px;">${isHttps ? '⚠ Для доступа с HTTPS разрешите CORS:' : 'Команда запуска:'}</div>
            <div class="cm-code-copy">
              <code>${this.esc(presetMeta.corsHelp)}</code>
              <button class="cm-copy-btn" data-copy="${this.esc(presetMeta.corsHelp)}">📋</button>
            </div>
          </div>

          ${this.oaiStatus ? `<div class="cm-status ok">${this.esc(this.oaiStatus)}</div>` : ''}
          ${this.oaiErr ? `<div class="cm-status err">${this.esc(this.oaiErr)}</div>` : ''}

          <button class="cm-btn primary" style="margin-top:10px;width:100%;" id="cm-oai-connect">
            ⚡ Подключить ${this.esc(presetMeta.label)}
          </button>
        </div>

        <div class="cm-card hi">
          <div class="cm-card-head">
            <span class="cm-card-title">2. DK NEURO Local Bridge</span>
            <span class="cm-tag vis">100% функций</span>
          </div>
          <p class="cm-card-desc">Полный Python/FastAPI бэкенд <code>DK NEURO</code> на вашем ПК:</p>
          <ul class="cm-feat-list">
            <li>✓ Честные матрицы Attention, MoE Router, SwiGLU и <strong>Logit Lens</strong></li>
            <li>✓ <strong>Лаборатория Поломок</strong> (реальное вмешательство в тензоры)</li>
            <li>✓ <strong>Открытое обучение</strong> (живой PyTorch Forward + Backprop)</li>
            <li>✓ Нативная песочница: <strong>Python + matplotlib</strong>, <strong>Node.js</strong> и <strong>Rust (rustc -O)</strong></li>
            <li>✓ Менеджер загрузок Hugging Face + Vision <code>mmproj</code></li>
          </ul>

          <label class="cm-field" style="margin-top:10px;">
            <span>Адрес локального моста (FastAPI)</span>
            <input type="text" id="cm-bridge-url" value="${this.esc(this.bridgeInput)}" placeholder="http://127.0.0.1:8000" />
          </label>

          <div class="cm-cors-hint">
            <div style="font-size:10.5px;color:#94a3b8;margin-bottom:3px;">Запуск (поддержка CORS + Private Network Access уже встроена):</div>
            <div class="cm-code-copy">
              <code>uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000</code>
              <button class="cm-copy-btn" data-copy="uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000">📋</button>
            </div>
          </div>

          ${this.bridgeStatus ? `<div class="cm-status ok">${this.esc(this.bridgeStatus)}</div>` : ''}
          ${this.bridgeErr ? `<div class="cm-status err">${this.esc(this.bridgeErr)}</div>` : ''}

          <div class="cm-inline-row" style="margin-top:10px;">
            <button class="cm-btn primary" style="flex:1;" id="cm-bridge-connect" ${this.bridgeBusy ? 'disabled' : ''}>
              ${this.bridgeBusy ? '⏳ Проверка...' : '🔌 Подключить Local Bridge'}
            </button>
            <button class="cm-btn ghost" data-jump-tab="addons">Как установить →</button>
          </div>
        </div>
      </div>
    `;
  }

  private renderAddonsTab(): string {
    const os = this.profile.os;
    const st = this.profile.systemType;
    const ollamaInstall =
      os === 'macos'
        ? 'brew install ollama'
        : os === 'windows'
          ? 'winget install Ollama.Ollama'
          : 'curl -fsSL https://ollama.com/install.sh | sh';
    const ollamaCors =
      os === 'macos'
        ? 'launchctl setenv OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,http://localhost:*,http://127.0.0.1:*" && OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve'
        : os === 'windows'
          ? 'setx OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,*"'
          : 'OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve';
    const llamaCppInstall =
      os === 'macos'
        ? 'brew install llama.cpp'
        : os === 'windows'
          ? 'winget install ggml.llamacpp'
          : 'git clone https://github.com/ggml-org/llama.cpp && cmake -B llama.cpp/build -S llama.cpp && cmake --build llama.cpp/build -j';
    const llamaPyCmd =
      st === 'apple_silicon'
        ? 'CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python'
        : st === 'nvidia_cuda'
          ? 'CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python'
          : st === 'amd_gpu'
            ? 'CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python'
            : 'pip install llama-cpp-python';
    const rustCmd =
      os === 'windows'
        ? 'winget install Rustlang.Rustup'
        : "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh";
    const nodeCmd =
      os === 'macos'
        ? 'brew install node'
        : os === 'windows'
          ? 'winget install OpenJS.NodeJS.LTS'
          : 'curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash - && sudo apt-get install -y nodejs';
    const diagCmd =
      os === 'macos'
        ? 'sysctl -n machdep.cpu.brand_string && echo "RAM: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB" && df -h ~'
        : os === 'windows'
          ? 'nvidia-smi; Get-PSDrive C | Select-Object Free'
          : 'nvidia-smi || rocm-smi --showmeminfo vram; free -h; df -h ~';

    const items = [
      {
        badge: 'Проверка ПК · 0 МБ',
        ok: true,
        title: 'Диагностика VRAM, RAM и свободного места на диске',
        desc: 'Запустите перед скачиванием любых весов, чтобы убедиться в реальном объёме памяти.',
        cmd: diagCmd,
        link: '',
      },
      {
        badge: 'Рекомендуемо · ~150 МБ',
        ok: false,
        title: 'Ollama — локальный движок для 1B–70B моделей',
        desc: 'Автоматически использует Metal (Mac), CUDA (NVIDIA) или ROCm (AMD). После установки обязательно разрешите CORS для dkneuro.agentsboard.net.',
        cmd: ollamaInstall,
        cmd2: ollamaCors,
        link: 'https://ollama.com/download',
      },
      {
        badge: 'Альтернатива GUI · ~400 МБ',
        ok: false,
        title: 'LM Studio — удобное приложение для .gguf / MLX',
        desc: 'Встроенный поиск по Hugging Face с индикатором совместимости VRAM. Включите Developer → Local Server → Enable CORS.',
        cmd: '',
        link: 'https://lmstudio.ai/',
      },
      {
        badge: 'Продвинутый · ~50 МБ',
        ok: false,
        title: 'llama.cpp (llama-server) — с поддержкой logprobs и Vision mmproj',
        desc: 'Отдаёт реальные вероятности top-k кандидатов прямо на 3D-вершину LM Head.',
        cmd: llamaCppInstall,
        link: 'https://github.com/ggml-org/llama.cpp',
      },
      {
        badge: 'Для Local Bridge · ~2.5 ГБ',
        ok: false,
        title: `Python 3.11+ и llama-cpp-python (${st === 'apple_silicon' ? 'Metal' : st === 'nvidia_cuda' ? 'CUDA' : st === 'amd_gpu' ? 'Vulkan' : 'CPU'})`,
        desc: 'Нужны только для полного сервера DK NEURO (честные активации, PyTorch Backprop, Fault Lab, matplotlib-песочница).',
        cmd: `pip install fastapi uvicorn pydantic torch numpy matplotlib pillow && ${llamaPyCmd}`,
        link: 'https://www.python.org/downloads/',
      },
      {
        badge: 'Опционально · ~600 МБ',
        ok: false,
        title: 'Rust (rustup / rustc) — для компиляции Rust в песочнице',
        desc: 'Нужен, если хотите, чтобы Кодер+Ревьюер компилировали нативный Rust (-O + #[test]) и строили SVG/PPM/HTML превью.',
        cmd: rustCmd,
        link: 'https://rustup.rs/',
      },
      {
        badge: 'Опционально · ~80 МБ',
        ok: false,
        title: 'Node.js 22 LTS — для полной Node-песочницы (fs / node:*)',
        desc: 'Базовый JavaScript + assert уже работает прямо в браузерном Worker без установки.',
        cmd: nodeCmd,
        link: 'https://nodejs.org/',
      },
    ];

    return `
      <div class="cm-banner info">
        <strong>📦 Необходимые и рекомендуемые дополнения для ${os === 'macos' ? 'macOS' : os === 'windows' ? 'Windows' : 'Linux'} (${this.esc(systemTypeLabel(st))})</strong>
        <p>Команды автоматически адаптированы под ваш профиль. Изменить ОС или тип GPU можно на вкладке <button class="cm-inline-link" data-jump-tab="hardware">«💻 Система и VRAM»</button>. Хотите, чтобы это установил ваш AI-агент? Перейдите в <button class="cm-inline-link" data-jump-tab="agent">«🤖 Для AI-агента»</button>.</p>
      </div>

      <div class="cm-addon-browser-bar">
        <span class="cm-fit-pill ${this.caps.hasWebGL2 ? 'optimal' : 'incompatible'}">WebGL2: ${this.caps.hasWebGL2 ? '✓ OK' : '✕ Нет'}</span>
        <span class="cm-fit-pill ${this.caps.crossOriginIsolated ? 'optimal' : 'tight'}">SharedArrayBuffer (WASM MT): ${this.caps.crossOriginIsolated ? '✓ Вкл' : '⚠ 1 поток'}</span>
        <span class="cm-fit-pill ${this.caps.hasWebGPU ? 'optimal' : 'tight'}">WebGPU: ${this.caps.hasWebGPU ? '✓ Доступен' : '⚠ Нет'}</span>
        <span class="cm-fit-pill optimal">Three.js Offline Sandbox: ✓ Встроен (1.8 МБ)</span>
        <span class="cm-fit-pill optimal">wllama v4 WASM: ✓ Встроен (10 МБ)</span>
      </div>

      <div class="cm-addon-list">
        ${items
          .map(
            (it) => `
          <div class="cm-addon-item">
            <div class="cm-addon-top">
              <div>
                <span class="cm-addon-badge">${this.esc(it.badge)}</span>
                <strong class="cm-addon-title">${this.esc(it.title)}</strong>
              </div>
              ${it.link ? `<a class="cm-btn sm ghost" href="${it.link}" target="_blank" rel="noopener">Сайт ↗</a>` : ''}
            </div>
            <div class="cm-m-sum" style="margin:4px 0 6px;">${this.esc(it.desc)}</div>
            ${
              it.cmd
                ? `<div class="cm-code-copy"><code>${this.esc(it.cmd)}</code><button class="cm-copy-btn" data-copy="${this.esc(it.cmd)}">📋</button></div>`
                : ''
            }
            ${
              it.cmd2
                ? `<div class="cm-code-copy" style="margin-top:5px;"><code>${this.esc(it.cmd2)}</code><button class="cm-copy-btn" data-copy="${this.esc(it.cmd2)}">📋</button></div>`
                : ''
            }
          </div>
        `,
          )
          .join('')}
      </div>
    `;
  }

  private renderAgentTab(): string {
    const promptText = buildPersonalizedAgentPrompt(this.profile, this.agentScenario);
    const guideUrl = `${SITE_PUBLIC_URL}/agent-guide.md`;

    return `
      <div class="cm-banner info">
        <strong>🤖 Инструкция для вашего AI-агента (Claude, ChatGPT, Antigravity, Cursor, Codex)</strong>
        <p>Скопируйте готовый промпт ниже и отправьте своему агенту — в него уже подставлены ваша ОС, GPU, VRAM, рекомендуемая модель и <strong>строгий запрет скачивать веса без проверки памяти и вашего подтверждения размера</strong>.</p>
      </div>

      <div class="cm-guide-link-row">
        <div>
          <div style="font-size:11px;color:#94a3b8;">Прямая ссылка на полную спецификацию (REST API + XML-инструменты + таблица VRAM):</div>
          <code style="color:#7dd3fc;font-size:12px;">${guideUrl}</code>
        </div>
        <div class="cm-inline-row">
          <button class="cm-btn sm ghost" data-copy="${guideUrl}">📋 Копировать URL</button>
          <a class="cm-btn sm ghost" href="/agent-guide.md" target="_blank" rel="noopener">↗ Открыть .md</a>
        </div>
      </div>

      <div class="cm-preset-bar" style="margin-top:12px;">
        <button class="cm-chip ${this.agentScenario === 'ollama' ? 'active' : ''}" data-agent-scen="ollama">
          ⚡ Установить Ollama + модель под мой ПК
        </button>
        <button class="cm-chip ${this.agentScenario === 'bridge' ? 'active' : ''}" data-agent-scen="bridge">
          🔌 Поднять полный DK NEURO Local Bridge
        </button>
        <button class="cm-chip ${this.agentScenario === 'api' ? 'active' : ''}" data-agent-scen="api">
          🛠 Работать через API и XML-инструменты
        </button>
      </div>

      <textarea class="cm-agent-box" id="cm-agent-prompt" readonly rows="16">${this.esc(promptText)}</textarea>

      <div class="cm-inline-row" style="margin-top:10px;justify-content:space-between;">
        <span style="font-size:11px;color:#94a3b8;">Совет: измените VRAM/ОС на вкладке «💻 Система и VRAM» — промпт обновится автоматически.</span>
        <button class="cm-btn primary" id="cm-copy-agent-prompt">📋 Скопировать промпт для агента</button>
      </div>
    `;
  }

  private triggerModelAction(modelId: string, kind: 'hf' | 'ollama'): void {
    const model = CURATED_MODELS.find((m) => m.id === modelId);
    if (!model) return;
    const fit = evaluateModelFit(model, this.profile);
    const totalGb = fit.totalDownloadGb.toFixed(2);

    if (fit.localLevel === 'incompatible' || !fit.diskOk || fit.totalDownloadGb >= 10) {
      const reasons: string[] = [];
      if (fit.localLevel === 'incompatible') reasons.push(fit.localReason);
      if (!fit.diskOk) reasons.push(`Недостаточно места на диске: требуется ~${fit.diskRecommendedGb} ГБ (указано ${this.profile.diskFreeGb} ГБ).`);
      if (fit.totalDownloadGb >= 10) reasons.push(`Крупная загрузка по сети: ${totalGb} ГБ.`);
      this.pendingWarnAction = {
        model,
        kind,
        message:
          fit.localLevel === 'incompatible'
            ? 'Эта модель НЕ поместится в указанную видеопамять / RAM и может не запуститься!'
            : !fit.diskOk
              ? 'На диске может не хватить свободного места для скачивания!'
              : `Внимание: размер скачиваемых весов составляет ${totalGb} ГБ.`,
        detail: reasons.join(' '),
      };
      this.render();
      return;
    }

    this.executeModelAction(model, kind);
  }

  private executeModelAction(model: CuratedModelSpec, kind: 'hf' | 'ollama'): void {
    if (kind === 'hf') {
      window.open(model.hfUrl, '_blank', 'noopener');
    } else {
      const cmd = `ollama pull ${model.ollamaTag}`;
      void this.copyText(cmd, `Скопировано: ${cmd} (~${(model.downloadGb + model.mmprojGb).toFixed(2)} ГБ)`);
    }
  }

  private bindEvents(): void {
    const q = <T extends HTMLElement>(id: string) => this.overlayEl.querySelector<T>(`#${id}`);

    q('cm-btn-close')?.addEventListener('click', () => this.close());
    q('cm-btn-demo')?.addEventListener('click', async () => {
      await runtimeManager.switchToDemo();
      await this.callbacks.onConnectionChanged();
      this.render();
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-cm-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tab = btn.dataset.cmTab as ConnectTab;
        this.render();
      });
    });

    this.overlayEl.querySelectorAll<HTMLElement>('[data-jump-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tab = btn.dataset.jumpTab as ConnectTab;
        this.render();
      });
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-copy]').forEach((btn) => {
      btn.addEventListener('click', () => {
        void this.copyText(btn.dataset.copy || '');
      });
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-model-ollama]').forEach((btn) => {
      btn.addEventListener('click', () => this.triggerModelAction(btn.dataset.modelOllama || '', 'ollama'));
    });

    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-model-hf]').forEach((btn) => {
      btn.addEventListener('click', () => this.triggerModelAction(btn.dataset.modelHf || '', 'hf'));
    });

    // Warning dialog buttons
    q('cm-warn-cancel')?.addEventListener('click', () => {
      this.pendingWarnAction = null;
      this.render();
    });
    q('cm-warn-confirm')?.addEventListener('click', () => {
      const act = this.pendingWarnAction;
      this.pendingWarnAction = null;
      if (act) this.executeModelAction(act.model, act.kind);
      this.render();
    });

    // Hardware profile controls
    const updateProfile = (patch: Partial<UserHardwareProfile>) => {
      this.profile = { ...this.profile, ...patch, configured: true };
      if (this.profile.systemType === 'apple_silicon') {
        this.profile.os = 'macos';
        this.profile.ramGb = this.profile.vramGb;
      } else if (this.profile.systemType === 'cpu_only') {
        this.profile.vramGb = 0;
      } else if (this.profile.vramGb === 0) {
        this.profile.vramGb = 8;
      }
      saveHardwareProfile(this.profile);
      this.render();
    };

    q<HTMLSelectElement>('cm-hw-os')?.addEventListener('change', (e) => {
      const os = (e.target as HTMLSelectElement).value as UserOS;
      const nextType: UserSystemType =
        os !== 'macos' && this.profile.systemType === 'apple_silicon'
          ? 'nvidia_cuda'
          : this.profile.systemType;
      updateProfile({ os, systemType: nextType });
    });
    q<HTMLSelectElement>('cm-hw-type')?.addEventListener('change', (e) => {
      const systemType = (e.target as HTMLSelectElement).value as UserSystemType;
      updateProfile({ systemType });
    });
    q<HTMLSelectElement>('cm-hw-vram')?.addEventListener('change', (e) => {
      updateProfile({ vramGb: Number((e.target as HTMLSelectElement).value) || 8 });
    });
    q<HTMLSelectElement>('cm-hw-ram')?.addEventListener('change', (e) => {
      updateProfile({ ramGb: Number((e.target as HTMLSelectElement).value) || 16 });
    });
    q<HTMLInputElement>('cm-hw-disk')?.addEventListener('change', (e) => {
      const v = Math.max(1, Number((e.target as HTMLInputElement).value) || 50);
      updateProfile({ diskFreeGb: v });
    });

    // Browser GGUF controls
    const fileInput = q<HTMLInputElement>('cm-gguf-input');
    const dz = q<HTMLDivElement>('cm-gguf-dropzone');
    const acceptFiles = (list: FileList | null) => {
      if (!list || list.length === 0) return;
      const picked = Array.from(list).filter((f) => f.name.toLowerCase().endsWith('.gguf'));
      if (picked.length === 0) {
        this.wasmErrorMsg = 'Выберите файл с расширением .gguf (например, Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf).';
        this.render();
        return;
      }
      this.pendingFiles = picked;
      this.overrideOomBlock = false;
      this.wasmErrorMsg = '';
      this.wasmStatusMsg = '';
      this.render();
    };
    q('cm-gguf-pick-btn')?.addEventListener('click', () => fileInput?.click());
    fileInput?.addEventListener('change', () => acceptFiles(fileInput.files));
    if (dz) {
      dz.addEventListener('dragover', (e) => {
        e.preventDefault();
        dz.classList.add('drag');
      });
      dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
      dz.addEventListener('drop', (e) => {
        e.preventDefault();
        dz.classList.remove('drag');
        acceptFiles(e.dataTransfer?.files || null);
      });
    }
    q<HTMLInputElement>('cm-override-oom')?.addEventListener('change', (e) => {
      this.overrideOomBlock = (e.target as HTMLInputElement).checked;
      this.render();
    });
    q<HTMLSelectElement>('cm-wasm-ctx')?.addEventListener('change', (e) => {
      this.wasmCtx = Number((e.target as HTMLSelectElement).value) || 4096;
    });
    q<HTMLInputElement>('cm-wasm-gpu')?.addEventListener('change', (e) => {
      this.wasmUseWebGPU = (e.target as HTMLInputElement).checked;
    });
    q('cm-wasm-load-btn')?.addEventListener('click', async () => {
      if (this.pendingFiles.length === 0) return;
      this.wasmErrorMsg = '';
      this.wasmStatusMsg = 'Инициализация llama.cpp WASM...';
      this.render();
      const res = await runtimeManager.loadBrowserGgufFiles(this.pendingFiles, {
        nCtx: this.wasmCtx,
        useWebGPU: this.wasmUseWebGPU,
        onStatus: (msg) => {
          this.wasmStatusMsg = msg;
          if (this.isOpen) this.render();
        },
      });
      if (res.ok) {
        this.wasmStatusMsg = '✓ Модель загружена прямо в браузер и готова к работе!';
        await this.callbacks.onConnectionChanged();
        this.render();
      } else {
        this.wasmStatusMsg = '';
        this.wasmErrorMsg = res.error || 'Ошибка загрузки .gguf';
        this.render();
      }
    });
    q('cm-unload-wasm')?.addEventListener('click', async () => {
      await runtimeManager.switchToDemo();
      this.wasmStatusMsg = 'Модель выгружена из памяти вкладки.';
      await this.callbacks.onConnectionChanged();
      this.render();
    });

    // Local GPU / OpenAI controls
    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-oai-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.oaiPreset as OpenAIPresetId;
        this.oaiPreset = p;
        this.oaiUrl = OPENAI_PRESETS[p].baseUrl;
        this.oaiDiscoveredModels = [];
        this.oaiStatus = '';
        this.oaiErr = '';
        this.render();
      });
    });
    q<HTMLInputElement>('cm-oai-url')?.addEventListener('input', (e) => {
      this.oaiUrl = (e.target as HTMLInputElement).value;
    });
    q<HTMLInputElement>('cm-oai-key')?.addEventListener('input', (e) => {
      this.oaiKey = (e.target as HTMLInputElement).value;
    });
    q<HTMLInputElement>('cm-oai-model')?.addEventListener('input', (e) => {
      this.oaiModel = (e.target as HTMLInputElement).value;
    });
    q<HTMLSelectElement>('cm-oai-model-sel')?.addEventListener('change', (e) => {
      this.oaiModel = (e.target as HTMLSelectElement).value;
      this.oaiVision = /(-vl|vision|llava|pixtral|gemma-?3|qwen4|minicpm-v|gpt-4o|claude)/i.test(this.oaiModel);
      this.render();
    });
    q<HTMLInputElement>('cm-oai-vision')?.addEventListener('change', (e) => {
      this.oaiVision = (e.target as HTMLInputElement).checked;
    });
    q('cm-oai-probe')?.addEventListener('click', async () => {
      this.oaiBusy = true;
      this.oaiErr = '';
      this.oaiStatus = '';
      this.render();
      const res = await runtimeManager.probeOpenAIEndpoint(this.oaiUrl, this.oaiKey, 4500);
      this.oaiBusy = false;
      if (res.ok) {
        this.oaiDiscoveredModels = res.models;
        if (res.models.length > 0 && !res.models.includes(this.oaiModel)) {
          this.oaiModel = res.models[0];
          this.oaiVision = /(-vl|vision|llava|pixtral|gemma-?3|qwen4|minicpm-v|gpt-4o|claude)/i.test(this.oaiModel);
        }
        this.oaiStatus =
          res.models.length > 0
            ? `✓ Сервер доступен! Найдено моделей: ${res.models.length}`
            : '✓ Сервер доступен, но список моделей пуст — скачайте модель (например, ollama pull qwen2.5-coder:7b).';
      } else {
        this.oaiErr = res.error || 'Не удалось подключиться';
      }
      this.render();
    });
    q('cm-oai-connect')?.addEventListener('click', async () => {
      const res = await runtimeManager.connectOpenAICompat({
        preset: this.oaiPreset,
        baseUrl: this.oaiUrl,
        model: this.oaiModel,
        apiKey: this.oaiKey,
        supportsVision: this.oaiVision,
      });
      if (res.ok) {
        this.oaiErr = '';
        this.oaiStatus = `✓ Подключено к ${this.oaiModel}!`;
        await this.callbacks.onConnectionChanged();
        this.close();
      } else {
        this.oaiErr = res.error || 'Ошибка подключения';
        this.render();
      }
    });

    q<HTMLInputElement>('cm-bridge-url')?.addEventListener('input', (e) => {
      this.bridgeInput = (e.target as HTMLInputElement).value;
    });
    q('cm-bridge-connect')?.addEventListener('click', async () => {
      this.bridgeBusy = true;
      this.bridgeErr = '';
      this.bridgeStatus = '';
      this.render();
      const res = await runtimeManager.connectLocalBridge(this.bridgeInput);
      this.bridgeBusy = false;
      if (res.ok) {
        this.bridgeStatus = '✓ DK NEURO Local Bridge подключён!';
        await this.callbacks.onConnectionChanged();
        this.close();
      } else {
        this.bridgeErr = res.error || 'Мост недоступен';
        this.render();
      }
    });

    // Agent guide controls
    this.overlayEl.querySelectorAll<HTMLButtonElement>('[data-agent-scen]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.agentScenario = btn.dataset.agentScen as 'ollama' | 'bridge' | 'api';
        this.render();
      });
    });
    q('cm-copy-agent-prompt')?.addEventListener('click', () => {
      const txt = buildPersonalizedAgentPrompt(this.profile, this.agentScenario);
      void this.copyText(txt, 'Промпт для AI-агента скопирован!');
    });
  }
}
