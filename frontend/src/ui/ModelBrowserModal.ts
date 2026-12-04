import {
  cancelModelDownload,
  deleteInstalledModel,
  fetchModelsLibrary,
  inspectRemoteModel,
  searchRemoteModels,
  startModelDownload,
} from '../api';
import type {
  LibraryModelEntry,
  ModelDownloadJob,
  ModelsLibraryResponse,
  RemoteInspectResponse,
  RemoteSearchItem,
} from '../types';

type BrowserTab = 'catalog' | 'installed' | 'hf' | 'github';
type CatalogFilter = 'all' | 'moe' | 'looped' | 'dense' | 'reasoning_code' | 'github' | 'small';
type SortKey = 'default' | 'size_asc' | 'size_desc' | 'speed_desc';

export interface ModelBrowserCallbacks {
  onSelectModelToLoad: (modelId: string, modelName: string) => Promise<void>;
  onLibraryChanged: (lib: ModelsLibraryResponse) => void;
}

export class ModelBrowserModal {
  private overlayEl: HTMLDivElement;
  private callbacks: ModelBrowserCallbacks;
  private isOpen = false;
  private tab: BrowserTab = 'catalog';
  private filter: CatalogFilter = 'all';
  private sortBy: SortKey = 'default';
  private localFilterQuery = '';

  private library: ModelsLibraryResponse | null = null;
  private selectedModelId: string | null = null;

  // Remote HF / GitHub search & inspect state
  private remoteQuery = '';
  private remoteToken = '';
  private showTokenBox = false;
  private remoteLoading = false;
  private remoteError = '';
  private remoteResults: RemoteSearchItem[] = [];
  private selectedRemoteRef: string | null = null;
  private inspectLoading = false;
  private inspectedRemote: RemoteInspectResponse | null = null;

  private switchingId: string | null = null;
  private actionFeedback = '';
  private pollTimer: number | null = null;

  constructor(callbacks: ModelBrowserCallbacks) {
    this.callbacks = callbacks;
    this.overlayEl = document.createElement('div');
    this.overlayEl.className = 'mb-overlay';
    this.overlayEl.id = 'model-browser-overlay';
    this.overlayEl.setAttribute('aria-hidden', 'true');
    document.body.appendChild(this.overlayEl);

    this.overlayEl.addEventListener('click', (e) => {
      if (e.target === this.overlayEl) this.close();
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isOpen) this.close();
    });
  }

  public getLibrary(): ModelsLibraryResponse | null {
    return this.library;
  }

  public async refreshLibrary(silent = false): Promise<ModelsLibraryResponse | null> {
    try {
      const lib = await fetchModelsLibrary();
      this.library = lib;
      if (!this.selectedModelId && lib.models.length > 0) {
        const active = lib.models.find((m) => m.active) || lib.models[0];
        this.selectedModelId = active.id;
      }
      this.callbacks.onLibraryChanged(lib);
      this.syncPolling();
      if (this.isOpen && !silent) {
        this.renderBody();
      } else if (this.isOpen && silent) {
        this.renderDynamicPanels();
      }
      return lib;
    } catch (err) {
      console.error('Failed to fetch models library', err);
      return null;
    }
  }

  public async open(initialTab: BrowserTab = 'catalog'): Promise<void> {
    this.tab = initialTab;
    this.isOpen = true;
    this.actionFeedback = '';
    this.overlayEl.classList.add('open');
    this.overlayEl.setAttribute('aria-hidden', 'false');
    this.renderShell();
    await this.refreshLibrary(false);
    this.syncPolling();
  }

  public close(): void {
    this.isOpen = false;
    this.overlayEl.classList.remove('open');
    this.overlayEl.setAttribute('aria-hidden', 'true');
    this.syncPolling();
  }

  private syncPolling(): void {
    const hasActiveDl = Boolean(this.library && this.library.active_downloads.length > 0);
    if (hasActiveDl && this.pollTimer === null) {
      this.pollTimer = window.setInterval(() => {
        this.refreshLibrary(true);
      }, 1200);
    } else if (!hasActiveDl && this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private esc(s: string): string {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private fmtCtx(n?: number): string {
    if (!n) return '—';
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(0)}M`;
    if (n >= 1000) return `${Math.round(n / 1024)}K`;
    return `${n}`;
  }

  private fmtNum(n?: number): string {
    if (!n) return '0';
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
    return `${n}`;
  }

  private fmtEta(sec: number | null): string {
    if (sec === null || sec === undefined || sec <= 0) return '';
    if (sec < 60) return `~${sec}с`;
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `~${m}м ${s}с`;
  }

  private getFilteredCatalogModels(): LibraryModelEntry[] {
    if (!this.library) return [];
    let list = [...this.library.models];
    if (this.tab === 'installed') {
      list = list.filter((m) => m.installed || Boolean(m.download && m.download.status === 'downloading'));
    } else if (this.tab === 'catalog') {
      if (this.filter === 'moe') {
        list = list.filter((m) => m.arch_family.toLowerCase().includes('moe'));
      } else if (this.filter === 'looped') {
        list = list.filter((m) => m.arch_family.toLowerCase().includes('loop'));
      } else if (this.filter === 'dense') {
        list = list.filter((m) => m.arch_family === 'Dense');
      } else if (this.filter === 'reasoning_code') {
        list = list.filter((m) => ['Reasoning', 'Code'].includes(m.arch_family) || (m.tags || []).some((t) => ['reasoning', 'code'].includes(t)));
      } else if (this.filter === 'github') {
        list = list.filter((m) => m.source === 'github' || Boolean(m.github_repo));
      } else if (this.filter === 'small') {
        list = list.filter((m) => (m.disk_gb || 0) <= 4.5);
      }
    }

    const q = this.localFilterQuery.trim().toLowerCase();
    if (q) {
      list = list.filter((m) =>
        `${m.name} ${m.publisher} ${m.repo_id} ${m.github_repo || ''} ${m.arch_family} ${(m.tags || []).join(' ')} ${m.summary || ''}`
          .toLowerCase()
          .includes(q),
      );
    }

    if (this.sortBy === 'size_asc') {
      list.sort((a, b) => (a.disk_gb || 0) - (b.disk_gb || 0));
    } else if (this.sortBy === 'size_desc') {
      list.sort((a, b) => (b.disk_gb || 0) - (a.disk_gb || 0));
    } else if (this.sortBy === 'speed_desc') {
      list.sort((a, b) => (b.est_tok_s_m4 || 0) - (a.est_tok_s_m4 || 0));
    }
    return list;
  }

  private renderShell(): void {
    this.overlayEl.innerHTML = `
      <div class="mb-modal" role="dialog" aria-label="Библиотека моделей DK NEURO">
        <div class="mb-header">
          <div class="mb-header-left">
            <span class="mb-title">БИБЛИОТЕКА МОДЕЛЕЙ · DISCOVER &amp; DOWNLOADER</span>
            <span class="mb-hw-pill" id="mb-hw-pill">Определение GPU и памяти...</span>
          </div>
          <button class="mb-close-btn" id="mb-close-btn" title="Закрыть (Esc)">✕</button>
        </div>
        <div class="mb-toolbar" id="mb-toolbar"></div>
        <div class="mb-split" id="mb-split">
          <div class="mb-list-pane" id="mb-list-pane"></div>
          <div class="mb-detail-pane" id="mb-detail-pane"></div>
        </div>
        <div class="mb-queue-tray" id="mb-queue-tray" style="display:none;"></div>
      </div>
    `;

    document.getElementById('mb-close-btn')?.addEventListener('click', () => this.close());
    this.renderBody();
  }

  private renderBody(): void {
    this.renderHardwareBar();
    this.renderToolbar();
    this.renderDynamicPanels();
  }

  private renderHardwareBar(): void {
    const hwEl = document.getElementById('mb-hw-pill');
    if (!hwEl || !this.library) return;
    const hw = this.library.hardware;
    const devColor = hw.device === 'mps' || hw.device === 'cuda' ? '#34d399' : '#fbbf24';
    hwEl.innerHTML = `
      <span style="color:${devColor};">● ${this.esc(hw.device.toUpperCase())}</span>
      <span>· ${hw.ram_total_gb} ГБ RAM</span>
      <span>· свободно ${hw.disk_free_gb} ГБ на диске</span>
    `;
  }

  private renderToolbar(): void {
    const tb = document.getElementById('mb-toolbar');
    if (!tb) return;
    const installedCount = this.library ? this.library.models.filter((m) => m.installed).length : 0;
    const catalogCount = this.library ? this.library.models.length : 0;
    const isRemoteTab = this.tab === 'hf' || this.tab === 'github';

    const searchPlaceholder =
      this.tab === 'hf'
        ? 'Поиск на Hugging Face или вставьте repo / URL (напр. Qwen/Qwen3-4B, deepseek, llama)...'
        : this.tab === 'github'
          ? 'Поиск на GitHub или вставьте URL (напр. https://github.com/QwenLM/Qwen3, allenai/OLMoE)...'
          : 'Фильтр по названию, архитектуре, тегам (MoE, Looped, 0.6B, Reasoning, GitHub)...';

    const filterRowHtml =
      this.tab === 'catalog'
        ? `
          <div class="mb-filter-row">
            <div class="mb-filter-pills">
              ${(
                [
                  ['all', 'Все'],
                  ['moe', 'MoE'],
                  ['looped', 'Looped 3×12'],
                  ['dense', 'Dense'],
                  ['reasoning_code', 'Reasoning / Code'],
                  ['github', 'GitHub'],
                  ['small', 'Быстрые ≤ 4.5 ГБ'],
                ] as Array<[CatalogFilter, string]>
              )
                .map(
                  ([k, lbl]) =>
                    `<button class="mb-chip ${this.filter === k ? 'active' : ''}" data-mb-filter="${k}">${lbl}</button>`,
                )
                .join('')}
            </div>
            <select class="mb-sort-select" id="mb-sort-select" title="Сортировка">
              <option value="default" ${this.sortBy === 'default' ? 'selected' : ''}>Сортировка: рекомендуемые</option>
              <option value="size_asc" ${this.sortBy === 'size_asc' ? 'selected' : ''}>Размер: сначала лёгкие</option>
              <option value="size_desc" ${this.sortBy === 'size_desc' ? 'selected' : ''}>Размер: сначала крупные</option>
              <option value="speed_desc" ${this.sortBy === 'speed_desc' ? 'selected' : ''}>Скорость: быстрее на M4</option>
            </select>
          </div>
        `
        : isRemoteTab
          ? `
            <div class="mb-filter-row">
              <div class="mb-filter-pills">
                <span style="font-size:10.5px;color:var(--text-muted);margin-right:4px;">Быстрый поиск:</span>
                ${(this.tab === 'hf'
                  ? ['Qwen3', 'DeepSeek-R1', 'OLMoE', 'SmolLM2', 'Phi-4', 'Mistral', 'Gemma']
                  : ['QwenLM/Qwen3', 'deepseek-ai/DeepSeek-R1', 'allenai/OLMoE', 'huggingface/smollm', 'thinking-machines-lab']
                )
                  .map((q) => `<button class="mb-chip" data-mb-quickq="${this.esc(q)}">${this.esc(q)}</button>`)
                  .join('')}
              </div>
              <button class="mb-chip ${this.showTokenBox ? 'active' : ''}" id="mb-toggle-token" title="Токен для gated/приватных репозиториев">
                🔑 Токен ${this.remoteToken ? '✓' : ''}
              </button>
            </div>
            ${
              this.showTokenBox
                ? `
                  <div class="mb-token-row">
                    <input type="password" class="mb-search-input" id="mb-token-input" value="${this.esc(this.remoteToken)}" placeholder="${
                      this.tab === 'hf'
                        ? 'Опционально: Hugging Face Token (hf_...) для закрытых/gated моделей (Llama, Gemma)...'
                        : 'Опционально: GitHub Personal Access Token (ghp_...) для приватных репозиториев...'
                    }" />
                  </div>
                `
                : ''
            }
          `
          : '';

    tb.innerHTML = `
      <div class="mb-tabs">
        <button class="mb-tab ${this.tab === 'catalog' ? 'active' : ''}" data-mb-tab="catalog">
          ✓ Проверенные (${catalogCount})
        </button>
        <button class="mb-tab ${this.tab === 'installed' ? 'active' : ''}" data-mb-tab="installed">
          ● Мои модели (${installedCount})
        </button>
        <button class="mb-tab ${this.tab === 'hf' ? 'active' : ''}" data-mb-tab="hf">
          🤗 Поиск Hugging Face
        </button>
        <button class="mb-tab ${this.tab === 'github' ? 'active' : ''}" data-mb-tab="github">
          🐙 GitHub Релизы / Репо
        </button>
      </div>
      <div class="mb-search-row">
        <input
          type="text"
          class="mb-search-input"
          id="mb-search-input"
          value="${this.esc(isRemoteTab ? this.remoteQuery : this.localFilterQuery)}"
          placeholder="${this.esc(searchPlaceholder)}"
        />
        ${
          isRemoteTab
            ? `
              <button class="mb-btn primary" id="mb-btn-search">${this.remoteLoading ? 'Поиск...' : 'Найти'}</button>
              <button class="mb-btn" id="mb-btn-inspect" title="Проверить конкретный repo_id или URL (config.json и размеры файлов)">Проверить URL/Repo</button>
            `
            : `<button class="mb-btn" id="mb-btn-refresh" title="Пересканировать папку checkpoints/">↻ Обновить</button>`
        }
      </div>
      ${filterRowHtml}
    `;

    tb.querySelectorAll<HTMLButtonElement>('[data-mb-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.mbTab as BrowserTab;
        if (next === this.tab) return;
        this.tab = next;
        this.actionFeedback = '';
        this.renderBody();
      });
    });

    tb.querySelectorAll<HTMLButtonElement>('[data-mb-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.filter = btn.dataset.mbFilter as CatalogFilter;
        this.renderToolbar();
        this.renderDynamicPanels();
      });
    });

    document.getElementById('mb-sort-select')?.addEventListener('change', (e) => {
      this.sortBy = (e.target as HTMLSelectElement).value as SortKey;
      this.renderDynamicPanels();
    });

    const inp = document.getElementById('mb-search-input') as HTMLInputElement | null;
    if (isRemoteTab) {
      inp?.addEventListener('input', () => {
        this.remoteQuery = inp.value;
      });
      inp?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          const val = inp.value.trim();
          if (!val) return;
          if (val.includes('/') || val.startsWith('http')) {
            this.runRemoteInspect(val, this.tab === 'github' ? 'github' : 'auto');
          } else {
            this.runRemoteSearch(val, this.tab === 'github' ? 'github' : 'hf');
          }
        }
      });
      document.getElementById('mb-btn-search')?.addEventListener('click', () => {
        const val = inp?.value.trim() || '';
        if (val) this.runRemoteSearch(val, this.tab === 'github' ? 'github' : 'hf');
      });
      document.getElementById('mb-btn-inspect')?.addEventListener('click', () => {
        const val = inp?.value.trim() || '';
        if (val) this.runRemoteInspect(val, this.tab === 'github' ? 'github' : 'auto');
      });
      tb.querySelectorAll<HTMLButtonElement>('[data-mb-quickq]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const q = btn.dataset.mbQuickq || '';
          this.remoteQuery = q;
          if (inp) inp.value = q;
          if (q.includes('/')) {
            this.runRemoteInspect(q, this.tab === 'github' ? 'github' : 'auto');
          } else {
            this.runRemoteSearch(q, this.tab === 'github' ? 'github' : 'hf');
          }
        });
      });
      document.getElementById('mb-toggle-token')?.addEventListener('click', () => {
        this.showTokenBox = !this.showTokenBox;
        this.renderToolbar();
      });
      const tokInp = document.getElementById('mb-token-input') as HTMLInputElement | null;
      tokInp?.addEventListener('input', () => {
        this.remoteToken = tokInp.value.trim();
      });
    } else {
      inp?.addEventListener('input', () => {
        this.localFilterQuery = inp.value;
        this.renderDynamicPanels();
      });
      document.getElementById('mb-btn-refresh')?.addEventListener('click', () => {
        this.refreshLibrary(false);
      });
    }
  }

  private async runRemoteSearch(q: string, source: 'hf' | 'github'): Promise<void> {
    this.remoteLoading = true;
    this.remoteError = '';
    this.renderToolbar();
    this.renderDynamicPanels();
    try {
      const res = await searchRemoteModels(q, source);
      this.remoteResults = res.results || [];
      this.remoteError = res.error || '';
      if (this.remoteResults.length > 0) {
        this.selectedRemoteRef = this.remoteResults[0].repo_id;
        this.runRemoteInspect(this.remoteResults[0].repo_id, source);
      }
    } catch (err) {
      this.remoteError = String(err);
      this.remoteResults = [];
    } finally {
      this.remoteLoading = false;
      this.renderToolbar();
      this.renderDynamicPanels();
    }
  }

  private async runRemoteInspect(ref: string, source: 'auto' | 'hf' | 'github'): Promise<void> {
    this.selectedRemoteRef = ref;
    this.inspectLoading = true;
    this.inspectedRemote = null;
    this.renderDynamicPanels();
    try {
      this.inspectedRemote = await inspectRemoteModel(ref, source, this.remoteToken || undefined);
    } catch (err) {
      this.inspectedRemote = {
        source: source === 'github' ? 'github' : 'hf',
        compatible: false,
        compat_note: `Ошибка проверки: ${String(err)}`,
      };
    } finally {
      this.inspectLoading = false;
      this.renderDynamicPanels();
    }
  }

  private renderDynamicPanels(): void {
    this.renderHardwareBar();
    this.renderListPane();
    this.renderDetailPane();
    this.renderQueueTray();
  }

  private renderListPane(): void {
    const pane = document.getElementById('mb-list-pane');
    if (!pane) return;

    if (this.tab === 'hf' || this.tab === 'github') {
      if (this.remoteLoading) {
        pane.innerHTML = `<div class="mb-empty">⚡ Поиск моделей на ${this.tab === 'hf' ? 'Hugging Face Hub' : 'GitHub'}...</div>`;
        return;
      }
      if (this.remoteError) {
        pane.innerHTML = `<div class="mb-empty" style="color:#fda4af;">Ошибка поиска: ${this.esc(this.remoteError)}</div>`;
        return;
      }
      if (this.remoteResults.length === 0) {
        pane.innerHTML = `
          <div class="mb-empty">
            <div style="color:#e2e8f0;font-weight:600;margin-bottom:6px;">
              ${this.tab === 'hf' ? '🤗 Поиск по Hugging Face Hub' : '🐙 Поиск репозиториев и релизов GitHub'}
            </div>
            Введите запрос (например <code>Qwen3</code>, <code>OLMoE</code>, <code>DeepSeek</code>) или вставьте прямую ссылку / <code>owner/repo</code> и нажмите <strong>«Проверить URL/Repo»</strong>.
          </div>
        `;
        return;
      }

      pane.innerHTML = this.remoteResults
        .map((r) => {
          const isSel = this.selectedRemoteRef === r.repo_id;
          const statStr =
            r.source === 'hf'
              ? `↓ ${this.fmtNum(r.downloads)} · ♥ ${this.fmtNum(r.likes)}`
              : `★ ${this.fmtNum(r.stars)}${r.license ? ` · ${this.esc(r.license)}` : ''}`;
          return `
            <div class="mb-row ${isSel ? 'selected' : ''}" data-remote-ref="${this.esc(r.repo_id)}" data-remote-src="${r.source}">
              <div class="mb-row-top">
                <span class="mb-row-name">${this.esc(r.name)}</span>
                <span class="mb-src-pill ${r.source}">${r.source === 'hf' ? 'HF' : 'GH'}</span>
              </div>
              <div class="mb-row-pub">${this.esc(r.publisher)} · ${statStr}</div>
              <div class="mb-row-meta">
                ${r.has_safetensors ? '<span class="mb-tag ok">safetensors</span>' : ''}
                ${r.gated ? '<span class="mb-tag warn">🔒 gated</span>' : ''}
                ${r.description ? `<span class="mb-row-desc">${this.esc(r.description.slice(0, 74))}</span>` : ''}
              </div>
            </div>
          `;
        })
        .join('');

      pane.querySelectorAll<HTMLElement>('[data-remote-ref]').forEach((el) => {
        el.addEventListener('click', () => {
          const ref = el.dataset.remoteRef || '';
          const src = (el.dataset.remoteSrc as 'hf' | 'github') || 'hf';
          this.runRemoteInspect(ref, src);
        });
      });
      return;
    }

    const models = this.getFilteredCatalogModels();
    if (models.length === 0) {
      pane.innerHTML = `<div class="mb-empty">По вашему фильтру модели не найдены.</div>`;
      return;
    }
    if (!models.some((m) => m.id === this.selectedModelId)) {
      this.selectedModelId = models[0].id;
    }

    pane.innerHTML = models
      .map((m) => {
        const isSel = m.id === this.selectedModelId;
        const dl = m.download;
        const isDl = dl && ['queued', 'downloading', 'verifying'].includes(dl.status);
        const pStr = m.params_total_b
          ? m.params_active_b && m.params_active_b < m.params_total_b
            ? `${m.params_total_b}B / ${m.params_active_b}B акт.`
            : `${m.params_total_b}B`
          : '—';
        const statusHtml = m.active
          ? `<span class="mb-status active">● Активна</span>`
          : isDl
            ? `<span class="mb-status dl">⬇ ${dl.pct}%</span>`
            : m.installed
              ? `<span class="mb-status ready">✓ На диске</span>`
              : `<span class="mb-status avail">${m.disk_gb ? `${m.disk_gb.toFixed(1)} ГБ` : 'Скачать'}</span>`;

        const fitColor =
          m.fit.level === 'optimal' ? '#34d399' : m.fit.level === 'tight' ? '#fbbf24' : '#fb7185';
        return `
          <div class="mb-row ${isSel ? 'selected' : ''}" data-model-id="${this.esc(m.id)}">
            <div class="mb-row-top">
              <span class="mb-row-name">
                ${m.verified ? '<span class="mb-ver" title="Проверенная модель">✓</span>' : ''}
                ${this.esc(m.name)}
              </span>
              ${statusHtml}
            </div>
            <div class="mb-row-pub">${this.esc(m.publisher)} · ${pStr} · ${m.layers ? `${m.layers}L` : ''}</div>
            <div class="mb-row-meta">
              <span class="mb-src-pill ${m.source}">${m.source === 'hf' ? 'HF' : m.source === 'github' ? 'GitHub' : 'Local'}</span>
              <span class="mb-tag arch">${this.esc(m.arch_family)}</span>
              ${m.n_experts ? `<span class="mb-tag">${m.n_experts}E Top-${m.top_k_experts}</span>` : ''}
              <span class="mb-fit-dot" style="color:${fitColor};" title="${this.esc(m.fit.label)}">●</span>
              ${m.est_tok_s_m4 ? `<span class="mb-row-spd">~${m.est_tok_s_m4} t/s</span>` : ''}
            </div>
            ${
              isDl
                ? `<div class="mb-mini-bar"><div class="mb-mini-fill" style="width:${dl.pct}%;"></div></div>`
                : ''
            }
          </div>
        `;
      })
      .join('');

    pane.querySelectorAll<HTMLElement>('[data-model-id]').forEach((el) => {
      el.addEventListener('click', () => {
        this.selectedModelId = el.dataset.modelId || null;
        this.actionFeedback = '';
        this.renderListPane();
        this.renderDetailPane();
      });
    });
  }

  private renderDetailPane(): void {
    const pane = document.getElementById('mb-detail-pane');
    if (!pane) return;

    if (this.tab === 'hf' || this.tab === 'github') {
      this.renderRemoteDetail(pane);
      return;
    }

    const m = this.library?.models.find((x) => x.id === this.selectedModelId);
    if (!m) {
      pane.innerHTML = `<div class="mb-empty">Выберите модель слева, чтобы посмотреть характеристики и скачать.</div>`;
      return;
    }

    const dl = m.download;
    const isDl = dl && ['queued', 'downloading', 'verifying'].includes(dl.status);
    const isSwitchingThis = this.switchingId === m.id;
    const fitCls = m.fit.level;
    const gqaStr =
      m.n_heads && m.n_kv_heads
        ? m.n_heads === m.n_kv_heads
          ? `MHA ${m.n_heads}Q / ${m.n_kv_heads}KV`
          : `GQA ${m.n_heads}Q → ${m.n_kv_heads}KV (${Math.round(m.n_heads / m.n_kv_heads)}×)`
        : '—';
    const expStr = m.n_experts
      ? `${m.n_experts} экспертов (Top-${m.top_k_experts})`
      : `Dense SwiGLU (${m.d_ff || '—'}D)`;
    const layersStr = m.physical_layers
      ? `${m.physical_layers} физ. → ${m.layers} лог. (3×12)`
      : m.layers
        ? `${m.layers} слоёв`
        : '—';
    const paramsStr = m.params_total_b
      ? m.params_effective_b
        ? `${m.params_total_b}B (${m.params_active_b}B акт. → ${m.params_effective_b}B выч.)`
        : m.params_active_b && m.params_active_b < m.params_total_b
          ? `${m.params_total_b}B всего / ${m.params_active_b}B акт.`
          : `${m.params_total_b}B Dense`
      : 'Авто из config.json';

    const actionsHtml = m.active
      ? `
        <div class="mb-action-bar">
          <div class="mb-active-banner">● Модель сейчас активна в 3D-лаборатории</div>
        </div>
      `
      : m.installed
        ? `
          <div class="mb-action-bar">
            <button class="mb-btn primary lg" id="mb-act-load" ${isSwitchingThis ? 'disabled' : ''}>
              ${isSwitchingThis ? '⚡ Загрузка весов в Metal GPU (~10–30с)...' : '▶ Подключить в 3D-лабораторию'}
            </button>
            <button class="mb-btn danger" id="mb-act-delete" ${isSwitchingThis ? 'disabled' : ''}>🗑 Удалить веса (${(m.disk_used_gb || m.disk_gb).toFixed(1)} ГБ)</button>
          </div>
        `
        : isDl && dl
          ? `
            <div class="mb-dl-box">
              <div class="mb-dl-head">
                <span>⬇ Скачивание: <strong>${dl.pct}%</strong> (${dl.gb_done.toFixed(2)} / ${dl.gb_total.toFixed(2)} ГБ)</span>
                <span style="color:#7dd3fc;">${dl.speed_mbps.toFixed(1)} МБ/с ${this.fmtEta(dl.eta_sec)}</span>
              </div>
              <div class="mb-dl-bar"><div class="mb-dl-fill" style="width:${dl.pct}%;"></div></div>
              <div class="mb-dl-sub">
                <span>${this.esc(dl.current_file)} (${dl.files_done}/${dl.files_total} файлов)</span>
                <button class="mb-btn danger sm" id="mb-act-cancel">■ Отменить</button>
              </div>
            </div>
          `
          : `
            <div class="mb-action-bar">
              <button class="mb-btn primary lg" id="mb-act-download">
                ⬇ Скачать модель (${m.disk_gb ? `${m.disk_gb.toFixed(2)} ГБ` : 'проверить'})
              </button>
              ${
                dl?.status === 'error'
                  ? `<span style="color:#fda4af;font-size:11px;">Ошибка: ${this.esc(dl.error || '')}</span>`
                  : ''
              }
            </div>
          `;

    pane.innerHTML = `
      <div class="mb-detail-head">
        <div>
          <div class="mb-detail-pub">
            ${this.esc(m.publisher)}
            ${m.verified ? '<span class="mb-badge-ver">✓ Проверена для 3D</span>' : '<span class="mb-badge-cust">Пользовательская</span>'}
            <span class="mb-badge-lic">${this.esc(m.license || 'Open')}</span>
          </div>
          <h2 class="mb-detail-title">${this.esc(m.name)}</h2>
          <div class="mb-detail-links">
            ${m.hf_url ? `<a href="${this.esc(m.hf_url)}" target="_blank" rel="noopener">🤗 ${this.esc(m.repo_id)} ↗</a>` : ''}
            ${m.github_url ? `<a href="${this.esc(m.github_url)}" target="_blank" rel="noopener">🐙 github.com/${this.esc(m.github_repo || '')} ↗</a>` : ''}
          </div>
        </div>
        <div class="mb-fit-card ${fitCls}">
          <div class="mb-fit-title">${this.esc(m.fit.label)}</div>
          <div class="mb-fit-sub">~${(m.ram_gb || m.disk_gb * 1.12).toFixed(1)} ГБ RAM · ${m.disk_gb.toFixed(2)} ГБ диск</div>
        </div>
      </div>

      <p class="mb-detail-summary">${this.esc(m.summary || '')}</p>

      ${actionsHtml}
      ${this.actionFeedback ? `<div class="mb-feedback">${this.esc(this.actionFeedback)}</div>` : ''}

      <div class="mb-section-cap">АРХИТЕКТУРА И ХАРАКТЕРИСТИКИ</div>
      <div class="mb-specs-grid">
        <div class="mb-spec-cell"><span>Параметры</span><strong>${this.esc(paramsStr)}</strong></div>
        <div class="mb-spec-cell"><span>Слои</span><strong>${this.esc(layersStr)}</strong></div>
        <div class="mb-spec-cell"><span>Внимание</span><strong>${this.esc(gqaStr)}</strong></div>
        <div class="mb-spec-cell"><span>FFN / Эксперты</span><strong>${this.esc(expStr)}</strong></div>
        <div class="mb-spec-cell"><span>Размерность</span><strong>d=${m.d_model || '—'} · ff=${m.d_ff || '—'}</strong></div>
        <div class="mb-spec-cell"><span>Контекст / Словарь</span><strong>${this.fmtCtx(m.context_len)} · V=${this.fmtNum(m.vocab_size)}</strong></div>
        <div class="mb-spec-cell"><span>Формат весов</span><strong>${this.esc(m.format || 'Safetensors')}</strong></div>
        <div class="mb-spec-cell"><span>Оценка на M4 GPU</span><strong>${m.est_tok_s_m4 ? `~${m.est_tok_s_m4} tok/s` : 'Авто'}</strong></div>
      </div>

      <div class="mb-section-cap">ПОДДЕРЖКА 3D-ВИЗУАЛИЗАЦИИ DK NEURO</div>
      <div class="mb-feat-chips">
        ${(m.features_3d || ['Attention', 'Logit Lens', 'Sampling', 'KV-Cache']).map((f) => `<span class="mb-feat-chip">✓ ${this.esc(f)}</span>`).join('')}
      </div>

      ${
        m.installed
          ? `<div class="mb-local-path">📂 ${this.esc(m.local_path)}</div>`
          : ''
      }
    `;

    document.getElementById('mb-act-download')?.addEventListener('click', async () => {
      this.actionFeedback = 'Запуск 6-поточного загрузчика...';
      this.renderDetailPane();
      const res = await startModelDownload({
        model_id: m.id,
        source: m.source,
        repo_id: m.repo_id,
        token: this.remoteToken || undefined,
      });
      this.actionFeedback = res.message || (res.status === 'started' ? '' : `Статус: ${res.status}`);
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-act-cancel')?.addEventListener('click', async () => {
      await cancelModelDownload(m.id);
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-act-load')?.addEventListener('click', async () => {
      this.switchingId = m.id;
      this.actionFeedback = '';
      this.renderDetailPane();
      try {
        await this.callbacks.onSelectModelToLoad(m.id, m.name);
        await this.refreshLibrary(false);
        this.close();
      } catch (err) {
        this.actionFeedback = `Ошибка подключения: ${String(err)}`;
      } finally {
        this.switchingId = null;
        if (this.isOpen) this.renderDetailPane();
      }
    });

    document.getElementById('mb-act-delete')?.addEventListener('click', async () => {
      if (!window.confirm(`Удалить скачанные веса «${m.name}» с диска (${(m.disk_used_gb || m.disk_gb).toFixed(1)} ГБ)?`)) {
        return;
      }
      const res = await deleteInstalledModel(m.id);
      this.actionFeedback =
        res.status === 'deleted'
          ? `Удалено, освобождено ${res.freed_gb ?? 0} ГБ.`
          : res.message || 'Не удалось удалить.';
      await this.refreshLibrary(false);
    });
  }

  private renderRemoteDetail(pane: HTMLElement): void {
    if (this.inspectLoading) {
      pane.innerHTML = `<div class="mb-empty">🔍 Чтение config.json, списка файлов и размеров с ${this.tab === 'github' ? 'GitHub' : 'Hugging Face'}...</div>`;
      return;
    }
    const r = this.inspectedRemote;
    if (!r) {
      pane.innerHTML = `
        <div class="mb-empty">
          <div style="color:#e2e8f0;font-weight:600;margin-bottom:6px;">Инспектор моделей перед скачиванием</div>
          Выберите модель из результатов слева или вставьте любой адрес <code>owner/repo</code> / URL Hugging Face / GitHub сверху и нажмите <strong>«Проверить URL/Repo»</strong>.
        </div>
      `;
      return;
    }

    const fit = r.fit || { level: 'optimal', label: 'Проверка памяти' };
    const existingMatch = this.library?.models.find(
      (m) => m.repo_id.toLowerCase() === (r.repo_id || '').toLowerCase() || m.id === r.id,
    );
    const activeDl = existingMatch?.download;
    const isDl = activeDl && ['queued', 'downloading', 'verifying'].includes(activeDl.status);

    const linkedHtml =
      r.linked_hf_repos && r.linked_hf_repos.length > 0
        ? `
          <div class="mb-section-cap">ОФИЦИАЛЬНЫЕ ЧЕКПОИНТЫ ИЗ README GITHUB (${r.linked_hf_repos.length})</div>
          <div class="mb-linked-list">
            ${r.linked_hf_repos
              .map(
                (hfId) => `
                  <button class="mb-linked-btn" data-inspect-linked="${this.esc(hfId)}">
                    <span>🤗 ${this.esc(hfId)}</span>
                    <span style="color:#7dd3fc;">Проверить и скачать →</span>
                  </button>
                `,
              )
              .join('')}
          </div>
        `
        : '';

    const filesHtml =
      r.files && r.files.length > 0
        ? `
          <div class="mb-section-cap">ФАЙЛЫ ДЛЯ СКАЧИВАНИЯ (${r.files.length} шт. · ${(r.disk_gb || 0).toFixed(2)} ГБ)</div>
          <div class="mb-files-list">
            ${r.files
              .slice(0, 14)
              .map(
                (f) => `
                  <div class="mb-file-row">
                    <span>${this.esc(f.filename)}</span>
                    <span>${f.size_mb >= 1024 ? `${(f.size_mb / 1024).toFixed(2)} ГБ` : `${f.size_mb.toFixed(1)} МБ`}</span>
                  </div>
                `,
              )
              .join('')}
            ${r.files.length > 14 ? `<div class="mb-file-row" style="color:var(--text-muted);">...и ещё ${r.files.length - 14} файлов</div>` : ''}
          </div>
        `
        : '';

    pane.innerHTML = `
      <div class="mb-detail-head">
        <div>
          <div class="mb-detail-pub">
            ${this.esc(r.publisher || '')}
            <span class="mb-src-pill ${r.source}">${r.source === 'hf' ? 'Hugging Face' : 'GitHub'}</span>
            ${r.license ? `<span class="mb-badge-lic">${this.esc(r.license)}</span>` : ''}
            ${r.gated ? `<span class="mb-tag warn">🔒 Gated (нужен HF Token)</span>` : ''}
          </div>
          <h2 class="mb-detail-title">${this.esc(r.name || r.repo_id || 'Модель')}</h2>
          ${r.url ? `<div class="mb-detail-links"><a href="${this.esc(r.url)}" target="_blank" rel="noopener">${this.esc(r.url)} ↗</a></div>` : ''}
        </div>
        ${
          r.disk_gb
            ? `
              <div class="mb-fit-card ${fit.level}">
                <div class="mb-fit-title">${this.esc(fit.label)}</div>
                <div class="mb-fit-sub">~${(r.ram_gb || r.disk_gb * 1.12).toFixed(1)} ГБ RAM · ${r.disk_gb.toFixed(2)} ГБ диск</div>
              </div>
            `
            : ''
        }
      </div>

      <div class="mb-compat-banner ${r.compatible ? 'ok' : 'warn'}">
        ${r.compatible ? '✓' : '⚠'} ${this.esc(r.compat_note)}
      </div>

      ${r.description ? `<p class="mb-detail-summary">${this.esc(r.description)}</p>` : ''}

      <div class="mb-action-bar">
        ${
          existingMatch?.installed
            ? `<button class="mb-btn primary lg" id="mb-remote-load">▶ Уже скачана — подключить в 3D</button>`
            : isDl && activeDl
              ? `<span class="mb-status dl">⬇ Скачивается: ${activeDl.pct}% (${activeDl.speed_mbps.toFixed(1)} МБ/с)</span>`
              : r.compatible
                ? `<button class="mb-btn primary lg" id="mb-remote-download">⬇ Скачать в библиотеку (${(r.disk_gb || 0).toFixed(2)} ГБ)</button>`
                : ''
        }
      </div>
      ${this.actionFeedback ? `<div class="mb-feedback">${this.esc(this.actionFeedback)}</div>` : ''}

      ${
        r.layers || r.d_model
          ? `
            <div class="mb-section-cap">ИЗВЛЕЧЕНО ИЗ CONFIG.JSON</div>
            <div class="mb-specs-grid">
              <div class="mb-spec-cell"><span>Архитектура</span><strong>${this.esc(r.arch_family || r.model_type || '—')}</strong></div>
              <div class="mb-spec-cell"><span>Параметры</span><strong>${r.params_total_b ? `~${r.params_total_b}B` : '—'}</strong></div>
              <div class="mb-spec-cell"><span>Слои</span><strong>${r.layers || '—'}</strong></div>
              <div class="mb-spec-cell"><span>Внимание</span><strong>${r.n_heads ? `${r.n_heads}Q / ${r.n_kv_heads || r.n_heads}KV` : '—'}</strong></div>
              <div class="mb-spec-cell"><span>d_model / d_ff</span><strong>${r.d_model || '—'} / ${r.d_ff || '—'}</strong></div>
              <div class="mb-spec-cell"><span>Эксперты</span><strong>${r.n_experts ? `${r.n_experts}E Top-${r.top_k_experts}` : 'Dense'}</strong></div>
              <div class="mb-spec-cell"><span>Контекст</span><strong>${this.fmtCtx(r.context_len)}</strong></div>
              <div class="mb-spec-cell"><span>Словарь</span><strong>${this.fmtNum(r.vocab_size)}</strong></div>
            </div>
          `
          : ''
      }

      ${linkedHtml}
      ${filesHtml}
    `;

    document.getElementById('mb-remote-download')?.addEventListener('click', async () => {
      if (!r.repo_id) return;
      this.actionFeedback = 'Запуск скачивания...';
      this.renderDetailPane();
      const res = await startModelDownload({
        model_id: r.id,
        source: r.source,
        repo_id: r.repo_id,
        token: this.remoteToken || undefined,
      });
      this.actionFeedback = res.message || (res.status === 'started' ? 'Загрузка запущена в фоне — следите в панели снизу.' : res.status);
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-remote-load')?.addEventListener('click', async () => {
      if (!existingMatch) return;
      await this.callbacks.onSelectModelToLoad(existingMatch.id, existingMatch.name);
      await this.refreshLibrary(false);
      this.close();
    });

    pane.querySelectorAll<HTMLButtonElement>('[data-inspect-linked]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const hfId = btn.dataset.inspectLinked || '';
        if (hfId) this.runRemoteInspect(hfId, 'hf');
      });
    });
  }

  private renderQueueTray(): void {
    const tray = document.getElementById('mb-queue-tray');
    if (!tray || !this.library) return;
    const jobs: ModelDownloadJob[] = this.library.models
      .map((m) => m.download)
      .filter((j): j is ModelDownloadJob => Boolean(j));
    if (jobs.length === 0) {
      tray.style.display = 'none';
      return;
    }
    tray.style.display = '';
    tray.innerHTML = `
      <div class="mb-tray-title">ЗАГРУЗКИ (${jobs.length})</div>
      <div class="mb-tray-list">
        ${jobs
          .map(
            (j) => `
              <div class="mb-tray-item">
                <div class="mb-tray-info">
                  <span class="mb-tray-name">${this.esc(j.name)}</span>
                  <span class="mb-tray-meta">
                    ${
                      j.status === 'downloading' || j.status === 'verifying' || j.status === 'queued'
                        ? `${j.pct}% · ${j.gb_done.toFixed(2)}/${j.gb_total.toFixed(2)} ГБ · ${j.speed_mbps.toFixed(1)} МБ/с ${this.fmtEta(j.eta_sec)} · ${this.esc(j.current_file)}`
                        : j.status === 'ready'
                          ? `✓ Готово (${j.gb_done.toFixed(2)} ГБ)`
                          : j.status === 'cancelled'
                            ? 'Отменено'
                            : `Ошибка: ${this.esc(j.error || '')}`
                    }
                  </span>
                </div>
                <div class="mb-tray-actions">
                  ${
                    ['queued', 'downloading', 'verifying'].includes(j.status)
                      ? `<button class="mb-btn danger sm" data-tray-cancel="${this.esc(j.model_id)}">■</button>`
                      : j.status === 'ready'
                        ? `<button class="mb-btn primary sm" data-tray-load="${this.esc(j.model_id)}" data-tray-name="${this.esc(j.name)}">▶ Подключить</button>`
                        : ''
                  }
                </div>
              </div>
            `,
          )
          .join('')}
      </div>
    `;

    tray.querySelectorAll<HTMLButtonElement>('[data-tray-cancel]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const mid = btn.dataset.trayCancel || '';
        if (mid) {
          await cancelModelDownload(mid);
          await this.refreshLibrary(false);
        }
      });
    });
    tray.querySelectorAll<HTMLButtonElement>('[data-tray-load]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const mid = btn.dataset.trayLoad || '';
        const nm = btn.dataset.trayName || mid;
        if (mid) {
          await this.callbacks.onSelectModelToLoad(mid, nm);
          await this.refreshLibrary(false);
          this.close();
        }
      });
    });
  }
}
