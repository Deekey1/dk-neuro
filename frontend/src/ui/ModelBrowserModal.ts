import { tr } from '../i18n/i18n';
import {
  cancelModelDownload,
  deleteInstalledModel,
  ensureModelMmproj,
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
type CatalogFilter = 'all' | 'gguf' | 'moe' | 'looped' | 'dense' | 'reasoning_code' | 'github' | 'small';
type SortKey = 'default' | 'size_asc' | 'size_desc' | 'speed_desc';

export interface ModelBrowserCallbacks {
  onSelectModelToLoad: (modelId: string, modelName: string) => Promise<void>;
  onUnloadModel: () => Promise<void>;
  onLibraryChanged: (lib: ModelsLibraryResponse) => void;
}

const EJECT_SVG = `<svg class="eject-ico" viewBox="0 0 12 12" width="10" height="10" aria-hidden="true"><path d="M6 2L11 7.2H1L6 2ZM1 9H11V10.5H1V9Z" fill="currentColor"/></svg>`;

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

  // Bottom multi-download tray state
  private trayExpanded = true;
  private dismissedJobs = new Set<string>();

  private switchingId: string | null = null;
  private unloading = false;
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
      // Re-show any job if it started downloading again
      for (const m of lib.models) {
        if (m.download && ['queued', 'downloading', 'verifying'].includes(m.download.status)) {
          this.dismissedJobs.delete(m.id);
        }
      }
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
    if (sec < 60) return `${sec}с`;
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${m}м ${s}с`;
  }

  private getFilteredCatalogModels(): LibraryModelEntry[] {
    if (!this.library) return [];
    let list = [...this.library.models];
    if (this.tab === 'installed') {
      list = list.filter((m) => m.installed || Boolean(m.download && m.download.status === 'downloading'));
    } else if (this.tab === 'catalog') {
      if (this.filter === 'gguf') {
        list = list.filter(
          (m) => m.engine_type === 'gguf' || (m.format || '').toLowerCase().includes('gguf') || (m.tags || []).includes('gguf'),
        );
      } else if (this.filter === 'moe') {
        list = list.filter((m) => m.arch_family.toLowerCase().includes('moe'));
      } else if (this.filter === 'looped') {
        list = list.filter((m) => m.arch_family.toLowerCase().includes('loop'));
      } else if (this.filter === 'dense') {
        list = list.filter((m) => m.arch_family === 'Dense');
      } else if (this.filter === 'reasoning_code') {
        list = list.filter(
          (m) =>
            ['Reasoning', 'Code'].includes(m.arch_family) ||
            (m.tags || []).some((t) => ['reasoning', 'code'].includes(t)),
        );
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
            <span class="mb-title">МОДЕЛИ</span>
            <span class="mb-hw-meta" id="mb-hw-pill">—</span>
          </div>
          <button class="mb-close-btn" id="mb-close-btn" title="Закрыть (Esc)">×</button>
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
    hwEl.textContent = `${hw.device.toUpperCase()} · ${hw.ram_total_gb} ГБ RAM · ${hw.disk_free_gb} ГБ свободно`;
  }

  private renderToolbar(): void {
    const tb = document.getElementById('mb-toolbar');
    if (!tb) return;
    const installedCount = this.library ? this.library.models.filter((m) => m.installed).length : 0;
    const catalogCount = this.library ? this.library.models.length : 0;
    const isRemoteTab = this.tab === 'hf' || this.tab === 'github';

    const searchPlaceholder =
      this.tab === 'hf'
        ? 'Поиск на Hugging Face или repo / URL (например Qwen/Qwen3-4B)...'
        : this.tab === 'github'
          ? 'Поиск на GitHub или URL (например github.com/QwenLM/Qwen3)...'
          : 'Фильтр по названию, архитектуре или тегам...';

    const subRowHtml =
      this.tab === 'catalog'
        ? `
          <div class="mb-subbar">
            <div class="mb-filters">
              ${(
                [
                  ['all', 'Все'],
                  ['gguf', 'GGUF'],
                  ['moe', 'MoE'],
                  ['looped', 'Looped'],
                  ['dense', 'Dense'],
                  ['reasoning_code', 'Reasoning / Code'],
                  ['github', 'GitHub'],
                  ['small', '≤ 4.5 ГБ'],
                ] as Array<[CatalogFilter, string]>
              )
                .map(
                  ([k, lbl]) =>
                    `<button class="mb-filter-link ${this.filter === k ? 'active' : ''}" data-mb-filter="${k}">${lbl}</button>`,
                )
                .join('')}
            </div>
            <select class="mb-sort-select" id="mb-sort-select" title="Сортировка">
              <option value="default" ${this.sortBy === 'default' ? 'selected' : ''}>Рекомендуемые</option>
              <option value="size_asc" ${this.sortBy === 'size_asc' ? 'selected' : ''}>Размер ↑</option>
              <option value="size_desc" ${this.sortBy === 'size_desc' ? 'selected' : ''}>Размер ↓</option>
              <option value="speed_desc" ${this.sortBy === 'speed_desc' ? 'selected' : ''}>Скорость ↓</option>
            </select>
          </div>
        `
        : isRemoteTab
          ? `
            <div class="mb-subbar">
              <div class="mb-filters">
                ${(this.tab === 'hf'
                  ? ['unsloth/Qwen4-35B-A3B-GGUF', 'Qwen3', 'DeepSeek-R1', 'OLMoE', 'SmolLM2', 'Phi-4']
                  : ['QwenLM/Qwen3', 'deepseek-ai/DeepSeek-R1', 'allenai/OLMoE', 'huggingface/smollm']
                )
                  .map((q) => `<button class="mb-filter-link" data-mb-quickq="${this.esc(q)}">${this.esc(q)}</button>`)
                  .join('')}
              </div>
              <button class="mb-filter-link ${this.showTokenBox ? 'active' : ''}" id="mb-toggle-token">
                Токен${this.remoteToken ? ' (задан)' : ''}
              </button>
            </div>
            ${
              this.showTokenBox
                ? `
                  <div class="mb-token-row">
                    <input type="password" class="mb-search-input" id="mb-token-input" value="${this.esc(this.remoteToken)}" placeholder="${
                      this.tab === 'hf'
                        ? 'Hugging Face Token (hf_...) для закрытых/gated моделей...'
                        : 'GitHub Token (ghp_...) для приватных репозиториев...'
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
          Каталог <span class="mb-tab-cnt">${catalogCount}</span>
        </button>
        <button class="mb-tab ${this.tab === 'installed' ? 'active' : ''}" data-mb-tab="installed">
          Скачанные <span class="mb-tab-cnt">${installedCount}</span>
        </button>
        <button class="mb-tab ${this.tab === 'hf' ? 'active' : ''}" data-mb-tab="hf">
          Hugging Face
        </button>
        <button class="mb-tab ${this.tab === 'github' ? 'active' : ''}" data-mb-tab="github">
          GitHub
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
              <button class="mb-btn" id="mb-btn-inspect">Проверить</button>
            `
            : `<button class="mb-btn" id="mb-btn-refresh">Обновить</button>`
        }
      </div>
      ${subRowHtml}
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

  private async runRemoteInspect(ref: string, source: 'auto' | 'hf' | 'github', quant?: string): Promise<void> {
    this.selectedRemoteRef = ref;
    this.inspectLoading = true;
    if (!quant) this.inspectedRemote = null;
    this.renderDynamicPanels();
    try {
      this.inspectedRemote = await inspectRemoteModel(ref, source, this.remoteToken || undefined, quant);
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
        pane.innerHTML = `<div class="mb-empty">Поиск на ${this.tab === 'hf' ? 'Hugging Face' : 'GitHub'}...</div>`;
        return;
      }
      if (this.remoteError) {
        pane.innerHTML = `<div class="mb-empty mb-text-err">Ошибка: ${this.esc(this.remoteError)}</div>`;
        return;
      }
      if (this.remoteResults.length === 0) {
        pane.innerHTML = `
          <div class="mb-empty">
            Введите название модели или вставьте <code>owner/repo</code> / URL и нажмите «Проверить».
          </div>
        `;
        return;
      }

      pane.innerHTML = this.remoteResults
        .map((r) => {
          const isSel = this.selectedRemoteRef === r.repo_id;
          const stat =
            r.source === 'hf'
              ? `${this.fmtNum(r.downloads)} скач.${r.gated ? ' · gated' : ''}`
              : `${this.fmtNum(r.stars)} stars${r.license ? ` · ${this.esc(r.license)}` : ''}`;
          return `
            <div class="mb-row ${isSel ? 'selected' : ''}" data-remote-ref="${this.esc(r.repo_id)}" data-remote-src="${r.source}">
              <div class="mb-row-line1">
                <span class="mb-row-name">${this.esc(r.name)}</span>
                <span class="mb-row-state">${r.has_gguf ? '<span class="c-gguf">GGUF</span>' : r.source === 'hf' ? 'HF' : 'GH'}</span>
              </div>
              <div class="mb-row-line2">${this.esc(r.publisher)} · ${stat}</div>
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
      pane.innerHTML = `<div class="mb-empty">${this.tab === 'installed' ? 'Нет скачанных моделей.' : 'Ничего не найдено.'}</div>`;
      return;
    }
    if (!models.some((m) => m.id === this.selectedModelId)) {
      this.selectedModelId = models[0].id;
    }

    const renderRow = (m: LibraryModelEntry, showQuickLoad = false): string => {
      const isSel = m.id === this.selectedModelId;
      const dl = m.download;
      const isDl = dl && ['queued', 'downloading', 'verifying'].includes(dl.status);
      const pStr = m.params_total_b
        ? m.params_active_b && m.params_active_b < m.params_total_b
          ? `${m.params_total_b}B/${m.params_active_b}B`
          : `${m.params_total_b}B`
        : '';
      const srcTag = m.source === 'hf' ? 'HF' : m.source === 'github' ? 'GitHub' : 'Local';
      const archCls = m.arch_family.toLowerCase().includes('loop')
        ? 'c-loop'
        : m.engine_type === 'gguf' || m.arch_family.toLowerCase().includes('gguf')
          ? 'c-gguf'
          : m.arch_family.toLowerCase().includes('moe')
            ? 'c-moe'
            : ['Reasoning', 'Code'].includes(m.arch_family)
              ? 'c-reason'
              : 'c-dense';
      const srcCls = m.source === 'hf' ? 'c-hf' : m.source === 'github' ? 'c-gh' : 'c-loc';
      const fitCls = `fit-${m.fit.level}`;
      const metaParts = [
        pStr ? `<span class="c-param">${this.esc(pStr)}</span>` : '',
        m.layers ? `<span class="c-layer">${m.layers}L</span>` : '',
        `<span class="${archCls}">${this.esc(m.arch_family)}${m.n_experts ? ` ${m.n_experts}E` : ''}</span>`,
        `<span class="${srcCls}">${srcTag}</span>`,
      ]
        .filter(Boolean)
        .join(' <span class="mb-sep">·</span> ');

      const diskLabel = `${(m.disk_used_gb || m.disk_gb || 0).toFixed(1)} ГБ`;
      const stateHtml = m.active
        ? `<span class="mb-row-state is-active"><i class="mb-dot-on"></i>Активна</span><button class="mb-quick-eject" data-quick-eject="${this.esc(m.id)}" title="Выгрузить модель из памяти (Eject)" ${this.switchingId || this.unloading ? 'disabled' : ''}>${EJECT_SVG} Eject</button>`
        : isDl && dl
          ? `<span class="mb-row-state is-dl">${dl.pct}%</span>`
          : m.installed
            ? showQuickLoad
              ? `<span class="mb-row-state is-ready"><i class="mb-dot-dl"></i>${diskLabel}</span><button class="mb-quick-load" data-quick-load="${this.esc(m.id)}" data-quick-name="${this.esc(m.name)}" ${this.switchingId || this.unloading ? 'disabled' : ''}>${this.switchingId === m.id ? '...' : 'Запуск'}</button>`
              : `<span class="mb-row-state is-ready"><i class="mb-dot-dl"></i>Скачана · ${diskLabel}</span>`
            : `<span class="mb-row-state">${m.disk_gb ? `${m.disk_gb.toFixed(1)} ГБ` : '—'}</span>`;

      return `
        <div class="mb-row ${isSel ? 'selected' : ''} ${m.active ? 'is-active-model' : m.installed ? 'is-downloaded-model' : ''}" data-model-id="${this.esc(m.id)}">
          <div class="mb-row-line1">
            <span class="mb-row-name">${this.esc(m.name)}</span>
            <span class="mb-row-state-wrap">${stateHtml}</span>
          </div>
          <div class="mb-row-line2">
            <span>${metaParts}</span>
            <span class="mb-row-spd"><i class="mb-fit-dot ${fitCls}" title="${this.esc(m.fit.label)}"></i>${m.est_tok_s_m4 ? `~${m.est_tok_s_m4} t/s` : ''}</span>
          </div>
          ${
            isDl && dl
              ? `<div class="mb-row-progress"><div class="mb-row-progress-fill" style="width:${dl.pct}%;"></div></div>`
              : ''
          }
        </div>
      `;
    };

    if (this.tab === 'installed') {
      const sortedInst = [...models].sort((a, b) => Number(b.active) - Number(a.active));
      const totalUsedGb = sortedInst.reduce((s, m) => s + (m.disk_used_gb || m.disk_gb || 0), 0);
      pane.innerHTML = `
        <div class="mb-list-group-head">
          <span>СКАЧАННЫЕ НА ДИСКЕ (${sortedInst.length})</span>
          <span>${totalUsedGb.toFixed(1)} ГБ</span>
        </div>
        ${sortedInst.map((m) => renderRow(m, true)).join('')}
      `;
    } else {
      const downloaded = models
        .filter((m) => m.installed)
        .sort((a, b) => Number(b.active) - Number(a.active));
      const remoteOnly = models.filter((m) => !m.installed);
      const dlTotalGb = downloaded.reduce((s, m) => s + (m.disk_used_gb || m.disk_gb || 0), 0);
      pane.innerHTML = `
        ${
          downloaded.length > 0
            ? `
              <div class="mb-list-group-head">
                <span>СКАЧАННЫЕ (${downloaded.length})</span>
                <span>${dlTotalGb.toFixed(1)} ГБ</span>
              </div>
              ${downloaded.map((m) => renderRow(m, false)).join('')}
            `
            : ''
        }
        ${
          remoteOnly.length > 0
            ? `
              <div class="mb-list-group-head">
                <span>ДОСТУПНЫЕ ДЛЯ ЗАГРУЗКИ (${remoteOnly.length})</span>
                <span>HF / GitHub</span>
              </div>
              ${remoteOnly.map((m) => renderRow(m, false)).join('')}
            `
            : ''
        }
      `;
    }

    pane.querySelectorAll<HTMLElement>('[data-model-id]').forEach((el) => {
      el.addEventListener('click', () => {
        this.selectedModelId = el.dataset.modelId || null;
        this.actionFeedback = '';
        this.renderListPane();
        this.renderDetailPane();
      });
    });

    pane.querySelectorAll<HTMLButtonElement>('[data-quick-eject]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (this.switchingId || this.unloading) return;
        this.unloading = true;
        this.actionFeedback = 'Выгрузка модели из GPU/RAM...';
        this.renderListPane();
        this.renderDetailPane();
        try {
          await this.callbacks.onUnloadModel();
          this.actionFeedback = 'Модель выгружена — память освобождена.';
          await this.refreshLibrary(false);
        } catch (err) {
          this.actionFeedback = `Ошибка выгрузки: ${String(err)}`;
        } finally {
          this.unloading = false;
          if (this.isOpen) {
            this.renderListPane();
            this.renderDetailPane();
          }
        }
      });
    });

    pane.querySelectorAll<HTMLButtonElement>('[data-quick-load]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const mid = btn.dataset.quickLoad || '';
        const nm = btn.dataset.quickName || mid;
        if (!mid || this.switchingId) return;
        this.switchingId = mid;
        this.renderListPane();
        this.renderDetailPane();
        try {
          await this.callbacks.onSelectModelToLoad(mid, nm);
          await this.refreshLibrary(false);
          this.close();
        } finally {
          this.switchingId = null;
          if (this.isOpen) {
            this.renderListPane();
            this.renderDetailPane();
          }
        }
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
      pane.innerHTML = `<div class="mb-empty">Выберите модель в списке слева.</div>`;
      return;
    }

    const dl = m.download;
    const isDl = dl && ['queued', 'downloading', 'verifying'].includes(dl.status);
    const isSwitchingThis = this.switchingId === m.id;
    const gqaStr =
      m.n_heads && m.n_kv_heads
        ? m.n_heads === m.n_kv_heads
          ? `MHA ${m.n_heads}Q / ${m.n_kv_heads}KV`
          : `GQA ${m.n_heads}Q / ${m.n_kv_heads}KV (${Math.round(m.n_heads / m.n_kv_heads)}×)`
        : '—';
    const expStr = m.n_experts
      ? `${m.n_experts} экспертов (Top-${m.top_k_experts})`
      : `Dense SwiGLU (${m.d_ff || '—'}D)`;
    const layersStr = m.physical_layers
      ? `${m.physical_layers} физ. → ${m.layers} лог. (3×12)`
      : m.layers
        ? `${m.layers}`
        : '—';
    const paramsStr = m.params_total_b
      ? m.params_effective_b
        ? `${m.params_total_b}B (${m.params_active_b}B акт. / ${m.params_effective_b}B выч.)`
        : m.params_active_b && m.params_active_b < m.params_total_b
          ? `${m.params_total_b}B всего / ${m.params_active_b}B акт.`
          : `${m.params_total_b}B Dense`
      : '—';

    const metaTop = [
      m.publisher,
      m.verified ? 'Проверена' : 'Пользовательская',
      m.license || 'Open',
    ].join(' · ');

    const actionsHtml = m.active
      ? `
        <div class="mb-action-row">
          <span class="mb-inline-status"><i class="mb-dot-on"></i>Активна в 3D-лаборатории</span>
          <button class="mb-btn subtle-danger mb-eject-btn" id="mb-act-eject" ${this.unloading || isSwitchingThis ? 'disabled' : ''}>
            ${EJECT_SVG} ${this.unloading ? 'Выгрузка...' : 'Eject (выгрузить)'}
          </button>
        </div>
      `
      : m.installed
        ? `
          <div class="mb-action-row">
            <button class="mb-btn primary" id="mb-act-load" ${isSwitchingThis ? 'disabled' : ''}>
              ${isSwitchingThis ? 'Загрузка в GPU...' : 'Подключить в 3D'}
            </button>
            ${
              m.missing_mmproj
                ? `<button class="mb-btn" id="mb-act-mmproj" title="Скачать Vision-проектор mmproj-BF16 (~903 МБ) в папку этой модели">+ Vision (mmproj)</button>`
                : ''
            }
            <button class="mb-btn subtle-danger" id="mb-act-delete" ${isSwitchingThis ? 'disabled' : ''}>
              Удалить веса (${(m.disk_used_gb || m.disk_gb).toFixed(1)} ГБ)
            </button>
          </div>
        `
        : isDl && dl
          ? `
            <div class="mb-inline-dl">
              <div class="mb-inline-dl-top">
                <span>Загрузка · ${dl.pct}% · ${dl.gb_done.toFixed(2)} / ${dl.gb_total.toFixed(2)} ГБ</span>
                <span class="mb-muted">${dl.speed_mbps.toFixed(1)} МБ/с${this.fmtEta(dl.eta_sec) ? ` · ${this.fmtEta(dl.eta_sec)}` : ''}</span>
              </div>
              <div class="mb-bar"><div class="mb-bar-fill" style="width:${dl.pct}%;"></div></div>
              <div class="mb-inline-dl-bot">
                <span class="mb-muted">${this.esc(dl.current_file)} (${dl.files_done}/${dl.files_total})</span>
                <button class="mb-btn sm subtle-danger" id="mb-act-cancel">Отменить</button>
              </div>
            </div>
          `
          : `
            <div class="mb-action-row">
              <button class="mb-btn primary" id="mb-act-download">
                Скачать${m.disk_gb ? ` (${m.disk_gb.toFixed(2)} ГБ)` : ''}
              </button>
              ${
                m.engine_type === 'gguf' && m.repo_id
                  ? `<button class="mb-btn" id="mb-act-all-quants" title="Выбрать другой квант (Q3/Q4/Q5/Q6/Q8) из этого репозитория">Другие кванты →</button>`
                  : ''
              }
              ${dl?.status === 'error' ? `<span class="mb-text-err">${this.esc(dl.error || '')}</span>` : ''}
            </div>
          `;

    pane.innerHTML = `
      <div class="mb-detail-top">
        <div class="mb-detail-kicker">${this.esc(metaTop)}</div>
        <h2 class="mb-detail-title">${this.esc(m.name)}</h2>
        <div class="mb-detail-links">
          ${m.hf_url ? `<a href="${this.esc(m.hf_url)}" target="_blank" rel="noopener">hf.co/${this.esc(m.repo_id)} ↗</a>` : ''}
          ${m.github_url ? `<a href="${this.esc(m.github_url)}" target="_blank" rel="noopener">github.com/${this.esc(m.github_repo || '')} ↗</a>` : ''}
        </div>
      </div>

      <p class="mb-detail-summary">${this.esc(m.summary || '')}</p>

      ${actionsHtml}
      ${this.actionFeedback ? `<div class="mb-feedback">${this.esc(this.actionFeedback)}</div>` : ''}

      <div class="mb-section-label">ХАРАКТЕРИСТИКИ</div>
      <div class="mb-kv-grid">
        <div class="mb-kv"><span>Параметры</span><strong class="c-param">${this.esc(paramsStr)}</strong></div>
        <div class="mb-kv"><span>Слои</span><strong class="c-layer">${this.esc(layersStr)}</strong></div>
        <div class="mb-kv"><span>Внимание</span><strong class="c-attn">${this.esc(gqaStr)}</strong></div>
        <div class="mb-kv"><span>FFN / Эксперты</span><strong class="${m.n_experts ? 'c-moe' : 'c-dense'}">${this.esc(expStr)}</strong></div>
        <div class="mb-kv"><span>Размерность</span><strong class="c-dim">d=${m.d_model || '—'} · ff=${m.d_ff || '—'}</strong></div>
        <div class="mb-kv"><span>Контекст / Словарь</span><strong class="c-ctx">${this.fmtCtx(m.context_len)} · V=${this.fmtNum(m.vocab_size)}</strong></div>
        <div class="mb-kv"><span>Формат / Диск</span><strong class="c-disk">${this.esc(m.format || 'Safetensors')} · ${m.disk_gb.toFixed(2)} ГБ</strong></div>
        <div class="mb-kv"><span>Память / GPU</span><strong class="fit-${m.fit.level}">~${(m.ram_gb || m.disk_gb * 1.12).toFixed(1)} ГБ RAM · ${this.esc(m.fit.label)}</strong></div>
      </div>

      <div class="mb-section-label">ВИЗУАЛИЗАЦИЯ 3D</div>
      <div class="mb-plain-list">${(m.features_3d || ['Attention', 'Logit Lens', 'Sampling', 'KV-Cache']).map((f) => this.esc(f)).join(' · ')}</div>

      ${m.installed ? `<div class="mb-local-path">${this.esc(m.local_path)}</div>` : ''}
    `;

    document.getElementById('mb-act-download')?.addEventListener('click', async () => {
      this.dismissedJobs.delete(m.id);
      this.actionFeedback = 'Запуск загрузки...';
      this.renderDetailPane();
      const res = await startModelDownload({
        model_id: m.id,
        source: m.source,
        repo_id: m.repo_id,
        token: this.remoteToken || undefined,
        quant: m.gguf_quant || undefined,
      });
      this.actionFeedback = res.message || (res.status === 'started' ? '' : res.status);
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-act-all-quants')?.addEventListener('click', () => {
      if (!m.repo_id) return;
      this.tab = 'hf';
      this.remoteQuery = m.repo_id;
      this.renderToolbar();
      this.runRemoteInspect(m.repo_id, 'hf', m.gguf_quant || undefined);
    });

    document.getElementById('mb-act-cancel')?.addEventListener('click', async () => {
      await cancelModelDownload(m.id);
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-act-eject')?.addEventListener('click', async () => {
      if (this.unloading || this.switchingId) return;
      this.unloading = true;
      this.actionFeedback = 'Выгрузка модели из GPU/RAM...';
      this.renderListPane();
      this.renderDetailPane();
      try {
        await this.callbacks.onUnloadModel();
        this.actionFeedback = 'Модель выгружена — память освобождена.';
        await this.refreshLibrary(false);
      } catch (err) {
        this.actionFeedback = `Ошибка выгрузки: ${String(err)}`;
      } finally {
        this.unloading = false;
        if (this.isOpen) {
          this.renderListPane();
          this.renderDetailPane();
        }
      }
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

    document.getElementById('mb-act-mmproj')?.addEventListener('click', async () => {
      this.dismissedJobs.delete(m.id);
      this.actionFeedback = 'Запуск загрузки Vision-проектора mmproj...';
      this.renderDetailPane();
      const res = await ensureModelMmproj(m.id);
      this.actionFeedback =
        res.status === 'started'
          ? `Скачивается ${res.mmproj || 'mmproj'}...`
          : res.status === 'already_present'
            ? 'Vision-проектор уже установлен.'
            : `Статус: ${res.status}`;
      await this.refreshLibrary(false);
    });

    document.getElementById('mb-act-delete')?.addEventListener('click', async () => {
      const szGb = (m.disk_used_gb || m.disk_gb).toFixed(1);
      if (
        !window.confirm(
          tr(
            `Удалить веса «${m.name}» (${szGb} ГБ)?`,
            `Delete weights "${m.name}" (${szGb} GB)?`,
          ),
        )
      ) {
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
      pane.innerHTML = `<div class="mb-empty">Чтение метаданных и списка файлов...</div>`;
      return;
    }
    const r = this.inspectedRemote;
    if (!r) {
      pane.innerHTML = `<div class="mb-empty">Выберите репозиторий слева или введите URL / <code>owner/repo</code> и нажмите «Проверить».</div>`;
      return;
    }

    const existingMatch = this.library?.models.find(
      (m) =>
        m.id === r.id ||
        (!r.is_gguf && m.repo_id.toLowerCase() === (r.repo_id || '').toLowerCase()),
    );
    const activeDl = existingMatch?.download;
    const isDl = activeDl && ['queued', 'downloading', 'verifying'].includes(activeDl.status);

    const quantsHtml =
      r.is_gguf && r.gguf_quants && r.gguf_quants.length > 0
        ? `
          <div class="mb-section-label">КВАНТЫ GGUF (${r.gguf_quants.length}) · ВЫБРАНО: ${this.esc(r.selected_quant || '')}</div>
          <div class="mb-quant-list">
            ${r.gguf_quants
              .map((q) => {
                const isSelQ = q.quant === r.selected_quant;
                return `
                  <button class="mb-quant-row ${isSelQ ? 'selected' : ''}" data-select-quant="${this.esc(q.quant)}">
                    <span class="mb-quant-name">
                      <span class="c-gguf">${this.esc(q.quant)}</span>
                      ${q.recommended ? `<span class="mb-quant-rec">рек.</span>` : ''}
                    </span>
                    <span class="mb-quant-meta">
                      <i class="mb-fit-dot fit-${q.fit.level}" title="${this.esc(q.fit.label)}"></i>
                      <span>${q.disk_gb.toFixed(2)} ГБ</span>
                      <span class="mb-muted">· ~${q.ram_gb.toFixed(1)} ГБ RAM${q.files_count > 1 ? ` · ${q.files_count} ч.` : ''}</span>
                    </span>
                  </button>
                `;
              })
              .join('')}
          </div>
        `
        : '';

    const linkedHtml =
      r.linked_hf_repos && r.linked_hf_repos.length > 0
        ? `
          <div class="mb-section-label">ЧЕКПОИНТЫ ИЗ README (${r.linked_hf_repos.length})</div>
          <div class="mb-linked-list">
            ${r.linked_hf_repos
              .map(
                (hfId) => `
                  <button class="mb-linked-row" data-inspect-linked="${this.esc(hfId)}">
                    <span>${this.esc(hfId)}</span>
                    <span class="mb-muted">Проверить →</span>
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
          <div class="mb-section-label">ФАЙЛЫ (${r.files.length} · ${(r.disk_gb || 0).toFixed(2)} ГБ)</div>
          <div class="mb-files-list">
            ${r.files
              .slice(0, 14)
              .map(
                (f) => `
                  <div class="mb-file-row">
                    <span>${this.esc(f.filename)}</span>
                    <span class="mb-muted">${f.size_mb >= 1024 ? `${(f.size_mb / 1024).toFixed(2)} ГБ` : `${f.size_mb.toFixed(1)} МБ`}</span>
                  </div>
                `,
              )
              .join('')}
            ${r.files.length > 14 ? `<div class="mb-file-row mb-muted">и ещё ${r.files.length - 14} файлов</div>` : ''}
          </div>
        `
        : '';

    const kicker = [
      r.publisher || '',
      r.source === 'hf' ? 'Hugging Face' : 'GitHub',
      r.license || '',
      r.gated ? 'Gated (нужен токен)' : '',
    ]
      .filter(Boolean)
      .join(' · ');

    pane.innerHTML = `
      <div class="mb-detail-top">
        <div class="mb-detail-kicker">${this.esc(kicker)}</div>
        <h2 class="mb-detail-title">${this.esc(r.name || r.repo_id || 'Модель')}</h2>
        ${r.url ? `<div class="mb-detail-links"><a href="${this.esc(r.url)}" target="_blank" rel="noopener">${this.esc(r.url)} ↗</a></div>` : ''}
      </div>

      <div class="mb-compat-note ${r.compatible ? '' : 'warn'}">${this.esc(r.compat_note)}</div>
      ${r.description ? `<p class="mb-detail-summary">${this.esc(r.description)}</p>` : ''}

      <div class="mb-action-row">
        ${
          existingMatch?.installed
            ? `<button class="mb-btn primary" id="mb-remote-load">Подключить в 3D</button>`
            : isDl && activeDl
              ? `<span class="mb-inline-status">Загрузка: ${activeDl.pct}% · ${activeDl.speed_mbps.toFixed(1)} МБ/с</span>`
              : r.compatible
                ? `<button class="mb-btn primary" id="mb-remote-download">Скачать${r.selected_quant ? ` ${this.esc(r.selected_quant)}` : ''} (${(r.disk_gb || 0).toFixed(2)} ГБ)</button>`
                : ''
        }
      </div>
      ${this.actionFeedback ? `<div class="mb-feedback">${this.esc(this.actionFeedback)}</div>` : ''}

      ${quantsHtml}

      ${
        r.layers || r.d_model
          ? `
            <div class="mb-section-label">CONFIG.JSON</div>
            <div class="mb-kv-grid">
              <div class="mb-kv"><span>Архитектура</span><strong class="${(r.arch_family || '').toLowerCase().includes('moe') ? 'c-moe' : 'c-dense'}">${this.esc(r.arch_family || r.model_type || '—')}</strong></div>
              <div class="mb-kv"><span>Параметры</span><strong class="c-param">${r.params_total_b ? `~${r.params_total_b}B` : '—'}</strong></div>
              <div class="mb-kv"><span>Слои</span><strong class="c-layer">${r.layers || '—'}</strong></div>
              <div class="mb-kv"><span>Внимание</span><strong class="c-attn">${r.n_heads ? `${r.n_heads}Q / ${r.n_kv_heads || r.n_heads}KV` : '—'}</strong></div>
              <div class="mb-kv"><span>d_model / d_ff</span><strong class="c-dim">${r.d_model || '—'} / ${r.d_ff || '—'}</strong></div>
              <div class="mb-kv"><span>Эксперты</span><strong class="${r.n_experts ? 'c-moe' : 'c-dense'}">${r.n_experts ? `${r.n_experts}E Top-${r.top_k_experts}` : 'Dense'}</strong></div>
              <div class="mb-kv"><span>Контекст</span><strong class="c-ctx">${this.fmtCtx(r.context_len)}</strong></div>
              <div class="mb-kv"><span>Диск / RAM</span><strong class="fit-${r.fit?.level || 'optimal'}">${(r.disk_gb || 0).toFixed(2)} ГБ / ~${(r.ram_gb || 0).toFixed(1)} ГБ</strong></div>
            </div>
          `
          : ''
      }

      ${linkedHtml}
      ${filesHtml}
    `;

    document.getElementById('mb-remote-download')?.addEventListener('click', async () => {
      if (!r.repo_id) return;
      if (r.id) this.dismissedJobs.delete(r.id);
      this.actionFeedback = 'Запуск загрузки...';
      this.renderDetailPane();
      const res = await startModelDownload({
        model_id: r.id,
        source: r.source,
        repo_id: r.repo_id,
        token: this.remoteToken || undefined,
        quant: r.selected_quant || undefined,
      });
      this.actionFeedback = res.message || (res.status === 'started' ? '' : res.status);
      await this.refreshLibrary(false);
    });

    pane.querySelectorAll<HTMLButtonElement>('[data-select-quant]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.dataset.selectQuant || '';
        if (q && r.repo_id && q !== r.selected_quant) {
          this.actionFeedback = '';
          this.runRemoteInspect(r.repo_id, 'hf', q);
        }
      });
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
    const allJobs: ModelDownloadJob[] = this.library.models
      .map((m) => m.download)
      .filter((j): j is ModelDownloadJob => j !== null && !this.dismissedJobs.has(j.model_id));

    if (allJobs.length === 0) {
      tray.style.display = 'none';
      return;
    }

    // Active downloads first, then completed/errored
    allJobs.sort((a, b) => {
      const aAct = ['queued', 'downloading', 'verifying'].includes(a.status) ? 0 : 1;
      const bAct = ['queued', 'downloading', 'verifying'].includes(b.status) ? 0 : 1;
      return aAct - bAct;
    });

    const activeJobs = allJobs.filter((j) => ['queued', 'downloading', 'verifying'].includes(j.status));
    const finishedJobs = allJobs.filter((j) => !['queued', 'downloading', 'verifying'].includes(j.status));

    const totBytes = activeJobs.reduce((s, j) => s + Math.max(0, j.bytes_total || 0), 0);
    const doneBytes = activeJobs.reduce((s, j) => s + Math.max(0, j.bytes_done || 0), 0);
    const aggPct =
      totBytes > 0
        ? Math.min(99, Math.round((100 * doneBytes) / totBytes))
        : activeJobs.length > 0
          ? Math.round(activeJobs.reduce((s, j) => s + j.pct, 0) / activeJobs.length)
          : 100;
    const aggSpeed = activeJobs.reduce((s, j) => s + (j.speed_mbps || 0), 0);
    const aggGbDone = (doneBytes / 1e9).toFixed(2);
    const aggGbTotal = (totBytes / 1e9).toFixed(2);

    const headerSummary =
      activeJobs.length > 0
        ? `${activeJobs.length} активн. · ${aggPct}% · ${aggGbDone}/${aggGbTotal} ГБ · ${aggSpeed.toFixed(1)} МБ/с`
        : `${allJobs.length} заверш.`;

    tray.style.display = '';
    tray.innerHTML = `
      <div class="mb-tray-head">
        <div class="mb-tray-head-left">
          <span class="mb-tray-title">ЗАГРУЗКИ</span>
          <span class="mb-tray-summary">${headerSummary}</span>
        </div>
        <div class="mb-tray-head-right">
          ${
            finishedJobs.length > 0
              ? `<button class="mb-tray-link" id="mb-tray-clear">Очистить завершённые</button>`
              : ''
          }
          ${
            allJobs.length > 1
              ? `<button class="mb-tray-link" id="mb-tray-toggle">${this.trayExpanded ? 'Свернуть' : `Показать (${allJobs.length})`}</button>`
              : ''
          }
        </div>
      </div>
      ${
        activeJobs.length > 1 || !this.trayExpanded
          ? `<div class="mb-bar mb-bar-agg"><div class="mb-bar-fill" style="width:${aggPct}%;"></div></div>`
          : ''
      }
      ${
        this.trayExpanded
          ? `
            <div class="mb-tray-list">
              ${allJobs
                .map((j) => {
                  const isAct = ['queued', 'downloading', 'verifying'].includes(j.status);
                  const isErr = j.status === 'error';
                  const isDone = j.status === 'ready';
                  const eta = this.fmtEta(j.eta_sec);
                  const rightMeta = isAct
                    ? `${j.pct}% · ${j.gb_done.toFixed(2)}/${j.gb_total.toFixed(2)} ГБ · ${j.speed_mbps.toFixed(1)} МБ/с${eta ? ` · ${eta}` : ''}`
                    : isDone
                      ? `Готово · ${j.gb_done.toFixed(2)} ГБ`
                      : j.status === 'cancelled'
                        ? 'Отменено'
                        : `Ошибка: ${this.esc((j.error || '').slice(0, 60))}`;
                  const barPct = isDone ? 100 : isAct ? j.pct : 0;
                  return `
                    <div class="mb-tray-item">
                      <div class="mb-tray-row-top">
                        <div class="mb-tray-name-wrap">
                          <span class="mb-tray-name">${this.esc(j.name)}</span>
                          <span class="mb-tray-file">${this.esc(j.current_file)}</span>
                        </div>
                        <div class="mb-tray-right">
                          <span class="mb-tray-meta ${isErr ? 'mb-text-err' : ''}">${rightMeta}</span>
                          ${
                            isAct
                              ? `<button class="mb-tray-icon-btn" data-tray-cancel="${this.esc(j.model_id)}" title="Отменить загрузку">×</button>`
                              : isDone
                                ? `<button class="mb-btn sm primary" data-tray-load="${this.esc(j.model_id)}" data-tray-name="${this.esc(j.name)}">Подключить</button>`
                                : `<button class="mb-tray-icon-btn" data-tray-dismiss="${this.esc(j.model_id)}" title="Скрыть">×</button>`
                          }
                        </div>
                      </div>
                      <div class="mb-bar">
                        <div class="mb-bar-fill ${isErr ? 'err' : isDone ? 'done' : ''}" style="width:${barPct}%;"></div>
                      </div>
                    </div>
                  `;
                })
                .join('')}
            </div>
          `
          : ''
      }
    `;

    document.getElementById('mb-tray-toggle')?.addEventListener('click', () => {
      this.trayExpanded = !this.trayExpanded;
      this.renderQueueTray();
    });

    document.getElementById('mb-tray-clear')?.addEventListener('click', () => {
      for (const j of finishedJobs) {
        this.dismissedJobs.add(j.model_id);
      }
      this.renderQueueTray();
    });

    tray.querySelectorAll<HTMLButtonElement>('[data-tray-cancel]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const mid = btn.dataset.trayCancel || '';
        if (mid) {
          await cancelModelDownload(mid);
          await this.refreshLibrary(false);
        }
      });
    });

    tray.querySelectorAll<HTMLButtonElement>('[data-tray-dismiss]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mid = btn.dataset.trayDismiss || '';
        if (mid) {
          this.dismissedJobs.add(mid);
          this.renderQueueTray();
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
