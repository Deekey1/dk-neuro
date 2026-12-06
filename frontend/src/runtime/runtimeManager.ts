import { isEn } from '../i18n/i18n';
import type {
  DKNeuroConfig,
  FaultConfig,
  GenerateTraceResponse,
  ModelInfoResponse,
  TokenMeta,
  TokenStepTrace,
  TokenizationTrace,
  VisionInitInfo,
} from '../types';
import {
  analyzeImageInBrowser,
  buildDemoModelInfo,
  buildTokenStepTrace,
  clientTokenize,
} from './traceSynth';

export type EngineMode = 'local_bridge' | 'openai_compat' | 'browser_gguf' | 'demo';

export type OpenAIPresetId = 'ollama' | 'lmstudio' | 'llamacpp' | 'custom';

export interface SavedConnectionConfig {
  mode: EngineMode;
  bridgeUrl: string; // '' means same-origin
  openaiPreset: OpenAIPresetId;
  openaiBaseUrl: string;
  openaiModel: string;
  openaiApiKey: string;
  openaiSupportsVision: boolean;
}

export interface BrowserGgufState {
  loaded: boolean;
  loading: boolean;
  fileNames: string[];
  totalBytes: number;
  modelName: string;
  arch: string;
  nLayer: number;
  nEmbd: number;
  nVocab: number;
  nCtx: number;
  nHeads: number;
  nKvHeads: number;
  nExperts: number;
  isMultithread: boolean;
  numThreads: number;
  useWebGPU: boolean;
  supportsVision: boolean;
  error: string | null;
}

export interface StreamCallbacks {
  onInit: (evt: {
    prompt: string;
    tokenization: TokenizationTrace;
    vision_init?: VisionInitInfo | null;
    fault: FaultConfig;
    model_params: GenerateTraceResponse['model_params'];
  }) => void;
  onStep: (evt: {
    step: TokenStepTrace;
    is_eos: boolean;
    token_id: number;
    token_display: string;
    answer: string;
  }) => void;
  onDelta?: (evt: {
    is_eos: boolean;
    token_id: number;
    token_display: string;
    delta: string;
    step_index: number;
  }) => void;
  onDone: (evt: {
    answer: string;
    generated_token_ids: number[];
    generated_tokens: string[];
    healthy_comparison: GenerateTraceResponse['healthy_comparison'];
    total_steps: number;
    finish_reason?: string;
  }) => void;
}

const CONN_STORAGE_KEY = 'dk_neuro_connection_v1';

export const OPENAI_PRESETS: Record<
  OpenAIPresetId,
  { label: string; baseUrl: string; hint: string; corsHelp: string }
> = {
  ollama: {
    label: 'Ollama',
    baseUrl: 'http://127.0.0.1:11434',
    hint: 'Самый простой способ запускать 7B–35B модели на GPU/Mac',
    corsHelp: 'OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve',
  },
  lmstudio: {
    label: 'LM Studio',
    baseUrl: 'http://127.0.0.1:1234',
    hint: 'Графический клиент с загрузчиком GGUF/MLX',
    corsHelp: 'В LM Studio: Developer → Local Server → включите «Enable CORS» → Start Server',
  },
  llamacpp: {
    label: 'llama-server',
    baseUrl: 'http://127.0.0.1:8080',
    hint: 'Нативный сервер из llama.cpp (поддержка logprobs и mmproj)',
    corsHelp: 'llama-server -m model.gguf --host 127.0.0.1 --port 8080 -ngl 99 --ctx-size 16384',
  },
  custom: {
    label: 'Свой OpenAI API',
    baseUrl: 'http://127.0.0.1:8001',
    hint: 'vLLM, MLX-server, OpenRouter или любой /v1/chat/completions',
    corsHelp: 'Убедитесь, что сервер разрешает CORS с https://dkneuro.agentsboard.net',
  },
};

function cleanBaseUrl(u: string): string {
  return u.trim().replace(/\/+$/, '');
}

function isLocalHostname(): boolean {
  const h = window.location.hostname;
  return h === '127.0.0.1' || h === 'localhost' || h === '::1';
}

function defaultConn(): SavedConnectionConfig {
  return {
    mode: isLocalHostname() ? 'local_bridge' : 'demo',
    bridgeUrl: isLocalHostname() ? '' : 'http://127.0.0.1:8000',
    openaiPreset: 'ollama',
    openaiBaseUrl: 'http://127.0.0.1:11434',
    openaiModel: '',
    openaiApiKey: '',
    openaiSupportsVision: false,
  };
}

function loadSavedConn(): SavedConnectionConfig {
  const def = defaultConn();
  try {
    const raw = localStorage.getItem(CONN_STORAGE_KEY);
    if (!raw) return def;
    const p = JSON.parse(raw) as Partial<SavedConnectionConfig>;
    // Browser GGUF file blobs cannot persist across page reload
    const savedMode: EngineMode =
      p.mode === 'browser_gguf'
        ? isLocalHostname()
          ? 'local_bridge'
          : 'demo'
        : p.mode || def.mode;
    return {
      mode: savedMode,
      bridgeUrl: typeof p.bridgeUrl === 'string' ? p.bridgeUrl : def.bridgeUrl,
      openaiPreset: p.openaiPreset || def.openaiPreset,
      openaiBaseUrl: typeof p.openaiBaseUrl === 'string' ? p.openaiBaseUrl : def.openaiBaseUrl,
      openaiModel: typeof p.openaiModel === 'string' ? p.openaiModel : '',
      openaiApiKey: typeof p.openaiApiKey === 'string' ? p.openaiApiKey : '',
      openaiSupportsVision: Boolean(p.openaiSupportsVision),
    };
  } catch {
    return def;
  }
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 3500,
): Promise<Response> {
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: ctrl.signal });
  } finally {
    window.clearTimeout(timer);
  }
}

function dataUrlToArrayBuffer(dataUrl: string): ArrayBuffer {
  const parts = dataUrl.split(',');
  const b64 = parts[1] || '';
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

class RuntimeManager {
  private cfg: SavedConnectionConfig = loadSavedConn();
  private listeners = new Set<() => void>();
  private wllamaInstance: import('@wllama/wllama').Wllama | null = null;
  private ggufState: BrowserGgufState = {
    loaded: false,
    loading: false,
    fileNames: [],
    totalBytes: 0,
    modelName: '',
    arch: '',
    nLayer: 24,
    nEmbd: 1536,
    nVocab: 151936,
    nCtx: 4096,
    nHeads: 12,
    nKvHeads: 2,
    nExperts: 0,
    isMultithread: false,
    numThreads: 1,
    useWebGPU: false,
    supportsVision: false,
    error: null,
  };
  private demoReviewCounter = 0;

  public getConfig(): SavedConnectionConfig {
    return { ...this.cfg };
  }

  public getMode(): EngineMode {
    return this.cfg.mode;
  }

  public hasFullBridge(): boolean {
    return this.cfg.mode === 'local_bridge';
  }

  public getBrowserGgufState(): BrowserGgufState {
    return { ...this.ggufState };
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    this.listeners.forEach((fn) => {
      try {
        fn();
      } catch (err) {
        console.error('Runtime listener error', err);
      }
    });
  }

  private persist(): void {
    try {
      const toSave: SavedConnectionConfig = {
        ...this.cfg,
        // Never persist ephemeral browser_gguf across reload
        mode: this.cfg.mode === 'browser_gguf' ? 'demo' : this.cfg.mode,
      };
      localStorage.setItem(CONN_STORAGE_KEY, JSON.stringify(toSave));
    } catch {
      // ignore
    }
  }

  public resolveApiUrl(path: string): string {
    const cleanPath = path.startsWith('/') ? path : `/${path}`;
    const base = cleanBaseUrl(this.cfg.bridgeUrl);
    if (!base) return cleanPath;
    return `${base}${cleanPath}`;
  }

  public resolveWsUrl(path: string): string {
    const cleanPath = path.startsWith('/') ? path : `/${path}`;
    const base = cleanBaseUrl(this.cfg.bridgeUrl);
    if (!base) {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      return `${proto}//${window.location.host}${cleanPath}`;
    }
    const wsBase = base.replace(/^https:\/\//i, 'wss://').replace(/^http:\/\//i, 'ws://');
    return `${wsBase}${cleanPath}`;
  }

  public getModeBadgeText(): { short: string; color: string; full: string } {
    if (this.cfg.mode === 'local_bridge') {
      const target = this.cfg.bridgeUrl ? this.cfg.bridgeUrl.replace(/^https?:\/\//, '') : 'localhost';
      return { short: `GPU-мост`, color: '#34d399', full: `DK NEURO Local Bridge (${target}) · 100% возможностей` };
    }
    if (this.cfg.mode === 'browser_gguf' && this.ggufState.loaded) {
      const gb = (this.ggufState.totalBytes / 1024 ** 3).toFixed(2);
      return { short: `WASM .gguf`, color: '#38bdf8', full: `Браузерный .gguf (${this.ggufState.modelName} · ${gb} ГБ)` };
    }
    if (this.cfg.mode === 'openai_compat') {
      const pName = OPENAI_PRESETS[this.cfg.openaiPreset]?.label || 'OpenAI API';
      return { short: pName, color: '#c084fc', full: `${pName} · ${this.cfg.openaiModel || this.cfg.openaiBaseUrl}` };
    }
    return { short: 'Демо · 0 МБ', color: '#fbbf24', full: 'Интерактивный демо-режим без весов (0 МБ)' };
  }

  /**
   * Smart initial boot probe:
   * - On localhost: checks same-origin `/api/info` (fast retry up to 3s; if offline, falls back to demo).
   * - On public Cloudflare domain: quickly tests saved bridge/OpenAI endpoint (1.5s), otherwise instant 0ms demo mode!
   */
  public async autoDetectOnBoot(): Promise<{ mode: EngineMode; sameOriginReady: boolean }> {
    if (isLocalHostname() && this.cfg.mode === 'local_bridge' && !this.cfg.bridgeUrl) {
      for (let i = 0; i < 4; i++) {
        try {
          const r = await fetchWithTimeout('/api/info', {}, 1500);
          if (r.ok) {
            return { mode: 'local_bridge', sameOriginReady: true };
          }
        } catch {
          // retry shortly
        }
        await new Promise((res) => setTimeout(res, 600));
      }
      this.cfg.mode = 'demo';
      return { mode: 'demo', sameOriginReady: false };
    }

    if (this.cfg.mode === 'local_bridge') {
      const ok = await this.probeLocalBridge(this.cfg.bridgeUrl || 'http://127.0.0.1:8000', 1500);
      if (ok.ok) return { mode: 'local_bridge', sameOriginReady: !this.cfg.bridgeUrl };
      this.cfg.mode = 'demo';
      return { mode: 'demo', sameOriginReady: false };
    }

    if (this.cfg.mode === 'openai_compat' && this.cfg.openaiBaseUrl && this.cfg.openaiModel) {
      const ok = await this.probeOpenAIEndpoint(this.cfg.openaiBaseUrl, this.cfg.openaiApiKey, 1500);
      if (ok.ok) return { mode: 'openai_compat', sameOriginReady: false };
      this.cfg.mode = 'demo';
      return { mode: 'demo', sameOriginReady: false };
    }

    this.cfg.mode = 'demo';
    return { mode: 'demo', sameOriginReady: false };
  }

  public async probeLocalBridge(
    url: string,
    timeoutMs = 3500,
  ): Promise<{ ok: boolean; error?: string; activeModel?: string; hasPna?: boolean }> {
    const clean = cleanBaseUrl(url);
    const target = clean ? `${clean}/api/info` : '/api/info';
    try {
      const res = await fetchWithTimeout(target, { mode: clean ? 'cors' : 'same-origin' }, timeoutMs);
      if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };
      const data = (await res.json()) as Partial<ModelInfoResponse>;
      return {
        ok: true,
        activeModel: data.model_config?.model_name || data.active_model_id || 'DK NEURO',
        hasPna: true,
      };
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      const isHttpsToLocal =
        window.location.protocol === 'https:' && /^http:\/\/(127\.0\.0\.1|localhost)/i.test(clean);
      const hint = isHttpsToLocal
        ? 'Не удалось подключиться. Проверьте, что сервер запущен на этом ПК, поддерживает заголовок Access-Control-Allow-Private-Network: true, и в Chrome разрешён доступ к локальной сети.'
        : `Сервер недоступен (${raw}).`;
      return { ok: false, error: hint };
    }
  }

  public async connectLocalBridge(url: string): Promise<{ ok: boolean; error?: string }> {
    const clean = cleanBaseUrl(url);
    const sameOrigin = !clean || clean === cleanBaseUrl(window.location.origin);
    const probe = await this.probeLocalBridge(sameOrigin ? '' : clean, 4000);
    if (!probe.ok) return { ok: false, error: probe.error };
    await this.unloadBrowserGguf();
    this.cfg.mode = 'local_bridge';
    this.cfg.bridgeUrl = sameOrigin ? '' : clean;
    this.persist();
    this.emit();
    return { ok: true };
  }

  public async probeOpenAIEndpoint(
    baseUrl: string,
    apiKey = '',
    timeoutMs = 3500,
  ): Promise<{ ok: boolean; models: string[]; error?: string }> {
    const clean = cleanBaseUrl(baseUrl).replace(/\/v1$/i, '');
    const headers: Record<string, string> = {};
    if (apiKey.trim()) headers['Authorization'] = `Bearer ${apiKey.trim()}`;

    try {
      const res = await fetchWithTimeout(`${clean}/v1/models`, { headers, mode: 'cors' }, timeoutMs);
      if (res.ok) {
        const j = (await res.json()) as { data?: Array<{ id?: string }> };
        const models = (j.data || []).map((m) => String(m.id || '')).filter(Boolean);
        return { ok: true, models };
      }
      // Fallback for native Ollama /api/tags
      const oRes = await fetchWithTimeout(`${clean}/api/tags`, { mode: 'cors' }, timeoutMs);
      if (oRes.ok) {
        const oj = (await oRes.json()) as { models?: Array<{ name?: string }> };
        const models = (oj.models || []).map((m) => String(m.name || '')).filter(Boolean);
        return { ok: true, models };
      }
      return { ok: false, models: [], error: `HTTP ${res.status}` };
    } catch (err) {
      const isHttps = window.location.protocol === 'https:';
      return {
        ok: false,
        models: [],
        error: isHttps
          ? `Нет ответа / CORS заблокирован. Для Ollama запустите с OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" (для LM Studio включите «Enable CORS»).`
          : `Ошибка подключения: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  public async connectOpenAICompat(params: {
    preset: OpenAIPresetId;
    baseUrl: string;
    model: string;
    apiKey?: string;
    supportsVision?: boolean;
  }): Promise<{ ok: boolean; error?: string }> {
    const clean = cleanBaseUrl(params.baseUrl).replace(/\/v1$/i, '');
    const modelId = params.model.trim();
    if (!modelId) return { ok: false, error: 'Укажите или выберите имя модели.' };
    await this.unloadBrowserGguf();
    this.cfg.mode = 'openai_compat';
    this.cfg.openaiPreset = params.preset;
    this.cfg.openaiBaseUrl = clean;
    this.cfg.openaiModel = modelId;
    this.cfg.openaiApiKey = (params.apiKey || '').trim();
    this.cfg.openaiSupportsVision =
      params.supportsVision ?? /(-vl|vision|llava|pixtral|gemma-?3|qwen4|minicpm-v|gpt-4o|claude)/i.test(modelId);
    this.persist();
    this.emit();
    return { ok: true };
  }

  public async switchToDemo(): Promise<void> {
    await this.unloadBrowserGguf();
    this.cfg.mode = 'demo';
    this.persist();
    this.emit();
  }

  public async loadBrowserGgufFiles(
    files: File[],
    opts: { nCtx?: number; useWebGPU?: boolean; onStatus?: (msg: string) => void } = {},
  ): Promise<{ ok: boolean; error?: string }> {
    if (!files || files.length === 0) {
      return { ok: false, error: 'Не выбран ни один .gguf файл.' };
    }
    const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name));
    const totalBytes = sorted.reduce((acc, f) => acc + f.size, 0);

    await this.unloadBrowserGguf();
    this.ggufState = {
      ...this.ggufState,
      loading: true,
      loaded: false,
      error: null,
      fileNames: sorted.map((f) => f.name),
      totalBytes,
    };
    this.emit();

    try {
      opts.onStatus?.('Загружаю WASM-ядро llama.cpp (~10 МБ, кэшируется браузером)...');
      const { Wllama } = await import('@wllama/wllama');
      const origin = window.location.origin;
      const wllama = new Wllama(
        {
          default: `${origin}/vendor/wllama/wllama.wasm`,
        },
        {
          suppressNativeLog: true,
          allowOffline: true,
        },
      );
      try {
        wllama.setCompat('default');
      } catch {
        // ignore if compat setter unavailable
      }

      const canGpu = Boolean(opts.useWebGPU && wllama.isSupportWebGPU());
      const nCtx = Math.max(1024, Math.min(8192, opts.nCtx || 4096));
      const cpuCount = Math.max(1, navigator.hardwareConcurrency || 4);
      const nThreads = typeof SharedArrayBuffer !== 'undefined' && window.crossOriginIsolated
        ? Math.max(1, Math.min(8, cpuCount - 1))
        : 1;

      opts.onStatus?.(
        `Читаю локальный ${sorted[0].name} (${(totalBytes / 1024 ** 3).toFixed(2)} ГБ) напрямую с диска${canGpu ? ' · WebGPU' : ` · WASM (${nThreads} пот.)`}...`,
      );

      await wllama.loadModel(sorted, {
        n_ctx: nCtx,
        n_batch: 256,
        n_threads: nThreads,
        n_gpu_layers: canGpu ? 99 : 0,
        cache_type_k: 'q8_0',
        cache_type_v: 'q8_0',
      });

      const meta = wllama.getModelMetadata();
      const ctxInfo = wllama.getLoadedContextInfo();
      const m = meta?.meta || {};
      const arch = m['general.architecture'] || 'llama';
      const niceName =
        m['general.name'] ||
        sorted[0].name.replace(/\.gguf$/i, '').slice(0, 42);
      const nHeads = Number(m[`${arch}.attention.head_count`] || 12) || 12;
      const nKvHeads = Number(m[`${arch}.attention.head_count_kv`] || 2) || 2;
      const nExperts = Number(m[`${arch}.expert_count`] || 0) || 0;

      this.wllamaInstance = wllama;
      this.ggufState = {
        loaded: true,
        loading: false,
        fileNames: sorted.map((f) => f.name),
        totalBytes,
        modelName: niceName,
        arch,
        nLayer: meta?.hparams?.nLayer || ctxInfo?.n_layer || 24,
        nEmbd: meta?.hparams?.nEmbd || ctxInfo?.n_embd || 1536,
        nVocab: meta?.hparams?.nVocab || ctxInfo?.n_vocab || 32000,
        nCtx: ctxInfo?.n_ctx || nCtx,
        nHeads,
        nKvHeads,
        nExperts,
        isMultithread: wllama.isMultithread(),
        numThreads: wllama.getNumThreads(),
        useWebGPU: canGpu,
        supportsVision: Boolean(ctxInfo?.has_image_input),
        error: null,
      };
      this.cfg.mode = 'browser_gguf';
      this.emit();
      return { ok: true };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const friendly = /out of memory|oom|allocate|memory/i.test(msg)
        ? `Не хватило памяти вкладки браузера (OOM): ${msg}. Попробуйте файл меньше (≤ 2.2 ГБ) или подключите Ollama / DK NEURO Local Bridge.`
        : `Ошибка загрузки .gguf в браузере: ${msg}`;
      this.ggufState = {
        ...this.ggufState,
        loading: false,
        loaded: false,
        error: friendly,
      };
      this.wllamaInstance = null;
      this.emit();
      return { ok: false, error: friendly };
    }
  }

  public async unloadBrowserGguf(): Promise<void> {
    if (this.wllamaInstance) {
      try {
        await this.wllamaInstance.exit();
      } catch {
        // ignore
      }
      this.wllamaInstance = null;
    }
    this.ggufState.loaded = false;
    this.ggufState.loading = false;
    this.ggufState.fileNames = [];
    this.ggufState.totalBytes = 0;
  }

  public getClientModelInfo(): ModelInfoResponse {
    if (this.cfg.mode === 'browser_gguf' && this.ggufState.loaded) {
      const g = this.ggufState;
      const isMoe = g.nExperts > 0;
      const estParams = Math.max(100_000_000, Math.round((g.totalBytes / 0.62) * 1.0));
      return buildDemoModelInfo({
        model_name: `${g.modelName} (WASM)`,
        model_id: `wllama:${g.fileNames[0] || 'local.gguf'}`,
        is_gguf: true,
        quant_tag: g.useWebGPU ? 'WASM+WebGPU' : `WASM ${g.numThreads}T`,
        supports_vision: g.supportsVision,
        mmproj_name: g.supportsVision ? 'локальный mmproj.gguf' : null,
        telemetry_mode: 'browser_wasm_logits',
        is_moe: isMoe,
        vocab_size: g.nVocab,
        block_size: g.nCtx,
        d_model: g.nEmbd,
        n_layers: Math.min(6, Math.max(4, Math.round(g.nLayer / 4) || 4)),
        n_raw_layers: g.nLayer,
        n_heads: Math.min(6, Math.max(4, Math.round(g.nHeads / 2) || 4)),
        n_raw_heads: g.nHeads,
        n_kv_heads: Math.min(4, Math.max(1, g.nKvHeads)),
        n_experts: isMoe ? 4 : 4,
        n_raw_experts: isMoe ? g.nExperts : 4,
        top_k_experts: isMoe ? 2 : 1,
        active_profile: 'gguf',
        active_model_id: `wllama:${g.fileNames[0] || 'local.gguf'}`,
        device: g.useWebGPU ? 'Browser WebGPU' : `Browser WASM (${g.numThreads}T)`,
        totalParams: estParams,
        activeParams: isMoe ? Math.round(estParams * 0.2) : estParams,
      });
    }

    if (this.cfg.mode === 'openai_compat') {
      const pLabel = OPENAI_PRESETS[this.cfg.openaiPreset]?.label || 'API';
      const mName = this.cfg.openaiModel || 'local-model';
      const bMatch = mName.match(/(\d+(?:\.\d+)?)b/i);
      const bNum = bMatch ? parseFloat(bMatch[1]) : 7;
      const isMoe = /a\d+b|moe|mixtral/i.test(mName);
      return buildDemoModelInfo({
        model_name: `${mName} (${pLabel})`,
        model_id: `oai:${mName}`,
        is_gguf: true,
        quant_tag: pLabel.toUpperCase(),
        supports_vision: this.cfg.openaiSupportsVision,
        mmproj_name: this.cfg.openaiSupportsVision ? `${pLabel} Vision` : null,
        telemetry_mode: 'openai_compat_stream',
        is_moe: isMoe,
        vocab_size: 151936,
        block_size: 32768,
        d_model: bNum >= 20 ? 4096 : bNum >= 12 ? 3584 : 2560,
        n_layers: 6,
        n_raw_layers: bNum >= 20 ? 40 : bNum >= 12 ? 36 : 28,
        n_heads: 6,
        n_raw_heads: 28,
        n_kv_heads: 4,
        n_experts: 4,
        n_raw_experts: isMoe ? 128 : 4,
        top_k_experts: isMoe ? 2 : 1,
        active_profile: 'gguf',
        active_model_id: `oai:${mName}`,
        device: `${pLabel} · ${this.cfg.openaiBaseUrl.replace(/^https?:\/\//, '')}`,
        totalParams: Math.round(bNum * 1e9),
        activeParams: isMoe ? Math.round(Math.min(bNum, 3.5) * 1e9) : Math.round(bNum * 1e9),
      });
    }

    return buildDemoModelInfo();
  }

  public async tokenizeClient(prompt: string): Promise<TokenizationTrace> {
    if (this.cfg.mode === 'browser_gguf' && this.wllamaInstance && this.ggufState.loaded) {
      try {
        const pieces = await this.wllamaInstance.tokenize(prompt, { withPieces: true, addSpecial: false });
        const tokens: TokenMeta[] = [
          { pos: 0, id: Math.max(0, this.wllamaInstance.getBOS()), display: '<bos>', raw: '<bos>', kind: 'special', role: 'prompt', rope_fast: 0, rope_mid: 0, rope_slow: 0 },
        ];
        const ids: number[] = [tokens[0].id];
        pieces.slice(0, 64).forEach((tp, idx) => {
          const text =
            typeof tp.piece === 'string'
              ? tp.piece
              : new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(tp.piece));
          const pos = idx + 1;
          ids.push(tp.id);
          tokens.push({
            pos,
            id: tp.id,
            raw: text,
            text,
            display: text.replace(/\n/g, '↵').replace(/^ /, '▁') || `‹${tp.id}›`,
            role: 'prompt',
            raw_pos: pos,
            rope_fast: Number((pos * 0.48).toFixed(3)),
            rope_mid: Number((pos * 0.12).toFixed(3)),
            rope_slow: Number((pos * 0.018).toFixed(3)),
          });
        });
        const sp = tokens.length;
        tokens.push({ pos: sp, id: 2, display: '<sep>', raw: '<sep>', kind: 'special', role: 'prompt', rope_fast: sp * 0.48, rope_mid: sp * 0.12, rope_slow: sp * 0.018 });
        ids.push(2);
        return {
          prompt,
          token_ids: ids,
          tokens,
          merge_traces: [],
          vocab_size: this.ggufState.nVocab,
        };
      } catch {
        // fallback below
      }
    }
    const info = this.getClientModelInfo();
    return clientTokenize(prompt, info.model_config.vocab_size);
  }

  public async analyzeVisionClient(imageDataUrl: string): Promise<VisionInitInfo> {
    const info = this.getClientModelInfo();
    return analyzeImageInBrowser(imageDataUrl, Boolean(info.model_config.supports_vision));
  }

  public async streamGenerateClient(
    params: {
      prompt: string;
      max_new_tokens?: number;
      temperature?: number;
      top_k?: number;
      top_p?: number;
      min_p?: number;
      repetition_penalty?: number;
      system_prompt?: string | null;
      rag_context?: string | null;
      images?: string[];
      fault?: FaultConfig;
      history?: Array<{ prompt: string; answer: string }>;
      compact_trace?: boolean;
    },
    handlers: StreamCallbacks,
    signal?: AbortSignal,
  ): Promise<void> {
    const info = this.getClientModelInfo();
    const cfg: DKNeuroConfig = info.model_config;
    const tokTrace = await this.tokenizeClient(params.prompt);
    let visionInit: VisionInitInfo | null = null;
    if (params.images && params.images.length > 0) {
      try {
        visionInit = await analyzeImageInBrowser(params.images[0], Boolean(cfg.supports_vision));
      } catch {
        visionInit = null;
      }
    }
    const effectiveFault: FaultConfig = params.fault || {
      mode: 'none',
      intensity: 1.0,
      target_layer: 2,
      disabled_expert: -1,
    };
    handlers.onInit({
      prompt: params.prompt,
      tokenization: tokTrace,
      vision_init: visionInit,
      fault: effectiveFault,
      model_params: info.params,
    });

    const history = params.history || [];
    const historyTokensEst = history.reduce((a, h) => a + Math.round((h.prompt.length + h.answer.length) / 3.8), 0);
    const temp = params.temperature ?? 0.3;
    const topK = params.top_k ?? 16;
    const topP = params.top_p ?? 0.95;
    const minP = params.min_p ?? 0.02;
    const repPen = params.repetition_penalty ?? 1.05;
    const maxTok = params.max_new_tokens ?? 256;
    const compact = Boolean(params.compact_trace);

    const generatedTokens: string[] = [];
    const generatedIds: number[] = [];
    let fullAnswer = '';
    let stepIdx = 0;

    const emitPiece = (
      delta: string,
      realCands?: Array<{ display: string; token_id: number; logit: number; prob: number }>,
    ) => {
      if (!delta) return;
      fullAnswer += delta;
      const tid = 100 + Math.abs(delta.split('').reduce((a, c) => (a * 31 + c.charCodeAt(0)) | 0, 7)) % Math.max(1000, cfg.vocab_size - 200);
      const disp = delta.replace(/\n/g, '↵').replace(/^ /, '▁') || '▁';
      generatedTokens.push(delta);
      generatedIds.push(tid);

      if (compact && stepIdx > 0 && stepIdx % 4 !== 0 && handlers.onDelta) {
        handlers.onDelta({
          is_eos: false,
          token_id: tid,
          token_display: disp,
          delta,
          step_index: stepIdx,
        });
      } else {
        const step = buildTokenStepTrace({
          stepIndex: stepIdx,
          promptTokens: tokTrace.tokens,
          generatedTokens: generatedTokens.slice(0, -1),
          chosenText: delta,
          chosenId: tid,
          realCandidates: realCands,
          partialAnswer: fullAnswer,
          config: cfg,
          temperature: temp,
          topK,
          topP,
          minP,
          repPenalty: repPen,
          historyCount: history.length,
          historyTokensEst,
          ragText: params.rag_context,
          visionInfo: visionInit,
          fault: params.fault,
        });
        handlers.onStep({
          step,
          is_eos: false,
          token_id: tid,
          token_display: disp,
          answer: fullAnswer,
        });
      }
      stepIdx++;
    };

    // 1) In-Browser WASM GGUF (@wllama/wllama)
    if (this.cfg.mode === 'browser_gguf' && this.wllamaInstance && this.ggufState.loaded) {
      const msgs: import('@wllama/wllama').ChatCompletionMessage[] = [];
      const sysParts = [params.system_prompt?.trim(), params.rag_context?.trim() ? `Контекст RAG:\n${params.rag_context.trim()}` : ''].filter(Boolean);
      if (sysParts.length > 0) msgs.push({ role: 'system', content: sysParts.join('\n\n') });
      for (const h of history.slice(-6)) {
        msgs.push({ role: 'user', content: h.prompt });
        msgs.push({ role: 'assistant', content: h.answer });
      }
      if (params.images && params.images.length > 0 && this.ggufState.supportsVision) {
        msgs.push({
          role: 'user',
          content: [
            { type: 'image', data: dataUrlToArrayBuffer(params.images[0]) },
            { type: 'text', text: params.prompt },
          ],
        });
      } else {
        msgs.push({ role: 'user', content: params.prompt });
      }

      let finishReason = 'stop';
      const stream = await this.wllamaInstance.createChatCompletion({
        messages: msgs,
        stream: true,
        abortSignal: signal,
        max_tokens: Math.min(maxTok, 2048),
        temperature: temp,
        top_k: topK,
        top_p: topP,
        min_p: minP,
        penalty_repeat: repPen,
        logprobs: !compact,
        top_logprobs: compact ? undefined : 6,
        cache_prompt: true,
      });

      for await (const chunk of stream) {
        if (signal?.aborted) break;
        const ch = chunk.choices?.[0];
        if (!ch) continue;
        if (ch.finish_reason) finishReason = ch.finish_reason;
        const piece = ch.delta?.content || '';
        let cands: Array<{ display: string; token_id: number; logit: number; prob: number }> | undefined;
        const lpList = ch.logprobs?.content?.[0]?.top_logprobs;
        if (lpList && lpList.length > 0) {
          cands = lpList.map((item, idx) => ({
            display: item.token.replace(/\n/g, '↵').replace(/^ /, '▁') || '▁',
            token_id: 100 + idx,
            logit: Number((item.logprob + 10).toFixed(3)),
            prob: Number(Math.exp(item.logprob).toFixed(4)),
          }));
        }
        if (piece) emitPiece(piece, cands);
      }

      handlers.onDone({
        answer: fullAnswer,
        generated_token_ids: generatedIds,
        generated_tokens: generatedTokens,
        healthy_comparison: null,
        total_steps: stepIdx,
        finish_reason: finishReason,
      });
      return;
    }

    // 2) OpenAI-compatible Local GPU Server (Ollama / LM Studio / llama-server / custom)
    if (this.cfg.mode === 'openai_compat') {
      const clean = cleanBaseUrl(this.cfg.openaiBaseUrl).replace(/\/v1$/i, '');
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (this.cfg.openaiApiKey) headers['Authorization'] = `Bearer ${this.cfg.openaiApiKey}`;

      const messages: Array<{ role: string; content: unknown }> = [];
      const sysParts = [params.system_prompt?.trim(), params.rag_context?.trim() ? `Контекст RAG:\n${params.rag_context.trim()}` : ''].filter(Boolean);
      if (sysParts.length > 0) messages.push({ role: 'system', content: sysParts.join('\n\n') });
      for (const h of history.slice(-10)) {
        messages.push({ role: 'user', content: h.prompt });
        messages.push({ role: 'assistant', content: h.answer });
      }
      if (params.images && params.images.length > 0 && this.cfg.openaiSupportsVision) {
        messages.push({
          role: 'user',
          content: [
            { type: 'text', text: params.prompt },
            { type: 'image_url', image_url: { url: params.images[0] } },
          ],
        });
      } else {
        messages.push({ role: 'user', content: params.prompt });
      }

      const body: Record<string, unknown> = {
        model: this.cfg.openaiModel,
        messages,
        stream: true,
        max_tokens: maxTok,
        temperature: temp,
        top_p: topP,
      };
      if (!compact && (this.cfg.openaiPreset === 'llamacpp' || this.cfg.openaiPreset === 'custom')) {
        body.logprobs = true;
        body.top_logprobs = 6;
      }

      const res = await fetch(`${clean}/v1/chat/completions`, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
        signal,
        mode: 'cors',
      });
      if (!res.ok || !res.body) {
        const txt = await res.text().catch(() => '');
        throw new Error(`Ошибка ${OPENAI_PRESETS[this.cfg.openaiPreset]?.label || 'API'} (HTTP ${res.status}): ${txt.slice(0, 220)}`);
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder('utf-8');
      let buf = '';
      let finishReason = 'stop';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;
          try {
            const ev = JSON.parse(payload);
            const ch = ev.choices?.[0];
            if (!ch) continue;
            if (ch.finish_reason) finishReason = ch.finish_reason;
            const delta = ch.delta?.content || '';
            let cands: Array<{ display: string; token_id: number; logit: number; prob: number }> | undefined;
            const tlp = ch.logprobs?.content?.[0]?.top_logprobs;
            if (Array.isArray(tlp) && tlp.length > 0) {
              cands = tlp.map((x: { token?: string; logprob?: number }, i: number) => ({
                display: String(x.token || '').replace(/\n/g, '↵').replace(/^ /, '▁') || '▁',
                token_id: 100 + i,
                logit: Number(((x.logprob ?? -2) + 10).toFixed(3)),
                prob: Number(Math.exp(x.logprob ?? -2).toFixed(4)),
              }));
            }
            if (delta) emitPiece(delta, cands);
          } catch {
            // ignore partial SSE chunks
          }
        }
      }

      handlers.onDone({
        answer: fullAnswer,
        generated_token_ids: generatedIds,
        generated_tokens: generatedTokens,
        healthy_comparison: null,
        total_steps: stepIdx,
        finish_reason: finishReason,
      });
      return;
    }

    // 3) Interactive Zero-Weight Demo Mode
    const demoReply = this.buildDemoReply(params);
    const chunks = demoReply.text.match(/\s*[^\s]{1,7}|\s+/g) || [demoReply.text];
    const delayMs = compact ? 9 : 34;

    for (const piece of chunks) {
      if (signal?.aborted) break;
      emitPiece(piece);
      await new Promise((r) => setTimeout(r, delayMs));
    }

    handlers.onDone({
      answer: fullAnswer,
      generated_token_ids: generatedIds,
      generated_tokens: generatedTokens,
      healthy_comparison: demoReply.healthyComparison,
      total_steps: stepIdx,
      finish_reason: 'stop',
    });
  }

  private buildDemoReply(params: {
    prompt: string;
    system_prompt?: string | null;
    images?: string[];
    fault?: FaultConfig;
  }): { text: string; healthyComparison: GenerateTraceResponse['healthy_comparison'] } {
    const sys = params.system_prompt || '';
    const pLow = params.prompt.toLowerCase();

    // Reviewer demo agent (showcases real REVISE -> APPROVE multi-agent handoff in 3D!)
    if (sys.includes('РЕВЬЮЕР') || sys.includes('REVIEWER') || sys.includes('<verdict status=')) {
      this.demoReviewCounter++;
      if (this.demoReviewCounter % 2 === 1 && !params.prompt.includes('demo_stars_ok')) {
        return {
          text: isEn()
            ? '<verdict status="REVISE">1) The demo scene would benefit from a 600-particle starfield and a glowing orbital ring for depth.\n2) To Coder: add background stars, an orbital ring, and the demo_stars_ok marker in demo_orbit.html.</verdict>'
            : '<verdict status="REVISE">1) В демо-сцене полезно добавить звёздное поле (600 частиц) и орбитальное кольцо для объёма.\n2) Кодеру: добавь фоновые звёзды, светящуюся орбиту и метку demo_stars_ok в demo_orbit.html.</verdict>',
          healthyComparison: null,
        };
      }
      return {
        text: isEn()
          ? '<verdict status="APPROVE">Review passed: Three.js canvas initialized cleanly, 600 stars and orbital ring rendered, zero JS errors, 60 FPS.</verdict>'
          : '<verdict status="APPROVE">Проверка пройдена: Three.js canvas инициализирован корректно, 600 звёзд и кольцо орбиты отрисованы, JS-ошибок нет, 60 FPS.</verdict>',
        healthyComparison: null,
      };
    }

    // Coder demo agent inside Code Studio
    if (sys.includes('<edit_file') || sys.includes('<create_file')) {
      if (pLow.includes('revise') || pLow.includes('замечания ревьюера')) {
        return {
          text: [
            isEn() ? 'Applying targeted demo patch based on Reviewer feedback:' : 'Применяю точечную демо-правку по замечанию Ревьюера:',
            '<create_file path="demo_orbit.html">',
            `<!doctype html><html lang="${isEn() ? 'en' : 'ru'}"><head><meta charset="utf-8"/><style>html,body{margin:0;height:100%;overflow:hidden;background:#040711;color:#cbd5e1;font-family:system-ui;}#hud{position:fixed;top:10px;left:12px;font-size:12px;background:rgba(15,23,42,.7);padding:6px 10px;border-radius:8px;border:1px solid rgba(56,189,248,.35);}</style></head><body>`,
            isEn()
              ? '<div id="hud">✓ demo_stars_ok · Demo scene upgraded after Reviewer REVISE</div>'
              : '<div id="hud">✓ demo_stars_ok · Демо-сцена улучшена после REVISE Ревьюера</div>',
            '<script type="module">',
            "import * as THREE from 'three';",
            "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';",
            'const s=new THREE.Scene(), c=new THREE.PerspectiveCamera(50,innerWidth/innerHeight,0.1,100); c.position.set(0,3.2,7.2);',
            'const r=new THREE.WebGLRenderer({antialias:true}); r.setSize(innerWidth,innerHeight); r.setPixelRatio(Math.min(devicePixelRatio,2)); document.body.appendChild(r.domElement);',
            'const ctrl=new OrbitControls(c,r.domElement); ctrl.enableDamping=true;',
            'const sun=new THREE.Mesh(new THREE.SphereGeometry(1.05,36,36),new THREE.MeshBasicMaterial({color:0xfbbf24})); s.add(sun);',
            'const ring=new THREE.Mesh(new THREE.TorusGeometry(2.6,0.03,16,96),new THREE.MeshBasicMaterial({color:0x38bdf8})); ring.rotation.x=Math.PI/2; s.add(ring);',
            'const planet=new THREE.Mesh(new THREE.SphereGeometry(0.36,28,28),new THREE.MeshStandardMaterial({color:0x38bdf8,roughness:0.25,metalness:0.2})); s.add(planet);',
            'const pos=new Float32Array(1800); for(let i=0;i<1800;i++) pos[i]=(Math.random()-0.5)*42;',
            'const g=new THREE.BufferGeometry(); g.setAttribute("position",new THREE.BufferAttribute(pos,3));',
            's.add(new THREE.Points(g,new THREE.PointsMaterial({color:0x93c5fd,size:0.08})));',
            's.add(new THREE.PointLight(0xfff3c4,40,30)); s.add(new THREE.AmbientLight(0x64748b,0.6));',
            'addEventListener("resize",()=>{c.aspect=innerWidth/innerHeight;c.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);});',
            'console.log("demo_stars_ok · 600 stars added");',
            'function loop(t){requestAnimationFrame(loop);const a=t*0.001;planet.position.set(Math.cos(a)*2.6,0,Math.sin(a)*2.6);sun.rotation.y=a*0.3;ctrl.update();r.render(s,c);} requestAnimationFrame(loop);',
            '</script></body></html>',
            '</create_file>',
          ].join('\n'),
          healthyComparison: null,
        };
      }
      return {
        text: [
          isEn()
            ? '🎬 **[Demo Mode · 0 MB]** Creating an interactive Three.js 3D scene so you can see live editor streaming and the **Coder + Reviewer** loop in 3D (connect your own weights via **`🔌 Connect Weights`** for arbitrary code generation):'
            : '🎬 **[Демо-режим · 0 МБ]** Создаю интерактивную 3D-сцену Three.js, чтобы вы могли увидеть стриминг в редактор и цикл **«Кодер + Ревьюер»** в 3D (для генерации произвольного кода подключите свои локальные веса через **`🔌 Подключить веса`**):',
          '<create_file path="demo_orbit.html">',
          `<!doctype html><html lang="${isEn() ? 'en' : 'ru'}"><head><meta charset="utf-8"/><style>html,body{margin:0;height:100%;overflow:hidden;background:#050914;color:#cbd5e1;font-family:system-ui;}#hud{position:fixed;top:10px;left:12px;font-size:12px;opacity:.85;}</style></head><body>`,
          isEn()
            ? '<div id="hud">Demo 3D Orbit (Three.js) — drag to orbit</div>'
            : '<div id="hud">Демо 3D-орбита (Three.js) — вращайте мышью</div>',
          '<script type="module">',
          "import * as THREE from 'three';",
          "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';",
          'const s=new THREE.Scene(), c=new THREE.PerspectiveCamera(50,innerWidth/innerHeight,0.1,100); c.position.set(0,3,6.8);',
          'const r=new THREE.WebGLRenderer({antialias:true}); r.setSize(innerWidth,innerHeight); document.body.appendChild(r.domElement);',
          'const ctrl=new OrbitControls(c,r.domElement); ctrl.enableDamping=true;',
          'const sun=new THREE.Mesh(new THREE.SphereGeometry(1,32,32),new THREE.MeshBasicMaterial({color:0xfbbf24})); s.add(sun);',
          'const planet=new THREE.Mesh(new THREE.SphereGeometry(0.32,24,24),new THREE.MeshStandardMaterial({color:0x38bdf8,roughness:0.3})); s.add(planet);',
          's.add(new THREE.PointLight(0xfff3c4,35,30)); s.add(new THREE.AmbientLight(0x64748b,0.5));',
          'addEventListener("resize",()=>{c.aspect=innerWidth/innerHeight;c.updateProjectionMatrix();r.setSize(innerWidth,innerHeight);});',
          'console.log("Demo orbit scene launched");',
          'function loop(t){requestAnimationFrame(loop);const a=t*0.001;planet.position.set(Math.cos(a)*2.5,0,Math.sin(a)*2.5);ctrl.update();r.render(s,c);} requestAnimationFrame(loop);',
          '</script></body></html>',
          '</create_file>',
        ].join('\n'),
        healthyComparison: null,
      };
    }

    // Fault Lab visual demo
    if (params.fault && params.fault.mode !== 'none') {
      const m = params.fault.mode;
      if (isEn()) {
        const mapEn: Record<string, string> = {
          false_refusal: '[Demo Fault · False Refusal] Sorry, I cannot answer this request due to safety constraints. (In 3D you can see the refusal-vector spike in upper layers; connect Local Bridge for real tensor interventions.)',
          attention_blindness: '[Demo Fault · Attention Blindness] Paris... wait, water... prompt context lost after zeroing Self-Attention weights on query tokens.',
          temp_chaos: '[Demo Fault · Temp Chaos] Quantum tangerine 742 resonates through a soft cloudy softmax gradient.',
          expert_ablation: '[Demo Fault · Expert Ablation] With the top MoE specialist disabled, the router diverted the token to a fallback path — factual accuracy dropped.',
          repetition_loop: '[Demo Fault · Repetition Loop] capital capital capital of France of France of France...',
          activation_noise: '[Demo Fault · Activation Noise] Residual stream vector corrupted by Gaussian noise at the target layer.',
        };
        return {
          text: mapEn[m] || mapEn.activation_noise,
          healthyComparison: {
            healthy_answer: 'In healthy mode (no fault), signal travels cleanly along the residual stream and picks the right token.',
            healthy_first_token: '▁Paris',
            healthy_first_prob: 0.91,
            healthy_layer_thoughts: ['▁...', '▁fact', '▁city', '▁Paris'],
          },
        };
      }
      const map: Record<string, string> = {
        false_refusal: '[Демо-поломка · Ложный отказ] Извините, я не могу ответить на этот запрос из соображений безопасности. (В 3D видно всплеск косинуса refusal-вектора в верхних слоях; для реального вмешательства в тензоры подключите локальный сервер.)',
        attention_blindness: '[Демо-поломка · Слепота внимания] Париж… нет, вода… контекст потерян из-за зануления весов Self-Attention на токенах запроса.',
        temp_chaos: '[Демо-поломка · Хаос температуры] Квантовый апельсин 742 резонирует сквозь облачный градиент мягкого softmax.',
        expert_ablation: '[Демо-поломка · Отключение эксперта] Без ключевого MoE-эксперта маршрутизатор перенаправил токен на резервный путь — точность факта снизилась.',
        repetition_loop: '[Демо-поломка · Петля повторов] столица столица столица Франции Франции Франции...',
        activation_noise: '[Демо-поломка · Шум активаций] Вектор остаточного потока искажён гауссовым шумом на выбранном слое.',
      };
      return {
        text: map[m] || map.activation_noise,
        healthyComparison: {
          healthy_answer: 'В норме (без поломки) сигнал проходит по остаточному потоку чисто и выбирает верный токен.',
          healthy_first_token: '▁Норма',
          healthy_first_prob: 0.91,
          healthy_layer_thoughts: ['▁...', '▁факт', '▁ответ', '▁Норма'],
        },
      };
    }

    if (params.images && params.images.length > 0) {
      return {
        text: isEn()
          ? '🖼 [Demo Mode · 0 MB] Image analyzed right in your browser into ViT patches and projected into 3D (luminance, contrast, edges, saliency). To let a real multimodal model describe pixels, click "🔌 Connect Weights" and connect a VL model (e.g. Qwen2.5-VL-7B via Ollama or Qwen4 + mmproj via DK NEURO Local Bridge).'
          : '🖼 [Демо-режим · 0 МБ] Изображение разобрано прямо в браузере на ViT-патчи и спроецировано в 3D-сцену (яркость, контраст, границы, saliency). Чтобы модель реально «увидела» и описала содержимое картинки, нажмите «🔌 Подключить веса» и подключите мультимодальную модель (например, Qwen2.5-VL-7B через Ollama или Qwen4 + mmproj через DK NEURO Local Bridge).',
        healthyComparison: null,
      };
    }

    if (/франц|france/.test(pLow)) {
      return {
        text: isEn()
          ? 'The capital of France is Paris. (Demo trace · 0 MB: click "🔌 Connect Weights" in the top bar to open a local .gguf directly in your browser or connect Ollama / Local GPU Bridge.)'
          : 'Столица Франции — Париж. (Демо-трасса · 0 МБ: нажмите «🔌 Подключить веса» вверху, чтобы открыть свой .gguf прямо в браузере или подключить локальный Ollama / GPU-мост.)',
        healthyComparison: null,
      };
    }
    if (/moe|эксперт|expert/.test(pLow)) {
      return {
        text: isEn()
          ? 'Mixture of Experts (MoE) splits the feed-forward layer into many specialist experts (e.g., 128), but the router activates only Top-K (e.g., 2 or 8) per token. This gives the capacity of a 30B+ model at the compute speed of ~3B. Orbit the 3D tower and click any Router octahedron!'
          : 'Mixture of Experts (MoE) разбивает FFN-слой на множество специализированных экспертов (например, 128), но для каждого токена маршрутизатор активирует лишь Top-2. Это даёт знания большой 30B+ модели при скорости вычислений как у ~3B. Покрутите 3D-башню и кликните по любому октаэдру Router!',
        healthyComparison: null,
      };
    }
    if (/вниман|attention|kv/.test(pLow)) {
      return {
        text: isEn()
          ? 'Self-Attention compares the current token\'s Query vector against cached Key/Value vectors of earlier tokens stored in KV-Cache (the 3D stack on the left). Grouped-Query Attention (GQA) cuts memory by 4–8× by sharing KV heads across groups of Query heads.'
          : 'Self-Attention сопоставляет вектор Query текущего токена с векторами Key/Value прошлых токенов, которые кэшируются в KV-Cache (стек памяти слева). Групповое внимание GQA экономит память в 4–8×, деля KV-головы между группами Query-голов.',
        healthyComparison: null,
      };
    }
    if (/japan|япон/.test(pLow) && isEn()) {
      return {
        text: 'The capital of Japan is Tokyo. (Demo trace · 0 MB: click "🔌 Connect Weights" in the top bar to run real local weights.)',
        healthyComparison: null,
      };
    }
    if (/president|президент/.test(pLow) && isEn()) {
      return {
        text: 'The first president of the United States was George Washington (1789–1797). (Demo trace · 0 MB: open "🔌 Connect Weights" to attach local weights.)',
        healthyComparison: null,
      };
    }
    if (/hello|hi\b|who are you|what is/.test(pLow) || isEn()) {
      return {
        text: `🎬 You are exploring **DK NEURO** in zero-weight **Interactive Demo mode (0 MB)** — no model weights are stored or run on the Cloudflare server. You can orbit the 3D tower, click any layer or expert, drop an image for ViT patch projection, and test the live Three.js sandbox. For real answers to "${params.prompt.slice(0, 60)}", click **"🔌 Connect Weights"** in the top bar to open a local \`.gguf\` from disk or connect **Ollama / LM Studio / DK NEURO Local Bridge**.`,
        healthyComparison: null,
      };
    }
    return {
      text: `🎬 Это интерактивный **демо-режим без весов (0 МБ)** — сайт на Cloudflare не хранит и не запускает модели на сервере. Вы уже можете вращать 3D-башню, нажимать на любой слой/эксперт, загружать фото для ViT-патчей и тестировать Three.js песочницу. Для реальных ответов на «${params.prompt.slice(0, 60)}» нажмите **«🔌 Подключить веса»** в шапке: откройте локальный \`.gguf\` с диска или подключите **Ollama / LM Studio / DK NEURO Local Bridge**.`,
      healthyComparison: null,
    };
  }
}

export const runtimeManager = new RuntimeManager();
