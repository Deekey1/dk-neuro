import { isEn } from '../i18n/i18n';

export type UserSystemType =
  | 'apple_silicon'
  | 'nvidia_cuda'
  | 'amd_gpu'
  | 'cpu_only';

export type UserOS = 'macos' | 'windows' | 'linux';

export interface DetectedBrowserCaps {
  os: UserOS;
  osLabel: string;
  isAppleSiliconGuess: boolean;
  gpuRenderer: string;
  cpuThreads: number;
  deviceMemoryHintGb: number | null;
  hasWebGPU: boolean;
  hasWebGL2: boolean;
  hasSharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  hasFilePicker: boolean;
  storageFreeGbHint: number | null;
  isLocalhost: boolean;
  browserName: string;
}

export interface UserHardwareProfile {
  os: UserOS;
  systemType: UserSystemType;
  /** Unified RAM (GB) for Apple Silicon, or dedicated GPU VRAM (GB) for NVIDIA/AMD, or 0 for CPU-only */
  vramGb: number;
  /** System RAM (GB) */
  ramGb: number;
  /** Free disk space (GB), optional user input for download checks */
  diskFreeGb: number;
  /** Whether the user explicitly confirmed/edited their hardware profile */
  configured: boolean;
}

export type FitVerdictLevel = 'optimal' | 'tight' | 'incompatible';

export interface CuratedModelSpec {
  id: string;
  name: string;
  publisher: string;
  paramsLabel: string;
  arch: string;
  quant: string;
  downloadGb: number;
  mmprojGb: number;
  kvReserveGb: number;
  contextK: number;
  supportsVision: boolean;
  goodForCoding: boolean;
  goodForAgents: boolean;
  browserWasmCapable: boolean;
  estTokSNote: string;
  ollamaTag: string;
  hfRepo: string;
  hfUrl: string;
  summary: string;
  caution?: string;
}

export interface ModelCompatibilityResult {
  localLevel: FitVerdictLevel;
  localBadge: string;
  localReason: string;
  browserLevel: FitVerdictLevel;
  browserBadge: string;
  browserReason: string;
  totalDownloadGb: number;
  diskRecommendedGb: number;
  diskOk: boolean;
  minMemoryNeededGb: number;
  availablePoolGb: number;
  /** True if download/load should trigger an explicit confirmation warning */
  needsWarning: boolean;
}

const PROFILE_STORAGE_KEY = 'dk_neuro_hw_profile_v1';

export const SITE_PUBLIC_URL = 'https://dkneuro.agentsboard.net';

export const BROWSER_WASM_SAFE_GB = 2.2;
export const BROWSER_WASM_MAX_GB = 3.6;

export const CURATED_MODELS: CuratedModelSpec[] = [
  {
    id: 'smollm2-360m-q8',
    name: 'SmolLM2-360M-Instruct',
    publisher: 'HuggingFaceTB',
    paramsLabel: '0.36B Dense',
    arch: 'Llama · Dense',
    quant: 'Q8_0',
    downloadGb: 0.39,
    mmprojGb: 0,
    kvReserveGb: 0.4,
    contextK: 8,
    supportsVision: false,
    goodForCoding: false,
    goodForAgents: false,
    browserWasmCapable: true,
    estTokSNote: '18–45 t/s (WASM) · 180+ t/s (GPU)',
    ollamaTag: 'smollm2:360m',
    hfRepo: 'HuggingFaceTB/SmolLM2-360M-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF',
    summary: 'Ультралёгкий тест для мгновенного запуска прямо во вкладке браузера (EN, базовый диалог).',
    caution: 'Слабо знает русский язык и не подходит для сложного кодинга — идеальна для проверки 3D-токенов.',
  },
  {
    id: 'qwen2.5-0.5b-q4',
    name: 'Qwen2.5-0.5B-Instruct',
    publisher: 'Alibaba Qwen',
    paramsLabel: '0.5B Dense',
    arch: 'Qwen2 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 0.49,
    mmprojGb: 0,
    kvReserveGb: 0.5,
    contextK: 16,
    supportsVision: false,
    goodForCoding: false,
    goodForAgents: false,
    browserWasmCapable: true,
    estTokSNote: '15–38 t/s (WASM) · 160+ t/s (GPU)',
    ollamaTag: 'qwen2.5:0.5b',
    hfRepo: 'Qwen/Qwen2.5-0.5B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF',
    summary: 'Самая компактная модель с базовой поддержкой русского и английского для браузерного WASM.',
  },
  {
    id: 'llama-3.2-1b-q4',
    name: 'Llama-3.2-1B-Instruct',
    publisher: 'Meta',
    paramsLabel: '1.2B Dense',
    arch: 'Llama3 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 0.81,
    mmprojGb: 0,
    kvReserveGb: 0.6,
    contextK: 16,
    supportsVision: false,
    goodForCoding: false,
    goodForAgents: false,
    browserWasmCapable: true,
    estTokSNote: '10–24 t/s (WASM) · 140+ t/s (GPU)',
    ollamaTag: 'llama3.2:1b',
    hfRepo: 'bartowski/Llama-3.2-1B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF',
    summary: 'Быстрая 1B-модель для браузера и слабых ноутбуков (от 4 ГБ RAM).',
  },
  {
    id: 'qwen2.5-coder-1.5b-q4',
    name: 'Qwen2.5-Coder-1.5B-Instruct',
    publisher: 'Alibaba Qwen',
    paramsLabel: '1.5B Dense',
    arch: 'Qwen2 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 1.12,
    mmprojGb: 0,
    kvReserveGb: 0.8,
    contextK: 16,
    supportsVision: false,
    goodForCoding: true,
    goodForAgents: false,
    browserWasmCapable: true,
    estTokSNote: '7–18 t/s (WASM) · 110+ t/s (GPU)',
    ollamaTag: 'qwen2.5-coder:1.5b',
    hfRepo: 'Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF',
    summary: 'Лучший выбор для запуска .gguf прямо в браузере с поддержкой RU/EN и простых скриптов.',
  },
  {
    id: 'qwen2.5-3b-q4',
    name: 'Qwen2.5-3B-Instruct',
    publisher: 'Alibaba Qwen',
    paramsLabel: '3.1B Dense',
    arch: 'Qwen2 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 1.93,
    mmprojGb: 0,
    kvReserveGb: 1.1,
    contextK: 16,
    supportsVision: false,
    goodForCoding: true,
    goodForAgents: false,
    browserWasmCapable: true,
    estTokSNote: '4–10 t/s (WASM) · 85+ t/s (GPU)',
    ollamaTag: 'qwen2.5:3b',
    hfRepo: 'Qwen/Qwen2.5-3B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF',
    summary: 'Уверенный русский язык и логика. Верхняя комфортная граница для браузерного WASM (~2 ГБ).',
    caution: 'В браузере загрузка займёт 10–30 с и потребует ~3.5 ГБ свободной RAM; для скорости лучше Ollama.',
  },
  {
    id: 'qwen2.5-coder-7b-q4',
    name: 'Qwen2.5-Coder-7B-Instruct',
    publisher: 'Alibaba Qwen',
    paramsLabel: '7.6B Dense',
    arch: 'Qwen2 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 4.68,
    mmprojGb: 0,
    kvReserveGb: 1.8,
    contextK: 32,
    supportsVision: false,
    goodForCoding: true,
    goodForAgents: true,
    browserWasmCapable: false,
    estTokSNote: '45–90 t/s (8–12 ГБ VRAM / Mac 16 ГБ)',
    ollamaTag: 'qwen2.5-coder:7b',
    hfRepo: 'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF',
    summary: 'Оптимум для ноутбуков и GPU с 8+ ГБ VRAM. Умеет HTML/Three.js, Python и точечные правки.',
    caution: 'Слишком велика для вкладки браузера (WASM) — запускайте через Ollama, LM Studio или Local Bridge.',
  },
  {
    id: 'qwen2.5-vl-7b-q4',
    name: 'Qwen2.5-VL-7B-Instruct (+ Vision)',
    publisher: 'Alibaba Qwen',
    paramsLabel: '7.6B + ViT',
    arch: 'Qwen2.5-VL · Native Vision',
    quant: 'Q4_K_M + mmproj',
    downloadGb: 4.7,
    mmprojGb: 1.35,
    kvReserveGb: 2.2,
    contextK: 16,
    supportsVision: true,
    goodForCoding: true,
    goodForAgents: true,
    browserWasmCapable: false,
    estTokSNote: '35–75 t/s (12 ГБ VRAM / Mac 16 ГБ)',
    ollamaTag: 'qwen2.5vl:7b',
    hfRepo: 'unsloth/Qwen2.5-VL-7B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF',
    summary: 'Компактная мультимодальная модель: «видит» картинки и скриншоты превью в 3D Vision Stage.',
    caution: 'Для Vision требуется файл mmproj (+1.35 ГБ к скачиванию). Только через локальный GPU-мост.',
  },
  {
    id: 'qwen2.5-coder-14b-q4',
    name: 'Qwen2.5-Coder-14B-Instruct',
    publisher: 'Alibaba Qwen',
    paramsLabel: '14.7B Dense',
    arch: 'Qwen2 · GQA',
    quant: 'Q4_K_M',
    downloadGb: 8.99,
    mmprojGb: 0,
    kvReserveGb: 2.8,
    contextK: 32,
    supportsVision: false,
    goodForCoding: true,
    goodForAgents: true,
    browserWasmCapable: false,
    estTokSNote: '28–60 t/s (16 ГБ VRAM / Mac 24 ГБ)',
    ollamaTag: 'qwen2.5-coder:14b',
    hfRepo: 'Qwen/Qwen2.5-Coder-14B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF',
    summary: 'Сильный агент-кодер и ревьюер для RTX 4060 Ti 16GB / 4080 / 3090 / Mac 24–32 ГБ.',
  },
  {
    id: 'qwen3-30b-a3b-q4',
    name: 'Qwen3-30B-A3B (MoE · 128 эксп.)',
    publisher: 'Alibaba Qwen',
    paramsLabel: '30.5B (3.3B act.)',
    arch: 'Sparse MoE · 128 experts',
    quant: 'Q4_K_M',
    downloadGb: 18.6,
    mmprojGb: 0,
    kvReserveGb: 3.5,
    contextK: 32,
    supportsVision: false,
    goodForCoding: true,
    goodForAgents: true,
    browserWasmCapable: false,
    estTokSNote: '50–85 t/s (24+ ГБ VRAM / Mac 32+ ГБ)',
    ollamaTag: 'qwen3:30b-a3b',
    hfRepo: 'unsloth/Qwen3-30B-A3B-GGUF',
    hfUrl: 'https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF',
    summary: 'Быстрая MoE-модель: 128 экспертов, активны лишь 3.3B параметров на токен. Отлично для «Кодер + Ревьюер».',
    caution: 'Крупная загрузка (18.6 ГБ). На GPU < 24 ГБ или Mac < 32 ГБ не поместится полностью в VRAM.',
  },
  {
    id: 'qwen3.5-35b-a3b-q4',
    name: 'Qwen4 / Qwen3.5-35B-A3B (+ Vision)',
    publisher: 'Alibaba / Unsloth',
    paramsLabel: '35B (3.0B act.) · MoE',
    arch: 'Sparse MoE · Native Vision',
    quant: 'UD-Q4_K_XL + mmproj BF16',
    downloadGb: 35.4,
    mmprojGb: 1.74,
    kvReserveGb: 5.5,
    contextK: 32,
    supportsVision: true,
    goodForCoding: true,
    goodForAgents: true,
    browserWasmCapable: false,
    estTokSNote: '55–62 t/s (Mac M4 Max 64–128 ГБ / 2×24 ГБ GPU)',
    ollamaTag: 'qwen3:30b-a3b',
    hfRepo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF',
    hfUrl: 'https://huggingface.co/models?search=Qwen+35B+A3B+GGUF',
    summary: 'Флагманская связка DK NEURO: быстрый MoE-кодер, Ревьюер с Vision-аудитом скриншотов и длинный контекст 32K.',
    caution: 'Огромный вес (~37.1 ГБ)! Требуется минимум 48–64 ГБ Unified RAM (Mac) или 48 ГБ VRAM.',
  },
];

export function detectBrowserCapabilities(): DetectedBrowserCaps {
  const ua = (navigator.userAgent || '').toLowerCase();
  const plat = ((navigator as unknown as { userAgentData?: { platform?: string } }).userAgentData?.platform || navigator.platform || '').toLowerCase();

  let os: UserOS = 'linux';
  let osLabel = 'Linux';
  if (plat.includes('mac') || ua.includes('mac os')) {
    os = 'macos';
    osLabel = 'macOS';
  } else if (plat.includes('win') || ua.includes('windows')) {
    os = 'windows';
    osLabel = 'Windows';
  }

  let browserName = 'Браузер';
  if (ua.includes('edg/')) browserName = 'Microsoft Edge';
  else if (ua.includes('chrome/') || ua.includes('crios')) browserName = 'Google Chrome';
  else if (ua.includes('firefox/')) browserName = 'Mozilla Firefox';
  else if (ua.includes('safari/')) browserName = 'Safari';

  let gpuRenderer = 'Не определено (скрыто браузером)';
  let hasWebGL2 = false;
  try {
    const cv = document.createElement('canvas');
    const gl = cv.getContext('webgl2') || cv.getContext('webgl');
    hasWebGL2 = Boolean(cv.getContext('webgl2'));
    if (gl) {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) {
        const raw = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
        if (typeof raw === 'string' && raw.trim()) gpuRenderer = raw.trim();
      } else {
        const raw = gl.getParameter(gl.RENDERER);
        if (typeof raw === 'string' && raw.trim()) gpuRenderer = raw.trim();
      }
    }
  } catch {
    // ignore WebGL probe errors
  }

  const gpuLow = gpuRenderer.toLowerCase();
  const isAppleSiliconGuess =
    os === 'macos' && (gpuLow.includes('apple') || gpuLow.includes('m1') || gpuLow.includes('m2') || gpuLow.includes('m3') || gpuLow.includes('m4'));

  const devMemRaw = (navigator as unknown as { deviceMemory?: number }).deviceMemory;
  const deviceMemoryHintGb = typeof devMemRaw === 'number' && devMemRaw > 0 ? devMemRaw : null;
  const host = window.location.hostname;
  const isLocalhost = host === '127.0.0.1' || host === 'localhost' || host === '::1';

  return {
    os,
    osLabel,
    isAppleSiliconGuess,
    gpuRenderer,
    cpuThreads: Math.max(1, navigator.hardwareConcurrency || 4),
    deviceMemoryHintGb,
    hasWebGPU: typeof navigator !== 'undefined' && 'gpu' in navigator,
    hasWebGL2,
    hasSharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
    crossOriginIsolated: Boolean((window as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated),
    hasFilePicker: typeof (window as unknown as { showOpenFilePicker?: unknown }).showOpenFilePicker === 'function',
    storageFreeGbHint: null,
    isLocalhost,
    browserName,
  };
}

export async function probeStorageEstimateGb(): Promise<number | null> {
  try {
    if (!navigator.storage?.estimate) return null;
    const est = await navigator.storage.estimate();
    if (typeof est.quota === 'number' && typeof est.usage === 'number') {
      return Math.max(0, Math.round(((est.quota - est.usage) / 1024 ** 3) * 10) / 10);
    }
  } catch {
    // ignore
  }
  return null;
}

export function buildDefaultHardwareProfile(caps: DetectedBrowserCaps): UserHardwareProfile {
  const gpuLow = caps.gpuRenderer.toLowerCase();
  let systemType: UserSystemType = 'cpu_only';
  let vramGb = 8;
  let ramGb = 16;

  if (caps.isAppleSiliconGuess) {
    systemType = 'apple_silicon';
    vramGb = 16;
    ramGb = 16;
  } else if (gpuLow.includes('nvidia') || gpuLow.includes('geforce') || gpuLow.includes('rtx') || gpuLow.includes('gtx') || gpuLow.includes('quadro')) {
    systemType = 'nvidia_cuda';
    if (gpuLow.includes('4090') || gpuLow.includes('3090') || gpuLow.includes('5090')) vramGb = 24;
    else if (gpuLow.includes('4080') || gpuLow.includes('4070 ti super') || gpuLow.includes('5080')) vramGb = 16;
    else if (gpuLow.includes('4070') || gpuLow.includes('3080') || gpuLow.includes('3060')) vramGb = 12;
    else vramGb = 8;
    ramGb = 32;
  } else if (gpuLow.includes('amd') || gpuLow.includes('radeon')) {
    systemType = 'amd_gpu';
    vramGb = 12;
    ramGb = 16;
  } else {
    systemType = 'cpu_only';
    vramGb = 0;
    ramGb = caps.deviceMemoryHintGb && caps.deviceMemoryHintGb >= 8 ? 16 : 8;
  }

  return {
    os: caps.os,
    systemType,
    vramGb,
    ramGb,
    diskFreeGb: 50,
    configured: false,
  };
}

export function loadHardwareProfile(caps: DetectedBrowserCaps): UserHardwareProfile {
  try {
    const raw = localStorage.getItem(PROFILE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<UserHardwareProfile>;
      if (parsed && parsed.systemType && typeof parsed.ramGb === 'number') {
        return {
          os: parsed.os || caps.os,
          systemType: parsed.systemType,
          vramGb: typeof parsed.vramGb === 'number' ? parsed.vramGb : 8,
          ramGb: parsed.ramGb,
          diskFreeGb: typeof parsed.diskFreeGb === 'number' ? parsed.diskFreeGb : 50,
          configured: Boolean(parsed.configured),
        };
      }
    }
  } catch {
    // ignore storage errors
  }
  return buildDefaultHardwareProfile(caps);
}

export function saveHardwareProfile(profile: UserHardwareProfile): void {
  try {
    localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(profile));
  } catch {
    // ignore
  }
}

export function evaluateLocalFileForBrowser(
  fileSizeBytes: number,
  profile: UserHardwareProfile,
): {
  sizeGb: number;
  level: FitVerdictLevel;
  title: string;
  detail: string;
} {
  const sizeGb = fileSizeBytes / 1024 ** 3;
  const estTabRamGb = sizeGb * 1.35 + 0.6;
  const sysRam = profile.systemType === 'apple_silicon' ? profile.vramGb : profile.ramGb;

  if (sizeGb > BROWSER_WASM_MAX_GB) {
    return {
      sizeGb,
      level: 'incompatible',
      title: `❌ Файл слишком велик для браузера (${sizeGb.toFixed(2)} ГБ > ${BROWSER_WASM_MAX_GB} ГБ)`,
      detail:
        'Вкладка браузера (WASM32) упадёт с ошибкой Out-Of-Memory. Для моделей крупнее ~3.5 ГБ используйте вкладку «⚡ Локальный GPU» (Ollama / LM Studio / DK NEURO Local Bridge) — там веса запустятся на полной скорости без ограничений браузера.',
    };
  }
  if (estTabRamGb > sysRam * 0.78) {
    return {
      sizeGb,
      level: 'incompatible',
      title: `❌ Недостаточно RAM для WASM (~${estTabRamGb.toFixed(1)} ГБ нужно, у вас ${sysRam} ГБ)`,
      detail: 'Браузер + ОС заберут оставшуюся память, вкладка может закрыться или сильно зависнуть.',
    };
  }
  if (sizeGb > BROWSER_WASM_SAFE_GB || estTabRamGb > sysRam * 0.58) {
    return {
      sizeGb,
      level: 'tight',
      title: `⚠️ На грани лимита браузера (${sizeGb.toFixed(2)} ГБ)`,
      detail: `Загрузка займёт 10–40 секунд и потребует ~${estTabRamGb.toFixed(1)} ГБ RAM. Закройте лишние вкладки или подключите Ollama/Local Bridge для ускорения в 5–15×.`,
    };
  }
  return {
    sizeGb,
    level: 'optimal',
    title: `✅ Подходит для запуска в браузере (${sizeGb.toFixed(2)} ГБ)`,
    detail: `Файл читается локально кусками (File.slice) и НЕ отправляется на сервер. Ориентировочно потребуется ~${estTabRamGb.toFixed(1)} ГБ RAM.`,
  };
}

export function evaluateModelFit(
  model: CuratedModelSpec,
  profile: UserHardwareProfile,
): ModelCompatibilityResult {
  const totalDownloadGb = Math.round((model.downloadGb + model.mmprojGb) * 100) / 100;
  const diskRecommendedGb = Math.round((totalDownloadGb * 1.15 + 0.5) * 10) / 10;
  const diskOk = profile.diskFreeGb >= diskRecommendedGb;
  const minMemoryNeededGb = Math.round((totalDownloadGb + model.kvReserveGb) * 10) / 10;

  // 1) Browser WASM verdict
  let browserLevel: FitVerdictLevel = 'incompatible';
  let browserBadge = '❌ Не для браузера';
  let browserReason = `Вес ${totalDownloadGb.toFixed(2)} ГБ превышает лимит WASM-вкладки (~${BROWSER_WASM_MAX_GB} ГБ). Запускайте через локальный GPU-мост.`;
  const effectiveSysRam = profile.systemType === 'apple_silicon' ? profile.vramGb : profile.ramGb;

  if (model.browserWasmCapable && totalDownloadGb <= BROWSER_WASM_MAX_GB) {
    const neededTab = totalDownloadGb * 1.35 + 0.6;
    if (neededTab > effectiveSysRam * 0.78) {
      browserLevel = 'incompatible';
      browserBadge = '❌ Мало RAM';
      browserReason = `Вкладке нужно ~${neededTab.toFixed(1)} ГБ RAM (указано ${effectiveSysRam} ГБ).`;
    } else if (totalDownloadGb <= BROWSER_WASM_SAFE_GB) {
      browserLevel = 'optimal';
      browserBadge = '✅ Пойдёт в браузере';
      browserReason = `Компактный .gguf (${totalDownloadGb.toFixed(2)} ГБ) — можно открыть прямо с диска без установки софта.`;
    } else {
      browserLevel = 'tight';
      browserBadge = '⚠️ В браузере туго';
      browserReason = `Около предела WASM (${totalDownloadGb.toFixed(2)} ГБ). Лучше закрыть лишние вкладки или использовать Ollama.`;
    }
  }

  // 2) Local Native / GPU verdict
  let localLevel: FitVerdictLevel = 'incompatible';
  let localBadge = '❌ Не поместится';
  let localReason = '';
  let availablePoolGb = 0;

  if (profile.systemType === 'apple_silicon') {
    const ratio = profile.vramGb >= 64 ? 0.80 : profile.vramGb >= 24 ? 0.75 : 0.68;
    availablePoolGb = Math.round(profile.vramGb * ratio * 10) / 10;
    if (minMemoryNeededGb <= availablePoolGb * 0.92) {
      localLevel = 'optimal';
      localBadge = '✅ Отлично (Metal GPU)';
      localReason = `Нужно ~${minMemoryNeededGb} ГБ из ~${availablePoolGb} ГБ доступных Metal (при ${profile.vramGb} ГБ Unified RAM).`;
    } else if (totalDownloadGb <= availablePoolGb * 1.02) {
      localLevel = 'tight';
      localBadge = '⚠️ Впритык (меньше контекст)';
      localReason = `Вес ${totalDownloadGb} ГБ помещается, но с KV-Cache (~${minMemoryNeededGb} ГБ) будет впритык для ${profile.vramGb} ГБ Mac — снизьте контекст до 4K–8K.`;
    } else {
      localLevel = 'incompatible';
      localBadge = '❌ Не скачивайте (своп/OOM)';
      localReason = `Требуется ~${minMemoryNeededGb} ГБ, а macOS отдаёт GPU ~${availablePoolGb} ГБ из ${profile.vramGb} ГБ Unified RAM. Возможен сильный своп или краш!`;
    }
  } else if (profile.systemType === 'nvidia_cuda' || profile.systemType === 'amd_gpu') {
    const gpuTag = profile.systemType === 'nvidia_cuda' ? 'CUDA' : 'ROCm/Vulkan';
    const usableVram = Math.round(profile.vramGb * 0.90 * 10) / 10;
    const hybridPool = Math.round((usableVram + profile.ramGb * 0.58) * 10) / 10;
    availablePoolGb = usableVram;
    if (minMemoryNeededGb <= usableVram) {
      localLevel = 'optimal';
      localBadge = `✅ Полностью в VRAM (${gpuTag})`;
      localReason = `Нужно ~${minMemoryNeededGb} ГБ из ${profile.vramGb} ГБ VRAM — максимальная скорость на GPU.`;
    } else if (minMemoryNeededGb <= hybridPool && totalDownloadGb <= profile.vramGb * 1.85) {
      localLevel = 'tight';
      localBadge = '⚠️ Частично в RAM (медленно)';
      localReason = `Не влезает целиком в ${profile.vramGb} ГБ VRAM (~${minMemoryNeededGb} ГБ нужно). Часть слоёв уйдёт в RAM (${profile.ramGb} ГБ) — скорость упадёт в 3–6×.`;
    } else {
      localLevel = 'incompatible';
      localBadge = '❌ Не поместится в VRAM';
      localReason = `Нужно ~${minMemoryNeededGb} ГБ, а у видеокарты ${profile.vramGb} ГБ VRAM (и ${profile.ramGb} ГБ RAM). Модель не запустится или будет работать < 1 ток/с!`;
    }
  } else {
    // CPU only
    availablePoolGb = Math.round(profile.ramGb * 0.65 * 10) / 10;
    if (minMemoryNeededGb <= availablePoolGb && totalDownloadGb <= 5.5) {
      localLevel = totalDownloadGb <= 2.2 ? 'optimal' : 'tight';
      localBadge = totalDownloadGb <= 2.2 ? '✅ Пойдёт на CPU' : '⚠️ Только CPU (медленно)';
      localReason = `Нужно ~${minMemoryNeededGb} ГБ RAM из ~${availablePoolGb} ГБ свободных. Без дискретной GPU генерация 2–12 ток/с.`;
    } else if (minMemoryNeededGb <= availablePoolGb) {
      localLevel = 'tight';
      localBadge = '⚠️ Очень медленно (CPU)';
      localReason = `Поместится в ${profile.ramGb} ГБ RAM, но без GPU модель ${model.paramsLabel} будет отвечать очень медленно (0.5–3 ток/с).`;
    } else {
      localLevel = 'incompatible';
      localBadge = '❌ Мало RAM — не скачивайте';
      localReason = `Нужно ~${minMemoryNeededGb} ГБ, а безопасно доступно ~${availablePoolGb} ГБ из ${profile.ramGb} ГБ RAM.`;
    }
  }

  if (!diskOk && localLevel === 'optimal') {
    localLevel = 'tight';
    localBadge = '⚠️ Мало места на диске';
    localReason = `Не хватает свободного места: нужно ~${diskRecommendedGb} ГБ (указано ${profile.diskFreeGb} ГБ).`;
  }

  return {
    localLevel,
    localBadge,
    localReason,
    browserLevel,
    browserBadge,
    browserReason,
    totalDownloadGb,
    diskRecommendedGb,
    diskOk,
    minMemoryNeededGb,
    availablePoolGb,
    needsWarning: localLevel === 'incompatible' || !diskOk || totalDownloadGb >= 10,
  };
}

export function systemTypeLabel(st: UserSystemType): string {
  switch (st) {
    case 'apple_silicon':
      return 'Apple Silicon (Mac Unified RAM · Metal)';
    case 'nvidia_cuda':
      return 'NVIDIA GPU (CUDA)';
    case 'amd_gpu':
      return 'AMD GPU (ROCm / Vulkan)';
    default:
      return 'Только CPU (без дискретной GPU)';
  }
}

export function pickRecommendedModels(profile: UserHardwareProfile): {
  bestLocal: CuratedModelSpec;
  bestBrowser: CuratedModelSpec;
} {
  const optimalLocal = CURATED_MODELS.filter((m) => evaluateModelFit(m, profile).localLevel === 'optimal');
  const bestLocal = optimalLocal.length > 0 ? optimalLocal[optimalLocal.length - 1] : CURATED_MODELS[1];
  const optimalBrowser = CURATED_MODELS.filter((m) => evaluateModelFit(m, profile).browserLevel === 'optimal');
  const bestBrowser = optimalBrowser.length > 0 ? optimalBrowser[optimalBrowser.length - 1] : CURATED_MODELS[1];
  return { bestLocal, bestBrowser };
}

export function buildPersonalizedAgentPrompt(
  profile: UserHardwareProfile,
  scenario: 'ollama' | 'bridge' | 'api',
): string {
  const { bestLocal, bestBrowser } = pickRecommendedModels(profile);
  const osTxt = profile.os === 'macos' ? 'macOS' : profile.os === 'windows' ? 'Windows' : 'Linux';
  const totalBestGb = (bestLocal.downloadGb + bestLocal.mmprojGb).toFixed(1);

  if (isEn()) {
    const sysLabelEn =
      profile.systemType === 'apple_silicon'
        ? 'Apple Silicon (Mac Unified RAM · Metal)'
        : profile.systemType === 'nvidia_cuda'
          ? 'NVIDIA GPU (CUDA)'
          : profile.systemType === 'amd_gpu'
            ? 'AMD GPU (ROCm / Vulkan)'
            : 'CPU only (no discrete GPU)';
    const memEn =
      profile.systemType === 'apple_silicon'
        ? `${profile.vramGb} GB Unified RAM (Metal)`
        : profile.systemType === 'cpu_only'
          ? `CPU only, ${profile.ramGb} GB RAM`
          : `${profile.vramGb} GB VRAM + ${profile.ramGb} GB RAM (${sysLabelEn})`;

    const headerEn = [
      `Help me connect local LLM weights to the DK NEURO web app (${SITE_PUBLIC_URL}).`,
      `Full AI-agent specification is also available at: ${SITE_PUBLIC_URL}/agent-guide.md`,
      '',
      'My system profile (re-verify with real commands before downloading anything!):',
      `- OS: ${osTxt}`,
      `- Type & Memory: ${memEn}`,
      `- Free disk space (est.): ~${profile.diskFreeGb} GB`,
      `- Recommended local model: ${bestLocal.name} (~${totalBestGb} GB, ollama: ${bestLocal.ollamaTag})`,
      `- Zero-install browser alternative (WASM .gguf): ${bestBrowser.name} (~${bestBrowser.downloadGb.toFixed(2)} GB)`,
      '',
      'MANDATORY RULES:',
      '1. Before downloading any weights, check actual VRAM/RAM and free disk space (sysctl / nvidia-smi / rocm-smi / df -h).',
      '2. ALWAYS state the exact download size in GB upfront and wait for my explicit confirmation before pulling.',
      '3. Never download a model that does not fit safely into my memory.',
      '',
    ];

    if (scenario === 'ollama') {
      const installCmd =
        profile.os === 'macos'
          ? 'brew install ollama && launchctl setenv OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,http://localhost:*,http://127.0.0.1:*" && ollama serve'
          : profile.os === 'windows'
            ? 'winget install Ollama.Ollama  (then setx OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,*" and restart Ollama)'
            : 'curl -fsSL https://ollama.com/install.sh | sh && OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve';
      return [
        ...headerEn,
        'TASK: Install and start Ollama with CORS allowed for https://dkneuro.agentsboard.net:',
        `- Example command for ${osTxt}: ${installCmd}`,
        `- After I confirm the download size (~${totalBestGb} GB), run: ollama pull ${bestLocal.ollamaTag}`,
        '- Verify http://127.0.0.1:11434/v1/models responds and tell me which model to select in DK NEURO → "🔌 Connect Weights" → "⚡ Local GPU" → Ollama.',
      ].join('\n');
    }

    if (scenario === 'bridge') {
      const llamaFlag =
        profile.systemType === 'apple_silicon'
          ? 'CMAKE_ARGS="-DGGML_METAL=on"'
          : profile.systemType === 'nvidia_cuda'
            ? 'CMAKE_ARGS="-DGGML_CUDA=on"'
            : profile.systemType === 'amd_gpu'
              ? 'CMAKE_ARGS="-DGGML_VULKAN=on"'
              : '';
      return [
        ...headerEn,
        'TASK: Start the full DK NEURO Local Bridge (FastAPI on http://127.0.0.1:8000) for 100% features (Vision mmproj, exact activations, Fault Lab, Open Training, Python/Node/Rust sandboxes):',
        '1. Check Python 3.11+, git, Node.js (optional for JS), and rustc (optional for Rust sandbox).',
        `2. Install backend dependencies (including ${llamaFlag ? `${llamaFlag} ` : ''}pip install llama-cpp-python fastapi uvicorn torch numpy matplotlib pillow).`,
        '3. Confirm server.py sends CORS + Access-Control-Allow-Private-Network: true (so https://dkneuro.agentsboard.net can reach http://127.0.0.1:8000).',
        '4. Run uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000 and verify GET http://127.0.0.1:8000/api/health.',
        '5. Remind me to click DK NEURO → "🔌 Connect Weights" → "⚡ Local GPU" → "DK NEURO Local Bridge".',
      ].join('\n');
    }

    return [
      ...headerEn,
      'TASK: Operate DK NEURO programmatically as an external AI agent (via REST API or XML tool protocol):',
      `1. Read the protocol docs: ${SITE_PUBLIC_URL}/agent-guide.md`,
      '2. If my DK NEURO Local Bridge is running (http://127.0.0.1:8000):',
      '   - GET /api/health — bridge status check',
      '   - GET /api/info — active model, config, and knowledge base',
      '   - POST /api/generate_stream — NDJSON stream with 3D trace (supports compact_trace: true, history, images, fault)',
      '   - POST /api/sandbox/session, PUT /api/sandbox/{id}/file, POST /api/sandbox/{id}/run — isolated Python/Web/Node/Rust sandbox',
      '3. For "Coder + Reviewer" coding mode, use clean XML tags: <read_file path="..." start_line="1" end_line="120" />, <search_in_file path="..." query="..." />, <list_files />, <edit_file path="..." start_line=".." end_line="..">...</edit_file>, <create_file path="...">...</create_file>, <run_and_inspect />, <verdict status="APPROVE|REVISE">...</verdict>.',
      '4. Ask me which task to start with.',
    ].join('\n');
  }

  const memTxt =
    profile.systemType === 'apple_silicon'
      ? `${profile.vramGb} ГБ Unified RAM (Metal)`
      : profile.systemType === 'cpu_only'
        ? `Только CPU, ${profile.ramGb} ГБ RAM`
        : `${profile.vramGb} ГБ VRAM + ${profile.ramGb} ГБ RAM (${systemTypeLabel(profile.systemType)})`;

  const header = [
    `Помоги мне подключить локальные веса LLM к веб-приложению DK NEURO (${SITE_PUBLIC_URL}).`,
    `Полная спецификация для AI-агентов также доступна по ссылке: ${SITE_PUBLIC_URL}/agent-guide.md`,
    '',
    `Параметры моей системы (перепроверь реальными командами перед скачиванием!):`,
    `- ОС: ${osTxt}`,
    `- Тип и память: ${memTxt}`,
    `- Свободно на диске (оценка): ~${profile.diskFreeGb} ГБ`,
    `- Рекомендуемая локальная модель: ${bestLocal.name} (~${(bestLocal.downloadGb + bestLocal.mmprojGb).toFixed(1)} ГБ, ollama: ${bestLocal.ollamaTag})`,
    `- Альтернатива прямо в браузере (WASM .gguf): ${bestBrowser.name} (~${bestBrowser.downloadGb.toFixed(2)} ГБ)`,
    '',
    'ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:',
    '1. Перед скачиванием любых весов проверь реальный объём VRAM/RAM и свободное место на диске (sysctl / nvidia-smi / rocm-smi / df -h).',
    '2. ВСЕГДА заранее назови точный размер скачивания в ГБ и дождись моего подтверждения, прежде чем качать модель.',
    '3. Никогда не скачивай модель, которая не помещается в мою память.',
    '',
  ];

  if (scenario === 'ollama') {
    const installCmd =
      profile.os === 'macos'
        ? 'brew install ollama && launchctl setenv OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,http://localhost:*,http://127.0.0.1:*" && ollama serve'
        : profile.os === 'windows'
          ? 'winget install Ollama.Ollama  (затем setx OLLAMA_ORIGINS "https://dkneuro.agentsboard.net,*" и перезапусти Ollama)'
          : 'curl -fsSL https://ollama.com/install.sh | sh && OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" ollama serve';
    return [
      ...header,
      'ЗАДАЧА: Установить и запустить Ollama с разрешённым CORS для https://dkneuro.agentsboard.net:',
      `- Пример команды для ${osTxt}: ${installCmd}`,
      `- После моего подтверждения размера (~${(bestLocal.downloadGb + bestLocal.mmprojGb).toFixed(1)} ГБ) выполни: ollama pull ${bestLocal.ollamaTag}`,
      '- Проверь доступность http://127.0.0.1:11434/v1/models и сообщи, какую модель выбрать в DK NEURO → «🔌 Подключить веса» → «⚡ Локальный GPU» → Ollama.',
    ].join('\n');
  }

  if (scenario === 'bridge') {
    const llamaFlag =
      profile.systemType === 'apple_silicon'
        ? 'CMAKE_ARGS="-DGGML_METAL=on"'
        : profile.systemType === 'nvidia_cuda'
          ? 'CMAKE_ARGS="-DGGML_CUDA=on"'
          : profile.systemType === 'amd_gpu'
            ? 'CMAKE_ARGS="-DGGML_VULKAN=on"'
            : '';
    return [
      ...header,
      'ЗАДАЧА: Поднять полный локальный мост DK NEURO (FastAPI на http://127.0.0.1:8000) для 100% возможностей (Vision mmproj, честные активации, Fault Lab, открытое обучение, песочницы Python/Node/Rust):',
      '1. Проверь наличие Python 3.11+, git, Node.js (опционально для JS) и rustc (опционально для Rust-песочницы).',
      `2. Установи зависимости backend (включая ${llamaFlag ? `${llamaFlag} ` : ''}pip install llama-cpp-python fastapi uvicorn torch numpy matplotlib pillow).`,
      '3. Убедись, что server.py отдаёт CORS + Access-Control-Allow-Private-Network: true (для доступа с https://dkneuro.agentsboard.net на http://127.0.0.1:8000).',
      '4. Запусти uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000 и проверь GET http://127.0.0.1:8000/api/health.',
      '5. Подскажи мне нажать в DK NEURO → «🔌 Подключить веса» → «⚡ Локальный GPU» → «DK NEURO Local Bridge».',
    ].join('\n');
  }

  return [
    ...header,
    'ЗАДАЧА: Работать с DK NEURO программно как внешний AI-агент (через API или протокол инструментов):',
    `1. Прочитай документацию протокола: ${SITE_PUBLIC_URL}/agent-guide.md`,
    '2. Если у меня запущен DK NEURO Local Bridge (http://127.0.0.1:8000):',
    '   - GET /api/health — проверка статуса моста',
    '   - GET /api/info — активная модель, конфигурация, база знаний',
    '   - POST /api/generate_stream — NDJSON-стрим с 3D-трассой (поддерживает compact_trace: true, history, images, fault)',
    '   - POST /api/sandbox/session, PUT /api/sandbox/{id}/file, POST /api/sandbox/{id}/run — изолированная песочница Python/Web/Node/Rust',
    '3. Для режима кодинга «Кодер + Ревьюер» используй чистые XML-теги: <read_file path="..." start_line="1" end_line="120" />, <search_in_file path="..." query="..." />, <list_files />, <edit_file path="..." start_line=".." end_line="..">...</edit_file>, <create_file path="...">...</create_file>, <run_and_inspect />, <verdict status="APPROVE|REVISE">...</verdict>.',
    '4. Спроси меня, с какой задачи начать.',
  ].join('\n');
}
