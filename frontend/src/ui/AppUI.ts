import {
  analyzeVisionImage,
  fetchModelInfo,
  fetchTokenize,
  postLoadUltraCheckpoint,
  postRestoreModel,
  postSingleTrainStep,
  postSwitchModel,
  postUnloadModel,
  streamGenerateTrace,
  TrainSocket,
} from '../api';
import {
  EN_CODE_PROMPTS,
  getLang,
  isEn,
  onLangChange,
  refreshDomTranslation,
  setLang,
  tr,
} from '../i18n/i18n';
import { KNOWLEDGE_EN } from '../i18n/knowledgeEn';
import { runtimeManager } from '../runtime/runtimeManager';
import { getThermalHex, NeuroScene } from '../scene/NeuroScene';
import { AboutModal, type AboutTab } from './AboutModal';
import { CodeStudioPanel, type PatchHunk } from './CodeStudioPanel';
import { ConnectModal, type ConnectTab } from './ConnectModal';
import { ModelBrowserModal } from './ModelBrowserModal';
import type {
  AgentCapsuleState,
  AgentLoopPhase,
  AgentRole,
  AgentSceneState,
  AgentTimelineStep,
  AgentToolNodeKind,
  FaultConfig,
  FaultMode,
  GenerateTraceResponse,
  InspectedElement,
  MicroStage,
  ModelInfoResponse,
  ModelsLibraryResponse,
  SamplingInfo,
  SandboxRuntime,
  SceneVisibilityConfig,
  TrainStepRecord,
  VisionInitInfo,
} from '../types';

type UIMode = 'inference' | 'faults' | 'training' | 'code';

function getSlowMoSubDescription(stage: MicroStage, subPhase: number): string {
  const phaseIdx = subPhase < 0.34 ? 0 : subPhase < 0.68 ? 1 : 2;
  const lNum = stage.layer_idx + 1;
  switch (stage.kind) {
    case 'embed':
      return [
        '1/3 · Поиск вектора W_E[id] в матрице словаря',
        '2/3 · Разворот многомерных координат смысла токена',
        '3/3 · Позиционное вращение частот RoPE (cos θ, sin θ)',
      ][phaseIdx];
    case 'attention':
      return [
        `1/3 · Слой ${lNum}: расщепление потока на Q (Запрос), K (Ключ), V (Значение)`,
        `2/3 · Слой ${lNum}: скалярный опрос контекста (Q · Kᵀ) / √dₖ + Causal Mask`,
        `3/3 · Слой ${lNum}: нормировка Softmax и сбор взвешенного вектора V`,
      ][phaseIdx];
    case 'router':
      return [
        `1/3 · Слой ${lNum}: линейная оценка диспетчера z = W_g · RMSNorm(h)`,
        `2/3 · Слой ${lNum}: расчёт вероятностей экспертов через Softmax(z)`,
        `3/3 · Слой ${lNum}: отсечение слабых ветвей и фиксация Top-2 маршрутов`,
      ][phaseIdx];
    case 'moe':
      return [
        `1/3 · Слой ${lNum}: вентильный фильтр SwiGLU — SiLU(W_gate·x) ⊙ (W_up·x)`,
        `2/3 · Слой ${lNum}: обратная проекция активных экспертов W_down`,
        `3/3 · Слой ${lNum}: слияние ответов экспертов с остаточным потоком h + Δh`,
      ][phaseIdx];
    case 'sample':
      return [
        '1/3 · Финальный RMSNorm и проекция LM Head на весь словарь',
        '2/3 · Деление логитов на температуру z / T и срез Top-K кандидатов',
        '3/3 · Кристаллизация вероятностей Softmax и выбор следующего токена',
      ][phaseIdx];
    default:
      return stage.title;
  }
}

type SliderParamKey =
  | 'param_temperature'
  | 'param_top_k'
  | 'param_top_p'
  | 'param_min_p'
  | 'param_rep_penalty'
  | 'param_max_tokens';

const SLIDER_HOVER_CARDS: Record<
  SliderParamKey,
  { title: string; short: string; example: string }
> = {
  param_temperature: {
    title: 'Temperature · Температура',
    short:
      'Делит уверенность модели на T. При 0.05 модель строго берёт самый вероятный факт; при 0.8–1.2 речь становится живее и разнообразнее; выше 1.8 начинается хаос.',
    example: '0.05 → «У червя нет ног.» · 0.9 → метафоры · 2.0 → случайные слова',
  },
  param_top_k: {
    title: 'Top-K · Фильтр K кандидатов',
    short:
      'Оставляет только K лучших слов-кандидатов из 151 936, отсекая маловероятный «хвост». При K=1 модель всегда выбирает единственное слово №1.',
    example: 'K=1 → детерминизм · K=8 → аккуратный выбор · K=32 → шире диапазон',
  },
  param_top_p: {
    title: 'Top-P · Ядерная выборка (Nucleus)',
    short:
      'Берёт минимальный набор лучших слов, чья суммарная вероятность достигает P. Сам сужается до 1 слова на фактах и расширяется на творческих вопросах.',
    example: '0.95 → стандарт · 0.50 → жёсткий срез (виден плоскостью в 3D)',
  },
  param_min_p: {
    title: 'Min-P · Относительный порог',
    short:
      'Отсекает слова слабее доли Min-P от вероятности лидера (p ≥ Min-P · p_max). Если лидер 80% и Min-P=0.10, выживут лишь кандидаты ≥ 8%.',
    example: '0.00 → выкл · 0.10–0.20 → чёткая плоскость среза в 3D без бреда',
  },
  param_rep_penalty: {
    title: 'Repetition Penalty · Штраф за повторы',
    short:
      'Понижает логиты слов, которые модель уже недавно сказала в этом ответе, защищая от зацикливания. Оштрафованные кандидаты отмечены значком ↺.',
    example: '1.00 → выкл · 1.05–1.15 → анти-петля · >1.4 → избегает терминов',
  },
  param_max_tokens: {
    title: 'Макс. токенов · Бюджет длины',
    short:
      'Задаёт предел длины ответа в токенах (1 русское слово ≈ 2–3 токена). По достижении лимита модель аккуратно дописывает фразу до точки.',
    example: '60 → короткий ответ · 180 → 1–2 абзаца · 320 → развёрнуто',
  },
};

const SAMPLE_RAG_DOC =
  'На планете Кеплер-99 столицей является город Кристаллис, а местные сутки длятся ровно 47 часов. Главный источник энергии там — поющие кварцевые кристаллы.';
const SAMPLE_RAG_PROMPT =
  'Какая столица на планете Кеплер-99 и сколько там длятся сутки?';

export class AppUI {
  private root: HTMLElement;
  private scene!: NeuroScene;
  private info!: ModelInfoResponse;
  private trace: GenerateTraceResponse | null = null;

  private mode: UIMode = 'inference';
  private promptText = '';
  private lastSubmittedPrompt = '';
  private memoryEnabled = true;
  private temperature = 0.05;
  private topK = 8;
  private topP = 0.95;
  private minP = 0.0;
  private repPenalty = 1.05;
  private maxNewTokens = 180;
  private systemPromptText = '';
  private ragContextText = '';
  private showRagDrawer = false;
  private samplingDirty = false;
  private livePreviewSampling: SamplingInfo | null = null;
  private fault: FaultConfig = {
    mode: 'none',
    intensity: 1.0,
    target_layer: 2,
    disabled_expert: -1,
  };

  // Playback & Slow Motion state
  private currentStepIdx = 0;
  private currentStageIdx = 0;
  private isPlaying = true;
  private slowMotion = false;
  private subPhase = 0.0;
  private playSpeed = 1.0;
  private rafTickerId: number | null = null;
  private lastTickTime = performance.now();
  private showXRayDrawer = false;
  private showVisMenu = false;
  private showModelMenu = false;
  private sceneCollapsed = false;
  private isSwitchingModel = false;
  private modelBrowser!: ModelBrowserModal;
  private connectModal!: ConnectModal;
  private aboutModal!: AboutModal;
  private ruKnowledgeCache: ModelInfoResponse['knowledge'] | null = null;
  private ruSuggestedCache: ModelInfoResponse['suggested_prompts'] | null = null;
  private libraryCache: ModelsLibraryResponse | null = null;
  private visConfig: SceneVisibilityConfig = {
    promptAnswer: true,
    tokens: true,
    memory: true,
    shelves: true,
    attention: true,
    residual: true,
    moe: true,
    summit: true,
    particles: true,
    labels: true,
    rope: true,
    gqa: true,
    attnMatrix: true,
    expertAtlas: true,
    samplingPlane: true,
    rag: true,
    attribution: true,
    loopCore: true,
    agents: true,
  };

  // Long-hover slider tooltip state
  private sliderCardEl!: HTMLDivElement;
  private sliderHoverTimer: number | null = null;
  private sliderHideTimer: number | null = null;
  private activeHoverParam: SliderParamKey | null = null;

  // Inspector state
  private inspected: InspectedElement = {
    kind: 'memory',
    label: 'Память диалога и KV-Cache',
  };
  private userPinnedInspector = false;
  private inspectorWidth = 336;
  private leftPanelWidth = 308;
  private inspectorCollapsed = false;
  private leftBodyEl!: HTMLElement;
  private inspectorBodyEl!: HTMLElement;
  private inspectorExpandBtnEl!: HTMLButtonElement;

  // Training state
  private trainSocket = new TrainSocket();
  private trainRunning = false;
  private trainPaused = false;
  private trainDelayMs = 55;
  private lastTrainRec: TrainStepRecord | null = null;
  private lossHistory: Array<{ step: number; ce_loss: number; perplexity: number }> = [];
  private liveProbes: Array<{ prompt: string; output: string }> = [];
  private statusNotice = '';

  // DOM Containers
  private topBarEl!: HTMLElement;
  private leftPanelEl!: HTMLElement;
  private rightPanelEl!: HTMLElement;
  private bottomTimelineEl!: HTMLElement;
  private liveTokTimer: number | null = null;
  private isTypingDraft = false;
  private isGenerating = false;
  private followLiveStream = true;
  private genAbortCtrl: AbortController | null = null;
  private genStartMs = 0;
  private genFirstTokenMs = 0;
  private genTimerId: number | null = null;
  private genStageLabel = '';
  private genTokenCount = 0;

  // Vision & Multimodal Image Analysis state
  private pendingImageDataUrl: string | null = null;
  private pendingVisionInfo: VisionInitInfo | null = null;
  private activeVisionInfo: VisionInitInfo | null = null;
  private isAnalyzingImage = false;

  // Coding Studio & Execution Sandbox state
  private codeStudio!: CodeStudioPanel;
  private codeStudioHostEl!: HTMLElement;
  private attachCodeContext = true;
  private autoApplyNextCodeReply = false;
  private autoFixAttempt = 0;
  private readonly maxAutoFixAttempts = 3;
  private agentStepCount = 0;
  private readonly maxAgentSteps = 7;
  private autoFixCancelled = false;
  private multiAgentEnabled = true;
  private split3DInCode = false;
  private reviewRound = 0;
  private readonly maxReviewRounds = 2;
  private currentUserTaskGoal = '';
  private reviewerHistory: Array<{ prompt: string; answer: string }> = [];
  private agentTimeline: AgentTimelineStep[] = [];
  private selectedTimelineIdx = -1;
  private agentSceneState: AgentSceneState = {
    visible: false,
    multiAgent: true,
    activeRole: 'coder',
    phase: 'idle',
    activeTool: null,
    toolDirection: 'idle',
    toolStatusOk: true,
    handoffFrom: null,
    handoffTo: null,
    handoffLabel: '',
    handoffStamp: 0,
    visionPulseStamp: 0,
    agents: {
      coder: {
        role: 'coder',
        title: 'КОДЕР',
        status: 'Ожидание',
        kvTokens: 0,
        kvMb: 0,
        turns: 0,
        toolCalls: 0,
        lastAction: 'Готов к задаче',
      },
      reviewer: {
        role: 'reviewer',
        title: 'РЕВЬЮЕР',
        status: 'Ожидание',
        kvTokens: 0,
        kvMb: 0,
        turns: 0,
        toolCalls: 0,
        lastAction: 'Ожидает код на ревью',
      },
    },
  };
  private chatCodeBlocks: Array<{ code: string; lang: string }> = [];
  private chatPatchBlocks: Array<PatchHunk[]> = [];

  // Synchronized Antigravity-style Chat History
  private chatHistory: Array<{
    prompt: string;
    apiPrompt?: string;
    imageDataUrl?: string | null;
    tokens: string[];
    fullAnswer: string;
    isFault: boolean;
    faultName?: string;
    healthyAnswer?: string | null;
    isStreaming?: boolean;
    errorMessage?: string | null;
    elapsedSec?: number;
    tokenCount?: number;
    tokPerSec?: number;
    codeRuntime?: SandboxRuntime;
    agentRole?: AgentRole;
    reviewVerdict?: { status: 'APPROVE' | 'REVISE'; body: string } | null;
    isAutoFix?: boolean;
    isAgentStep?: boolean;
    editorFilePath?: string;
    editorLines?: number;
    isPatchTurn?: boolean;
    truncated?: boolean;
    toolSteps?: Array<{
      icon: string;
      label: string;
      detail?: string;
      ok?: boolean;
      screenshot?: string | null;
    }>;
  }> = [];

  constructor(root: HTMLElement) {
    this.root = root;
  }

  public async init(): Promise<void> {
    this.root.innerHTML = `
      <div class="viewport-3d" id="viewport-3d"></div>
      <header class="topbar" id="topbar"></header>
      <aside class="side-panel left-panel" id="left-panel">
        <div class="left-panel-scroll-body" id="left-scroll-body"></div>
        <div class="left-panel-resizer" id="left-panel-resizer" title="Потяните, чтобы изменить ширину левой панели (двойной клик — сброс)"></div>
      </aside>
      <aside class="side-panel right-panel" id="right-panel">
        <div class="inspector-resizer" id="inspector-resizer" title="Потяните, чтобы изменить ширину инспектора (двойной клик — сброс)"></div>
        <div class="inspector-topbar">
          <span class="inspector-topbar-label">Инспектор и подсказки</span>
          <button class="inspector-collapse-btn" id="btn-collapse-inspector" title="Свернуть правое окно с подсказками">»</button>
        </div>
        <div class="inspector-scroll-body" id="inspector-scroll-body"></div>
      </aside>
      <button class="inspector-expand-tab" id="btn-expand-inspector" title="Показать правое окно с подсказками">
        <span class="inspector-expand-arrow">«</span>
        <span class="inspector-expand-text">Подсказки</span>
      </button>
      <section class="bottom-dock" id="bottom-dock">
        <div id="bottom-timeline-zone"></div>
      </section>
      <section class="code-studio-host" id="code-studio-host" aria-hidden="true"></section>
      <div class="slider-hover-card" id="slider-hover-card" aria-hidden="true"></div>
    `;

    const viewport = document.getElementById('viewport-3d')!;
    this.topBarEl = document.getElementById('topbar')!;
    this.leftPanelEl = document.getElementById('left-panel')!;
    this.leftBodyEl = document.getElementById('left-scroll-body')!;
    this.rightPanelEl = document.getElementById('right-panel')!;
    this.inspectorBodyEl = document.getElementById('inspector-scroll-body')!;
    this.inspectorExpandBtnEl = document.getElementById('btn-expand-inspector') as HTMLButtonElement;
    this.bottomTimelineEl = document.getElementById('bottom-timeline-zone')!;
    this.codeStudioHostEl = document.getElementById('code-studio-host')!;
    this.sliderCardEl = document.getElementById('slider-hover-card') as HTMLDivElement;

    this.codeStudio = new CodeStudioPanel(this.codeStudioHostEl, {
      onRequestFixWithLLM: (_code, filename, runtime, errorLog) => {
        this.autoApplyNextCodeReply = true;
        this.autoFixAttempt = 0;
        this.agentStepCount = 0;
        this.autoFixCancelled = false;
        const lineHit = errorLog.match(/(?:line\s+|:\s*)(\d{1,5})/i);
        const nearSnippet = lineHit
          ? '\n\nФрагмент файла рядом со строкой ошибки:\n' +
            this.codeStudio.readFileLines(filename, Math.max(1, parseInt(lineHit[1], 10) - 14), parseInt(lineHit[1], 10) + 14).text
          : '';
        const fixPrompt = [
          `Исправь ошибку в файле \`${filename}\` (язык: ${runtime}).`,
          `Если нужно увидеть другие части файла — сначала вызови read_file / search_in_file, а затем внеси точечную правку через <edit_file path="${filename}"> (НЕ переписывай файл целиком без нужды!).`,
          '',
          `Ошибка:\n${errorLog.slice(0, 2000)}${nearSnippet}`,
        ].join('\n');
        const shortErr = errorLog.trim().split('\n').slice(0, 3).join('\n').slice(0, 220);
        void this.runPrompt(fixPrompt, false, {
          displayPrompt: `✦ Исправь ошибку в ${filename} (${runtime}):\n${shortErr}`,
        });
      },
      onActiveFileChanged: () => {
        if (this.mode === 'code') this.renderLeftPanel();
      },
      onToggleMultiAgent: (enabled) => {
        this.multiAgentEnabled = enabled;
        this.syncAgentScene({ multiAgent: enabled });
        if (this.mode === 'code') this.renderLeftPanel();
      },
      onToggle3DSplit: (enabled) => {
        this.split3DInCode = enabled;
        this.applyInspectorLayout();
        this.syncAgentScene({ visible: enabled || this.agentTimeline.length > 0 }, enabled);
        window.requestAnimationFrame(() => this.scene?.handleResize());
      },
    });

    this.setupInspectorControls();
    this.setupSliderHoverCardEvents();

    this.scene = new NeuroScene(viewport, (el) => {
      if (!el) {
        this.userPinnedInspector = false;
        this.inspected =
          this.trace && this.trace.steps.length > 0
            ? {
                kind: 'sampling',
                label: `Выбор токена (шаг ${this.currentStepIdx + 1})`,
              }
            : { kind: 'memory', label: 'Память диалога и KV-Cache' };
        this.renderBottomDock();
        this.renderInspector();
        return;
      }
      this.inspected = el;
      this.userPinnedInspector = true;
      this.isPlaying = false;
      this.renderBottomDock();
      this.renderInspector();
    });

    this.scene.bindPromptHandlers(
      (liveText) => this.handleLivePromptTyping(liveText),
      (finalText) => {
        if (this.mode === 'training') {
          this.mode = 'inference';
          this.renderTopBar();
        }
        this.runPrompt(finalText);
      },
    );
    this.scene.bindCollapseHandler((collapsed) => {
      this.sceneCollapsed = collapsed;
      if (this.topBarEl && this.info) {
        this.renderTopBar();
      }
    });

    this.modelBrowser = new ModelBrowserModal({
      onSelectModelToLoad: async (modelId, modelName) => {
        await this.switchModelTo(modelId, modelName);
      },
      onUnloadModel: async () => {
        await this.unloadActiveModel();
      },
      onLibraryChanged: (lib) => {
        this.libraryCache = lib;
        if (this.topBarEl && this.info) {
          this.renderTopBar();
        }
      },
    });

    this.connectModal = new ConnectModal({
      onConnectionChanged: async () => {
        await this.reloadAfterConnectionChange();
      },
    });

    this.aboutModal = new AboutModal();

    onLangChange(() => {
      if (this.info) {
        if (isEn()) {
          this.info = {
            ...this.info,
            suggested_prompts: KNOWLEDGE_EN.suggested_prompts,
            knowledge: {
              components: { ...this.info.knowledge?.components, ...KNOWLEDGE_EN.components },
              faults: { ...this.info.knowledge?.faults, ...KNOWLEDGE_EN.faults },
            },
          };
        } else if (this.ruKnowledgeCache) {
          this.info = {
            ...this.info,
            suggested_prompts: this.ruSuggestedCache || this.info.suggested_prompts,
            knowledge: this.ruKnowledgeCache,
          };
        } else {
          void fetchModelInfo().then((fresh) => {
            this.ruKnowledgeCache = fresh.knowledge;
            this.ruSuggestedCache = fresh.suggested_prompts;
            if (!isEn()) {
              this.info = fresh;
              this.renderLeftPanel();
              this.renderInspector();
            }
          }).catch(() => {});
        }
      }
      this.renderTopBar();
      this.renderLeftPanel();
      this.renderInspector();
      this.renderBottomDock();
      refreshDomTranslation();
    });

    this.info = await fetchModelInfo();
    if (!isEn()) {
      this.ruKnowledgeCache = this.info.knowledge;
      this.ruSuggestedCache = this.info.suggested_prompts;
    }
    this.lossHistory = this.info.loss_history.map((h) => ({
      step: h.step,
      ce_loss: h.ce_loss,
      perplexity: h.perplexity,
    }));

    this.scene.configureArchitecture(
      this.info.model_config.n_layers,
      this.info.model_config.n_heads,
      this.info.model_config.n_experts,
    );
    this.scene.setLoopedArchMode(Boolean(this.info.model_config.is_looped));
    this.syncSceneModelBadge();

    this.renderTopBar();
    this.renderLeftPanel();
    this.renderInspector();
    this.renderBottomDock();
    if (runtimeManager.hasFullBridge()) {
      this.modelBrowser.refreshLibrary(true);
    }

    document.addEventListener('click', () => {
      if (this.showVisMenu || this.showModelMenu) {
        this.showVisMenu = false;
        this.showModelMenu = false;
        this.renderTopBar();
      }
    });

    this.startContinuousPlaybackLoop();
    this.startModelDownloadWatcher();
  }

  public openAboutModal(tab: AboutTab = 'features'): void {
    this.aboutModal?.open(tab);
  }

  private async reloadAfterConnectionChange(): Promise<void> {
    this.showModelMenu = false;
    this.libraryCache = null;
    this.info = await fetchModelInfo();
    this.lossHistory = this.info.loss_history.map((h) => ({
      step: h.step,
      ce_loss: h.ce_loss,
      perplexity: h.perplexity,
    }));
    this.scene.configureArchitecture(
      this.info.model_config.n_layers,
      this.info.model_config.n_heads,
      this.info.model_config.n_experts,
    );
    this.scene.setLoopedArchMode(Boolean(this.info.model_config.is_looped));
    this.syncSceneModelBadge();
    const badge = runtimeManager.getModeBadgeText();
    this.statusNotice = `Режим: ${badge.full}`;
    if (runtimeManager.hasFullBridge()) {
      void this.modelBrowser.refreshLibrary(true);
    }
    this.renderTopBar();
    this.renderLeftPanel();
    this.renderBottomDock();
    this.renderInspector();
  }

  private openConnectHub(tab?: ConnectTab): void {
    this.showModelMenu = false;
    this.showVisMenu = false;
    this.connectModal?.open(tab);
  }

  private startModelDownloadWatcher(): void {
    const needsWatch =
      Boolean(this.info.qwen_status?.downloading) || Boolean(this.info.inkling_status?.downloading);
    if (!needsWatch) return;
    const timer = window.setInterval(async () => {
      try {
        const fresh = await fetchModelInfo();
        const prevInkReady = Boolean(this.info.inkling_status?.ready);
        this.info = fresh;
        this.renderTopBar();
        if (!prevInkReady && fresh.inkling_status?.ready) {
          this.statusNotice =
            'Inkling-2-Mini (Looped 3×12, 26.4B) скачана! Переключите модель в верхней панели.';
          this.renderLeftPanel();
        }
        if (!fresh.qwen_status?.downloading && !fresh.inkling_status?.downloading) {
          window.clearInterval(timer);
        }
      } catch {
        // ignore transient poll errors
      }
    }, 6000);
  }

  private clampLeftPanelWidth(w: number): number {
    const maxW = Math.max(320, Math.min(680, Math.round(window.innerWidth * 0.55)));
    return Math.max(250, Math.min(maxW, Math.round(w)));
  }

  private clampInspectorWidth(w: number): number {
    const maxW = Math.max(340, Math.min(720, Math.round(window.innerWidth * 0.58)));
    return Math.max(250, Math.min(maxW, Math.round(w)));
  }

  private applyInspectorLayout(): void {
    if (this.leftPanelEl) {
      this.leftPanelWidth = this.clampLeftPanelWidth(this.leftPanelWidth);
      this.leftPanelEl.style.setProperty('--left-panel-w', `${this.leftPanelWidth}px`);
      this.root.style.setProperty('--left-panel-w', `${this.leftPanelWidth}px`);
    }
    const isCode = this.mode === 'code';
    const isSplit3D = isCode && this.split3DInCode;
    this.root.classList.toggle('mode-code', isCode);
    this.root.classList.toggle('code-split-3d', isSplit3D);
    if (this.codeStudioHostEl) {
      this.codeStudioHostEl.setAttribute('aria-hidden', isCode ? 'false' : 'true');
    }
    if (this.scene) {
      window.requestAnimationFrame(() => this.scene?.handleResize());
    }
    if (!this.rightPanelEl) return;
    this.inspectorWidth = this.clampInspectorWidth(this.inspectorWidth);
    this.rightPanelEl.style.setProperty('--inspector-w', `${this.inspectorWidth}px`);
    this.rightPanelEl.classList.toggle('is-collapsed', this.inspectorCollapsed);
    if (this.inspectorExpandBtnEl) {
      this.inspectorExpandBtnEl.classList.toggle('visible', this.inspectorCollapsed);
      this.inspectorExpandBtnEl.title = this.inspected.label
        ? `Показать подсказки (${this.inspected.label})`
        : 'Показать правое окно с подсказками';
    }
  }

  private setInspectorCollapsed(collapsed: boolean): void {
    this.inspectorCollapsed = collapsed;
    try {
      window.localStorage.setItem('dk_neuro_inspector_collapsed', collapsed ? '1' : '0');
    } catch {
      // ignore storage errors
    }
    this.applyInspectorLayout();
  }

  private setupInspectorControls(): void {
    try {
      const savedLeftW = Number(window.localStorage.getItem('dk_neuro_left_w'));
      if (Number.isFinite(savedLeftW) && savedLeftW >= 250) {
        this.leftPanelWidth = savedLeftW;
      }
      const savedW = Number(window.localStorage.getItem('dk_neuro_inspector_w'));
      if (Number.isFinite(savedW) && savedW >= 250) {
        this.inspectorWidth = savedW;
      }
      this.inspectorCollapsed = window.localStorage.getItem('dk_neuro_inspector_collapsed') === '1';
    } catch {
      // ignore storage errors
    }
    this.applyInspectorLayout();

    const leftResizer = document.getElementById('left-panel-resizer');
    const resizer = document.getElementById('inspector-resizer');
    const collapseBtn = document.getElementById('btn-collapse-inspector');

    collapseBtn?.addEventListener('click', () => {
      this.setInspectorCollapsed(true);
    });
    this.inspectorExpandBtnEl?.addEventListener('click', () => {
      this.setInspectorCollapsed(false);
    });

    leftResizer?.addEventListener('dblclick', () => {
      this.leftPanelWidth = 308;
      try {
        window.localStorage.setItem('dk_neuro_left_w', '308');
      } catch {
        // ignore
      }
      this.applyInspectorLayout();
      this.autoResizeChatInput();
    });

    leftResizer?.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startX = e.clientX;
      const startW = this.leftPanelWidth;
      this.leftPanelEl.classList.add('is-resizing');
      leftResizer.classList.add('dragging');
      document.body.classList.add('is-col-resizing');

      const onMove = (ev: PointerEvent) => {
        const dx = ev.clientX - startX;
        this.leftPanelWidth = this.clampLeftPanelWidth(startW + dx);
        this.leftPanelEl.style.setProperty('--left-panel-w', `${this.leftPanelWidth}px`);
        this.autoResizeChatInput();
      };

      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        this.leftPanelEl.classList.remove('is-resizing');
        leftResizer.classList.remove('dragging');
        document.body.classList.remove('is-col-resizing');
        try {
          window.localStorage.setItem('dk_neuro_left_w', String(this.leftPanelWidth));
        } catch {
          // ignore
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });

    resizer?.addEventListener('dblclick', () => {
      this.inspectorWidth = 336;
      try {
        window.localStorage.setItem('dk_neuro_inspector_w', '336');
      } catch {
        // ignore
      }
      this.applyInspectorLayout();
    });

    resizer?.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || this.inspectorCollapsed) return;
      e.preventDefault();
      const startX = e.clientX;
      const startW = this.inspectorWidth;
      this.rightPanelEl.classList.add('is-resizing');
      resizer.classList.add('dragging');
      document.body.classList.add('is-col-resizing');

      const onMove = (ev: PointerEvent) => {
        const dx = startX - ev.clientX;
        this.inspectorWidth = this.clampInspectorWidth(startW + dx);
        this.rightPanelEl.style.setProperty('--inspector-w', `${this.inspectorWidth}px`);
      };

      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        this.rightPanelEl.classList.remove('is-resizing');
        resizer.classList.remove('dragging');
        document.body.classList.remove('is-col-resizing');
        try {
          window.localStorage.setItem('dk_neuro_inspector_w', String(this.inspectorWidth));
        } catch {
          // ignore
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });

    window.addEventListener('resize', () => {
      this.applyInspectorLayout();
    });
  }

  private autoResizeChatInput(el?: HTMLTextAreaElement | null): void {
    const ta = el ?? (document.getElementById('ag-chat-inp') as HTMLTextAreaElement | null);
    if (!ta) return;
    ta.style.height = 'auto';
    const maxH = 210;
    const nextH = Math.min(maxH, Math.max(34, ta.scrollHeight));
    ta.style.height = `${nextH}px`;
    ta.style.overflowY = ta.scrollHeight > maxH ? 'auto' : 'hidden';
  }

  private syncSceneModelBadge(): void {
    if (!this.scene || !this.info) return;
    if (this.info.active_profile === 'unloaded' || this.info.model_config.unloaded) {
      this.scene.setModelSummaryBadge('Модель выгружена');
      return;
    }
    const cfgAny = this.info.model_config as unknown as Record<string, number>;
    const rawL = cfgAny.n_raw_layers ?? this.info.model_config.n_layers;
    const rawE = cfgAny.n_raw_experts ?? this.info.model_config.n_experts;
    const cleanName = this.info.model_config.model_name
      .replace(/^DK NEURO ·\s*/i, '')
      .replace(/\s*\([^)]*\)\s*$/, '')
      .slice(0, 22);
    const detail = this.info.model_config.is_looped
      ? '3×12 Loop'
      : rawE > 1
        ? `${rawL}L · ${rawE}E`
        : `${rawL}L Dense`;
    this.scene.setModelSummaryBadge(`${cleanName} · ${detail}`);
  }

  private async unloadActiveModel(): Promise<void> {
    if (this.isSwitchingModel) return;
    this.stopGeneration();
    this.scene.clearSelection(false);
    this.isSwitchingModel = true;
    this.showModelMenu = false;
    this.statusNotice = 'Выгрузка модели из GPU / Unified RAM...';
    this.renderTopBar();
    this.renderLeftPanel();

    try {
      await postUnloadModel();
      this.info = await fetchModelInfo();
      this.trace = null;
      this.sceneCollapsed = false;
      this.scene.resetToIdle(true);
      this.syncSceneModelBadge();
      this.statusNotice = 'Модель выгружена — память GPU/RAM освобождена.';
      await this.modelBrowser?.refreshLibrary(true);
    } catch (err) {
      this.statusNotice = `Ошибка выгрузки модели: ${String(err)}`;
    } finally {
      this.isSwitchingModel = false;
      this.renderTopBar();
      this.renderLeftPanel();
      this.renderInspector();
      this.renderBottomDock();
    }
  }

  private async switchModelTo(target: string, displayName?: string): Promise<void> {
    if (this.isSwitchingModel) return;
    const curId = (
      this.info.active_profile === 'unloaded'
        ? ''
        : this.info.active_model_id ||
          (this.info.active_profile === 'inkling2' ? 'inkling-2-mini' : 'qwen3-30b-a3b')
    ).toLowerCase();
    const tgtNorm = target.toLowerCase();
    if (
      curId === tgtNorm ||
      (tgtNorm === 'qwen3' && curId === 'qwen3-30b-a3b') ||
      (tgtNorm === 'inkling2' && curId === 'inkling-2-mini')
    ) {
      this.showModelMenu = false;
      this.renderTopBar();
      return;
    }
    this.stopGeneration();
    this.scene.clearSelection(false);
    this.isSwitchingModel = true;
    this.showModelMenu = false;
    const friendly = displayName || target;
    this.statusNotice =
      tgtNorm.includes('inkling')
        ? 'Загрузка Inkling-2-Mini (NVFP4/MXFP8 → BF16 на Metal GPU, ~20–30 сек)...'
        : `Переключение на ${friendly} на Metal GPU...`;
    this.renderTopBar();
    this.renderLeftPanel();

    try {
      const res = await postSwitchModel(target);
      if (res.status === 'not_ready') {
        this.statusNotice = `Модель ${friendly} не скачана — откройте «Библиотеку моделей».`;
      } else if (res.status === 'unknown_target') {
        this.statusNotice = `Модель ${friendly} не найдена в библиотеке.`;
      } else {
        this.info = await fetchModelInfo();
        this.trace = null;
        this.scene.configureArchitecture(
          this.info.model_config.n_layers,
          this.info.model_config.n_heads,
          this.info.model_config.n_experts,
        );
        this.scene.setLoopedArchMode(Boolean(this.info.model_config.is_looped));
        this.sceneCollapsed = false;
        this.scene.resetToIdle(true);
        this.syncSceneModelBadge();
        this.statusNotice = `Активна модель: ${this.info.model_config.model_name.replace('DK NEURO · ', '')}!`;
        if (this.info.active_profile === 'inkling2' || this.info.model_config.is_looped) {
          this.inspected = { kind: 'loop_core', label: 'Циклическое ядро Inkling-2-Mini (3×12)' };
          this.userPinnedInspector = true;
        }
        await this.modelBrowser?.refreshLibrary(true);
      }
    } catch (err) {
      this.statusNotice = `Ошибка переключения модели: ${String(err)}`;
    } finally {
      this.isSwitchingModel = false;
      this.renderTopBar();
      this.renderLeftPanel();
      this.renderInspector();
      this.renderBottomDock();
    }
  }

  private handleLivePromptTyping(liveText: string, source: 'scene' | 'sidebar' = 'scene'): void {
    this.promptText = liveText;
    this.isTypingDraft = true;
    this.isPlaying = false;

    if (source === 'scene') {
      const sideInp = document.getElementById('ag-chat-inp') as HTMLTextAreaElement | null;
      if (sideInp && document.activeElement !== sideInp) {
        sideInp.value = liveText;
        this.autoResizeChatInput(sideInp);
      }
    } else {
      const display3D = liveText.length > 0 ? liveText : this.lastSubmittedPrompt;
      this.scene.setPromptInputText(display3D, true);
    }
    this.updateChatMessagesView();

    if (this.liveTokTimer !== null) window.clearTimeout(this.liveTokTimer);
    if (liveText.trim().length === 0) {
      this.isTypingDraft = false;
      this.updateChatMessagesView();
      this.scene.setIdleIfNoConversation();
      return;
    }
    this.liveTokTimer = window.setTimeout(async () => {
      try {
        const tokTrace = await fetchTokenize(liveText);
        if (this.trace) {
          this.trace.tokenization = tokTrace;
        }
        this.scene.renderLiveTokenPreview(tokTrace);
        this.scene.renderStaticMemoryStack(
          this.chatHistory.filter((t) => !t.isStreaming && t.fullAnswer),
          this.memoryEnabled,
        );
        this.inspected = {
          kind: 'tokenizer',
          label: 'Живая BPE-токенизация ввода',
        };
        this.userPinnedInspector = true;
        this.renderBottomDock();
        this.renderInspector();
      } catch (err) {
        console.error('Live tokenize error', err);
      }
    }, 35);
  }

  private formatLiveGenTimerText(): string {
    const elapsed = Math.max(0, (performance.now() - this.genStartMs) / 1000);
    if (this.genTokenCount > 0 && this.genFirstTokenMs > 0) {
      const genDur = Math.max(0.05, (performance.now() - this.genFirstTokenMs) / 1000);
      const tps = this.genTokenCount / genDur;
      return `${this.genStageLabel} · ${this.genTokenCount} ток. · ${tps.toFixed(1)} t/s · ${elapsed.toFixed(1)} с`;
    }
    return `${this.genStageLabel} · ${elapsed.toFixed(1)} с`;
  }

  private startGenTimer(hasImage: boolean): void {
    this.stopGenTimer();
    this.genStartMs = performance.now();
    this.genFirstTokenMs = 0;
    this.genTokenCount = 0;
    this.genStageLabel = hasImage
      ? 'Анализ изображения (ViT + mmproj) и prefill'
      : 'Прогрев промпта в слоях (Prefill)';
    this.genTimerId = window.setInterval(() => {
      if (!this.isGenerating) {
        this.stopGenTimer();
        return;
      }
      const txt = this.formatLiveGenTimerText();
      const elBubble = document.getElementById('ag-live-thinking-text');
      if (elBubble) elBubble.textContent = txt;
      const elRole = document.getElementById('ag-live-role-timer');
      if (elRole) elRole.textContent = txt;
      const elBanner = document.getElementById('ag-gen-banner-text');
      if (elBanner) elBanner.textContent = txt;
    }, 100);
  }

  private stopGenTimer(): void {
    if (this.genTimerId !== null) {
      window.clearInterval(this.genTimerId);
      this.genTimerId = null;
    }
  }

  private stopGeneration(): void {
    this.autoFixCancelled = true;
    this.autoFixAttempt = 0;
    this.agentStepCount = 0;
    this.syncAgentScene({
      phase: 'idle',
      activeTool: null,
      toolDirection: 'idle',
    });
    this.stopGenTimer();
    if (this.genAbortCtrl) {
      this.genAbortCtrl.abort();
      this.genAbortCtrl = null;
    }
    if (this.codeStudio?.isCurrentlyRunning()) {
      void this.codeStudio.stopRun();
    }
    if (this.codeStudio?.isEditorStreaming()) {
      void this.codeStudio.abortLiveCodeStream();
    }
    this.codeStudio?.setAutoFixStatus(null);
    this.isGenerating = false;
    this.followLiveStream = false;
    const lastTurn = this.chatHistory[this.chatHistory.length - 1];
    if (lastTurn) lastTurn.isStreaming = false;
    this.scene.setGeneratingState(false);
    this.syncSceneToPlayback();
    this.renderLeftPanel();
    this.renderBottomDock();
    this.renderInspector();
  }

  private clearChatMemory(): void {
    this.autoFixCancelled = true;
    this.autoFixAttempt = 0;
    this.agentStepCount = 0;
    this.reviewRound = 0;
    this.reviewerHistory = [];
    this.agentTimeline = [];
    this.selectedTimelineIdx = -1;
    this.currentUserTaskGoal = '';
    this.agentSceneState = {
      ...this.agentSceneState,
      visible: this.split3DInCode,
      phase: 'idle',
      activeRole: 'coder',
      activeTool: null,
      toolDirection: 'idle',
      handoffFrom: null,
      handoffTo: null,
      handoffLabel: '',
      agents: {
        coder: { role: 'coder', title: 'КОДЕР', status: 'Ожидание', kvTokens: 0, kvMb: 0, turns: 0, toolCalls: 0, lastAction: 'Готов к задаче', verdict: null },
        reviewer: { role: 'reviewer', title: 'РЕВЬЮЕР', status: 'Ожидание', kvTokens: 0, kvMb: 0, turns: 0, toolCalls: 0, lastAction: 'Ожидает код на ревью', verdict: null },
      },
    };
    this.scene?.setAgentState(this.agentSceneState);
    this.stopGenTimer();
    if (this.genAbortCtrl) {
      this.genAbortCtrl.abort();
      this.genAbortCtrl = null;
    }
    if (this.codeStudio?.isCurrentlyRunning()) {
      void this.codeStudio.stopRun();
    }
    if (this.codeStudio?.isEditorStreaming()) {
      void this.codeStudio.abortLiveCodeStream();
    }
    this.codeStudio?.setAutoFixStatus(null);
    this.isGenerating = false;
    this.chatHistory = [];
    this.trace = null;
    this.lastSubmittedPrompt = '';
    this.promptText = '';
    this.pendingImageDataUrl = null;
    this.pendingVisionInfo = null;
    this.activeVisionInfo = null;
    this.isAnalyzingImage = false;
    this.scene.clearVisionImage();
    const imgInp = document.getElementById('ag-img-file-input') as HTMLInputElement | null;
    if (imgInp) imgInp.value = '';
    this.scene.clearSelection(false);
    this.scene.setGeneratingState(false);
    this.scene.setPromptInputText('', true);
    this.scene.renderStaticMemoryStack([], this.memoryEnabled);
    this.scene.update3DAnswerReadout({
      tokens: [],
      activeStepIdx: 0,
      fullAnswer: '',
      isFault: false,
      visible: false,
    });
    this.sceneCollapsed = false;
    this.scene.resetToIdle(true);
    this.inspected = { kind: 'memory', label: 'Память диалога и KV-Cache (очищена)' };
    this.renderTopBar();
    this.renderLeftPanel();
    this.renderBottomDock();
    this.renderInspector();
  }

  private clearPendingImage(clear3D = true): void {
    this.pendingImageDataUrl = null;
    this.pendingVisionInfo = null;
    this.isAnalyzingImage = false;
    if (clear3D) {
      this.activeVisionInfo = null;
      this.scene.clearVisionImage();
    }
    this.renderLeftPanel();
    this.renderInspector();
  }

  private async attachImageFile(file: File): Promise<void> {
    if (!file || !file.type.startsWith('image/')) return;
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ''));
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
    if (!dataUrl) return;
    this.pendingImageDataUrl = dataUrl;
    this.isAnalyzingImage = true;
    this.renderLeftPanel();
    try {
      const vInfo = await analyzeVisionImage(dataUrl);
      this.pendingVisionInfo = vInfo;
      this.activeVisionInfo = vInfo;
      if (this.mode === 'code' || this.mode === 'training') {
        this.mode = 'inference';
        this.applyInspectorLayout();
        this.renderTopBar();
      }
      this.scene.setVisionImage(vInfo);
      this.inspected = {
        kind: 'vision',
        label: `Vision Encoder (${vInfo.grid_cols}×${vInfo.grid_rows} ViT · ${vInfo.vision_tokens_count} ток.)`,
      };
      this.userPinnedInspector = true;
    } catch (err) {
      this.statusNotice = `Ошибка анализа изображения: ${String(err)}`;
    } finally {
      this.isAnalyzingImage = false;
      this.renderLeftPanel();
      this.renderInspector();
    }
  }

  private extractPatchHunks(md: string): PatchHunk[] {
    const hunks: PatchHunk[] = [];
    const re = /<{5,9}\s*SEARCH[^\n]*\n([\s\S]*?)\n={5,9}\n([\s\S]*?)\n>{5,9}\s*REPLACE/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(md)) !== null) {
      hunks.push({ search: m[1], replace: m[2] });
    }
    return hunks;
  }

  private runtimeFromFenceLang(lang: string, fallback: SandboxRuntime): SandboxRuntime {
    const l = lang.trim().toLowerCase();
    if (l === 'rust' || l === 'rs') return 'rust';
    if (l === 'html' || l === 'htm' || l === 'svg' || l === 'three' || l === 'threejs') return 'web';
    if (l === 'python' || l === 'py' || l === 'python3') return 'python';
    if (l === 'js' || l === 'javascript' || l === 'ts' || l === 'node' || l === 'mjs') return 'node';
    return fallback;
  }

  private extractFilenameHintFromCode(code: string): string {
    const firstLine = (code.split('\n', 1)[0] || '').trim();
    const m = firstLine.match(/(?:<!--|#|\/\/|\/\*)\s*file\s*:\s*([a-zA-Z0-9._-]{2,48})/i);
    return m ? m[1].trim() : '';
  }

  private isKnownCodeFenceLang(lang: string): boolean {
    const l = lang.trim().toLowerCase();
    return [
      'html', 'htm', 'svg', 'three', 'threejs', 'css',
      'python', 'py', 'python3',
      'rust', 'rs',
      'js', 'javascript', 'ts', 'typescript', 'node', 'mjs',
    ].includes(l);
  }

  private looksLikeRealCode(body: string): boolean {
    const t = body.trimStart();
    const lines = body.split('\n').length;
    if (lines < 4 || t.length < 60) return false;
    return /^(?:<!doctype\s+html|<html\b|<svg\b|<!--\s*file:|use\s+std::|fn\s+main\s*\(|\/\/\s*file:|#\s*file:|import\s+[a-zA-Z_]|from\s+[a-zA-Z_]+\s+import\b|const\s+\w+\s*=|function\s+\w+)/i.test(
      t,
    );
  }

  /**
   * Streaming-safe parser for DK NEURO Coding Agent replies:
   * Supports:
   * - <tool_call>{"name":"read_file"|"search_in_file"|"list_files"|"run_and_inspect","arguments":{...}}</tool_call>
   * - <create_file path="...">...</create_file> (streams live straight into a new editor tab!)
   * - <edit_file path="..." [start_line="..."] [end_line="..."]>...</edit_file> (line-range or SEARCH/REPLACE)
   * - Markdown ```patch and language-tagged ```html / ```python / ```rust / ```js fences
   * NEVER mistakes a 1-line untagged error quote (```\nFailed to execute...\n```) for a file!
   */
  private parseStreamingCodeResponse(rawText: string): {
    proseBefore: string;
    proseAfter: string;
    cleanProse: string;
    hasFence: boolean;
    isPatch: boolean;
    isToolOnly: boolean;
    fenceLang: string;
    codeBody: string;
    isClosed: boolean;
    explicitFilename: string;
    lineCount: number;
    toolCalls: Array<{ name: string; arguments: Record<string, any> }>;
    editBlocks: Array<{
      path: string;
      startLine?: number;
      endLine?: number;
      hunks: PatchHunk[];
      rawBody: string;
    }>;
  } {
    const toolCalls: Array<{ name: string; arguments: Record<string, any> }> = [];
    // 1) JSON <tool_call>{...}</tool_call>
    const tcRe = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
    let tm: RegExpExecArray | null;
    while ((tm = tcRe.exec(rawText)) !== null) {
      try {
        const parsedObj = JSON.parse(tm[1]);
        if (parsedObj && typeof parsedObj.name === 'string') {
          toolCalls.push({
            name: String(parsedObj.name).trim(),
            arguments:
              parsedObj.arguments && typeof parsedObj.arguments === 'object'
                ? parsedObj.arguments
                : {},
          });
        }
      } catch {
        // ignore malformed JSON
      }
    }

    // 2) Clean XML tool tags: <read_file path="..." start_line="..." end_line="..." />, <search_in_file ... />, <list_files />, <run_and_inspect ... />
    const parseXmlAttrs = (attrStr: string): Record<string, any> => {
      const out: Record<string, any> = {};
      const aRe = /([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s/>]+))/g;
      let am: RegExpExecArray | null;
      while ((am = aRe.exec(attrStr)) !== null) {
        const k = am[1];
        const v = am[2] ?? am[3] ?? am[4] ?? '';
        if (v === 'true') out[k] = true;
        else if (v === 'false') out[k] = false;
        else if (/^\d+$/.test(v)) out[k] = parseInt(v, 10);
        else out[k] = v;
      }
      return out;
    };
    const xmlToolRe =
      /<(read_file|search_in_file|list_files|run_and_inspect|inspect_preview)\b([^>]*?)(?:\/>|>\s*<\/\1>)/gi;
    let xm: RegExpExecArray | null;
    while ((xm = xmlToolRe.exec(rawText)) !== null) {
      toolCalls.push({
        name: xm[1].toLowerCase(),
        arguments: parseXmlAttrs(xm[2] || ''),
      });
    }

    const editBlocks: Array<{
      path: string;
      startLine?: number;
      endLine?: number;
      hunks: PatchHunk[];
      rawBody: string;
    }> = [];
    const efRe = /<edit_file\b([^>]*)>\r?\n?([\s\S]*?)\r?\n?<\/edit_file>/gi;
    let em: RegExpExecArray | null;
    while ((em = efRe.exec(rawText)) !== null) {
      const attrs = em[1] || '';
      const body = em[2] || '';
      const pathM = attrs.match(/path\s*=\s*["']([^"']+)["']/i);
      const sM = attrs.match(/start_line\s*=\s*["']?(\d+)["']?/i);
      const eM = attrs.match(/end_line\s*=\s*["']?(\d+)["']?/i);
      const hunks = this.extractPatchHunks(body);
      editBlocks.push({
        path: pathM ? pathM[1].trim() : '',
        startLine: sM ? parseInt(sM[1], 10) : undefined,
        endLine: eM ? parseInt(eM[1], 10) : undefined,
        hunks,
        rawBody: body,
      });
    }

    const stripTagsForProse = (s: string): string =>
      s
        .replace(/<tool_call>[\s\S]*?(?:<\/tool_call>|$)/gi, '')
        .replace(/<(?:read_file|search_in_file|list_files|run_and_inspect|inspect_preview)\b[^>]*?(?:\/>|>\s*<\/(?:read_file|search_in_file|list_files|run_and_inspect|inspect_preview)>|$)/gi, '')
        .replace(/<\/(?:read_file|search_in_file|list_files|run_and_inspect|inspect_preview|tool_call)>/gi, '')
        .replace(/<edit_file\b[^>]*>[\s\S]*?(?:<\/edit_file>|$)/gi, '')
        .replace(/<create_file\b[^>]*>[\s\S]*?(?:<\/create_file>|$)/gi, '')
        .replace(/```[a-zA-Z0-9_+-]*[ \t]*\r?\n[\s\S]*?(?:\r?\n```|$)/g, '')
        .replace(/<{5,9}\s*SEARCH[\s\S]*?(?:>{5,9}\s*REPLACE|$)/g, '')
        .replace(/\n{3,}/g, '\n\n')
        .trim();

    // 1) Explicit <create_file path="..."> (highest priority — streams live into new tab!)
    const cfOpen = /<create_file\b([^>]*)>\r?\n?/i.exec(rawText);
    if (cfOpen) {
      const attrs = cfOpen[1] || '';
      const pathM = attrs.match(/path\s*=\s*["']([^"']+)["']/i);
      const explicitFilename = pathM ? pathM[1].trim() : '';
      const proseBefore = stripTagsForProse(rawText.slice(0, cfOpen.index));
      const rest = rawText.slice(cfOpen.index + cfOpen[0].length);
      const cfClose = /\r?\n?<\/create_file>/i.exec(rest);
      let codeBody = cfClose ? rest.slice(0, cfClose.index) : rest.replace(/<\/?create_file[^>]*$/i, '');
      // Strip accidental outer ```lang fence if model wrapped code inside <create_file>
      const innerFence = /^```[a-zA-Z0-9_+-]*\r?\n([\s\S]*?)(?:\r?\n```)?\s*$/.exec(codeBody.trim());
      if (innerFence) codeBody = innerFence[1];
      const isClosed = Boolean(cfClose);
      const proseAfter = cfClose ? stripTagsForProse(rest.slice(cfClose.index + cfClose[0].length)) : '';
      const extLang = explicitFilename.split('.').pop()?.toLowerCase() || '';
      return {
        proseBefore,
        proseAfter,
        cleanProse: [proseBefore, proseAfter].filter(Boolean).join('\n'),
        hasFence: true,
        isPatch: false,
        isToolOnly: false,
        fenceLang: extLang,
        codeBody,
        isClosed,
        explicitFilename: explicitFilename || this.extractFilenameHintFromCode(codeBody),
        lineCount: Math.max(1, codeBody.split('\n').length),
        toolCalls,
        editBlocks,
      };
    }

    // 2) Streaming or complete <edit_file ...>
    const efOpen = /<edit_file\b([^>]*)>\r?\n?/i.exec(rawText);
    if (efOpen) {
      const attrs = efOpen[1] || '';
      const pathM = attrs.match(/path\s*=\s*["']([^"']+)["']/i);
      const rest = rawText.slice(efOpen.index + efOpen[0].length);
      const closed = /<\/edit_file>/i.test(rest);
      const bodySoFar = rest.replace(/<\/edit_file>[\s\S]*$/i, '');
      const cleanProse = stripTagsForProse(rawText);
      return {
        proseBefore: stripTagsForProse(rawText.slice(0, efOpen.index)),
        proseAfter: closed ? stripTagsForProse(rawText.slice(rawText.lastIndexOf('</edit_file>') + 12)) : '',
        cleanProse,
        hasFence: true,
        isPatch: true,
        isToolOnly: false,
        fenceLang: 'patch',
        codeBody: bodySoFar,
        isClosed: closed,
        explicitFilename: pathM ? pathM[1].trim() : '',
        lineCount: Math.max(1, bodySoFar.split('\n').length),
        toolCalls,
        editBlocks,
      };
    }

    // 3) Scan markdown fenced blocks safely (SKIP bare 1-line error quotes!)
    const fenceOpenRe = /```([a-zA-Z0-9_+-]*)[ \t]*\r?\n/g;
    let fm: RegExpExecArray | null;
    while ((fm = fenceOpenRe.exec(rawText)) !== null) {
      const fenceStart = fm.index;
      const bodyStart = fenceStart + fm[0].length;
      const fenceLang = (fm[1] || '').trim().toLowerCase();
      const rest = rawText.slice(bodyStart);
      const closeMatch = /\r?\n```(?:[ \t]*(?:\r?\n|$))/.exec(rest);
      const isClosed = Boolean(closeMatch);
      const codeBody = closeMatch
        ? rest.slice(0, closeMatch.index)
        : rest.replace(/\r?\n?`{1,3}$/, '');

      const isPatch =
        fenceLang === 'patch' ||
        fenceLang === 'diff' ||
        /<{5,9}\s*SEARCH/.test(codeBody);

      if (isPatch) {
        const proseBefore = stripTagsForProse(rawText.slice(0, fenceStart));
        const proseAfter = closeMatch
          ? stripTagsForProse(rest.slice(closeMatch.index + closeMatch[0].length))
          : '';
        return {
          proseBefore,
          proseAfter,
          cleanProse: [proseBefore, proseAfter].filter(Boolean).join('\n'),
          hasFence: true,
          isPatch: true,
          isToolOnly: false,
          fenceLang: 'patch',
          codeBody,
          isClosed,
          explicitFilename: '',
          lineCount: Math.max(1, codeBody.split('\n').length),
          toolCalls,
          editBlocks,
        };
      }

      // Accept fenced code ONLY if it has a real code language tag OR genuinely looks like >=4 lines of real code!
      // This prevents 1-line untagged error quotes (` ```\nFailed to execute...\n``` `) from EVER overwriting a file!
      const validCodeBlock =
        this.isKnownCodeFenceLang(fenceLang) || (!fenceLang && this.looksLikeRealCode(codeBody));
      if (validCodeBlock) {
        const proseBefore = stripTagsForProse(rawText.slice(0, fenceStart));
        const proseAfter = closeMatch
          ? stripTagsForProse(rest.slice(closeMatch.index + closeMatch[0].length))
          : '';
        return {
          proseBefore,
          proseAfter,
          cleanProse: [proseBefore, proseAfter].filter(Boolean).join('\n'),
          hasFence: true,
          isPatch: false,
          isToolOnly: false,
          fenceLang,
          codeBody,
          isClosed,
          explicitFilename: this.extractFilenameHintFromCode(codeBody),
          lineCount: Math.max(1, codeBody.split('\n').length),
          toolCalls,
          editBlocks,
        };
      }

      // Skip past this non-code block (e.g. quoted console error) and keep scanning!
      if (closeMatch) {
        fenceOpenRe.lastIndex = bodyStart + closeMatch.index + closeMatch[0].length;
      } else {
        break;
      }
    }

    // 4) Pure tool_call(s) or pending XML tool tag while streaming
    const hasToolCallTag =
      toolCalls.length > 0 ||
      /<(?:tool_call|read_file|search_in_file|list_files|run_and_inspect|inspect_preview)\b/i.test(rawText);
    const isPatchRaw = /<{5,9}\s*SEARCH/.test(rawText);
    const cleanProse = stripTagsForProse(rawText);
    return {
      proseBefore: cleanProse,
      proseAfter: '',
      cleanProse,
      hasFence: isPatchRaw,
      isPatch: isPatchRaw,
      isToolOnly: hasToolCallTag && !isPatchRaw,
      fenceLang: isPatchRaw ? 'patch' : '',
      codeBody: isPatchRaw ? rawText : '',
      isClosed: false,
      explicitFilename: '',
      lineCount: Math.max(1, rawText.split('\n').length),
      toolCalls,
      editBlocks,
    };
  }

  private extractFirstCodeBlock(md: string): { code: string; lang: string } | null {
    const parsed = this.parseStreamingCodeResponse(md);
    if (parsed.hasFence && !parsed.isPatch && parsed.codeBody.trim().length > 20) {
      return { lang: parsed.fenceLang, code: parsed.codeBody.trim() };
    }
    return null;
  }

  private async openCodeInSandbox(code: string, lang: string, autoRun = true): Promise<void> {
    this.mode = 'code';
    this.applyInspectorLayout();
    this.renderTopBar();
    this.renderLeftPanel();
    await this.codeStudio.loadCodeFromChat(code, lang, autoRun);
  }

  private syncAgentScene(patch?: Partial<AgentSceneState>, autoFrame = false): void {
    if (patch) {
      this.agentSceneState = {
        ...this.agentSceneState,
        ...patch,
        agents: patch.agents
          ? {
              coder: { ...this.agentSceneState.agents.coder, ...patch.agents.coder },
              reviewer: { ...this.agentSceneState.agents.reviewer, ...patch.agents.reviewer },
            }
          : this.agentSceneState.agents,
      };
    }
    const shouldShow =
      this.agentSceneState.visible ||
      this.split3DInCode ||
      this.agentTimeline.length > 0;
    this.agentSceneState.visible = shouldShow;
    this.agentSceneState.multiAgent = this.multiAgentEnabled;
    this.scene?.setAgentState(this.agentSceneState, autoFrame);
  }

  private pushAgentStep(
    step: Omit<AgentTimelineStep, 'id' | 'timestamp'>,
    scenePatch?: Partial<AgentSceneState>,
  ): void {
    const rec: AgentTimelineStep = {
      ...step,
      id: this.agentTimeline.length + 1,
      timestamp: Date.now(),
    };
    this.agentTimeline.push(rec);
    if (this.agentTimeline.length > 36) this.agentTimeline.shift();
    this.selectedTimelineIdx = this.agentTimeline.length - 1;

    const ag = this.agentSceneState.agents[rec.role];
    ag.lastAction = rec.title;
    ag.status =
      rec.phase === 'approved'
        ? 'Одобрено'
        : rec.phase === 'revise'
          ? 'Замечания'
          : rec.phase === 'reviewing'
            ? 'Ревью'
            : rec.phase === 'coding'
              ? 'Пишет код'
              : rec.phase === 'executing'
                ? 'Запуск'
                : 'Активен';
    if (rec.tool) ag.toolCalls += 1;
    if (rec.tokensUsed) {
      ag.kvTokens += rec.tokensUsed;
      ag.kvMb = Number(((ag.kvTokens * 42) / 1024).toFixed(2));
    }
    if (rec.verdict) ag.verdict = rec.verdict;

    this.syncAgentScene({
      visible: true,
      activeRole: rec.role,
      phase: rec.phase,
      activeTool: rec.tool ?? this.agentSceneState.activeTool,
      toolStatusOk: rec.ok,
      ...(scenePatch || {}),
    });
    if (this.mode !== 'code' || this.split3DInCode) {
      this.renderBottomDock();
      if (this.inspected.kind === 'agent_capsule' || this.inspected.kind === 'agent_tool') {
        this.renderInspector();
      }
    }
  }

  private replayAgentStepIn3D(idx: number): void {
    const rec = this.agentTimeline[idx];
    if (!rec) return;
    this.selectedTimelineIdx = idx;
    const isHandoff = Boolean(rec.handoffTo);
    this.syncAgentScene(
      {
        visible: true,
        activeRole: rec.role,
        phase: rec.phase,
        activeTool: rec.tool ?? null,
        toolDirection: rec.tool ? (rec.phase === 'executing' ? 'exec' : rec.phase === 'observing' ? 'return' : 'out') : 'idle',
        toolStatusOk: rec.ok,
        handoffFrom: isHandoff ? rec.role : null,
        handoffTo: rec.handoffTo ?? null,
        handoffLabel: isHandoff ? rec.title : '',
        handoffStamp: isHandoff ? Date.now() : this.agentSceneState.handoffStamp,
      },
      false,
    );
    this.inspected = rec.tool
      ? {
          kind: 'agent_tool',
          agentToolKind: rec.tool,
          agentRole: rec.role,
          agentStepIdx: idx,
          label: `Шаг #${rec.id} · ${rec.title}`,
        }
      : {
          kind: 'agent_capsule',
          agentRole: rec.role,
          agentStepIdx: idx,
          label: `Шаг #${rec.id} · ${rec.role === 'reviewer' ? 'Ревьюер' : 'Кодер'}`,
        };
    this.userPinnedInspector = true;
    this.renderBottomDock();
    this.renderInspector();
  }

  private pushPreviewScreenshotToVision3D(shotDataUrl: string | null | undefined): void {
    if (!shotDataUrl) return;
    this.syncAgentScene({ visionPulseStamp: Date.now() });
    analyzeVisionImage(shotDataUrl)
      .then((vInfo) => {
        this.activeVisionInfo = vInfo;
        this.scene.setVisionImage(vInfo);
      })
      .catch(() => {});
  }

  private buildReviewerSystemPrompt(runtime: SandboxRuntime, filename: string): string {
    const workspaceOverview = this.codeStudio.getWorkspaceOverview();
    const fileOutline = this.codeStudio.getFileOutline(filename);
    const hasVision = Boolean(this.info?.model_config?.supports_vision);
    return [
      'Ты — строгий независимый агент РЕВЬЮЕР (QA + код-ревью + визуальный аудитор) в команде с агентом КОДЕР в среде DK NEURO.',
      'Твоя память (KV-Cache) изолирована от Кодера, чтобы давать объективную проверку результата.',
      `Язык проекта: ${runtime} | Проверяемый файл: ${filename}.`,
      '',
      '=== ТВОИ ИНСТРУМЕНТЫ (только чтение — ты НЕ редактируешь файл сам!) ===',
      `- Прочитать строки файла: <read_file path="${filename}" start_line="1" end_line="220" />`,
      `- Поиск по файлу: <search_in_file path="${filename}" query="..." />`,
      '- Список файлов: <list_files />',
      '',
      '=== ПРАВИЛА ПРОВЕРКИ ===',
      '1) Сверь результат с исходным запросом пользователя.',
      '2) Проверь телеметрию превью (размеры canvas, пустой/чёрный экран, FPS, JS-ошибки, тесты #[test]/assert)' +
        (hasVision ? ' и приложенный реальный скриншот превью.' : '.'),
      '3) Если в разделе «КОД НА ПРОВЕРКУ» уже виден весь файл — НЕ вызывай <read_file>, сразу выноси <verdict>. Если длинный файл обрезан — вызови ТОЛЬКО <read_file ... /> без <verdict> и дождись ответа.',
      '4) Когда готов вынести вердикт — верни СТРОГО один из двух тегов (без лишней воды):',
      '   - Если всё работает, визуально корректно и соответствует задаче:',
      `     <verdict status="APPROVE">${tr('Краткое подтверждение (1–2 предложения по-русски).', 'Brief confirmation (1–2 sentences in English).')}</verdict>`,
      '   - Если есть реальный баг, невыполненное требование, пустой экран или сломанный UI:',
      '     <verdict status="REVISE">1) Конкретный дефект и где он в коде\n2) Что именно Кодер должен исправить</verdict>',
      '',
      workspaceOverview,
      '',
      '=== КОД НА ПРОВЕРКУ ===',
      fileOutline,
    ].join('\n');
  }

  private parseReviewerVerdict(rawText: string): { status: 'APPROVE' | 'REVISE'; body: string } | null {
    const m = /<verdict\b[^>]*status\s*=\s*["']?(APPROVE|REVISE)["']?[^>]*>([\s\S]*?)<\/verdict>/i.exec(rawText);
    if (m) {
      return {
        status: m[1].toUpperCase() === 'REVISE' ? 'REVISE' : 'APPROVE',
        body: m[2].trim(),
      };
    }
    const up = rawText.toUpperCase();
    if (up.includes('REVISE')) {
      return { status: 'REVISE', body: rawText.replace(/<[^>]+>/g, '').trim().slice(0, 800) };
    }
    if (up.includes('APPROVE') || rawText.trim().length > 10) {
      return { status: 'APPROVE', body: rawText.replace(/<[^>]+>/g, '').trim().slice(0, 600) };
    }
    return null;
  }

  private async handleReviewerReply(
    answer: string,
    targetRuntime: SandboxRuntime,
    liveTurnRef: {
      reviewVerdict?: { status: 'APPROVE' | 'REVISE'; body: string } | null;
      toolSteps?: Array<{ icon: string; label: string; detail?: string; ok?: boolean; screenshot?: string | null }>;
      tokenCount?: number;
    },
    apiPromptSent: string,
  ): Promise<void> {
    if (this.autoFixCancelled) return;
    this.reviewerHistory.push({ prompt: apiPromptSent.slice(0, 8000), answer: answer.slice(0, 4000) });
    if (this.reviewerHistory.length > 8) this.reviewerHistory.shift();

    const parsed = this.parseStreamingCodeResponse(answer);
    const stepsLog = (liveTurnRef.toolSteps = liveTurnRef.toolSteps || []);
    const toolObs: string[] = [];

    for (const tc of parsed.toolCalls) {
      const name = tc.name.toLowerCase();
      const args = tc.arguments || {};
      if (name === 'read_file') {
        const p = String(args.path || this.codeStudio.getActiveContext()?.filename || '');
        const sLine = Number(args.start_line ?? 1);
        const eLine = Number(args.end_line ?? sLine + 200);
        const res = this.codeStudio.readFileLines(p, sLine, eLine);
        stepsLog.push({ icon: '📖', label: `Ревьюер читает ${res.path} (${res.startLine}–${res.endLine})`, ok: res.ok });
        toolObs.push(`[tool_result: read_file]\n${res.ok ? res.text : res.error}`);
        this.pushAgentStep(
          { role: 'reviewer', phase: 'observing', tool: 'files', title: `read_file ${res.path}`, detail: `стр. ${res.startLine}–${res.endLine}`, ok: res.ok },
          { toolDirection: 'return' },
        );
      } else if (name === 'search_in_file') {
        const p = String(args.path || this.codeStudio.getActiveContext()?.filename || '');
        const q = String(args.query || '');
        const res = this.codeStudio.searchInFile(p, q);
        stepsLog.push({ icon: '🔎', label: `Ревьюер ищет «${q.slice(0, 24)}» (${res.matchCount})`, ok: res.ok });
        toolObs.push(`[tool_result: search_in_file]\n${res.text}`);
        this.pushAgentStep(
          { role: 'reviewer', phase: 'observing', tool: 'files', title: `search «${q.slice(0, 20)}»`, detail: `${res.matchCount} совп.`, ok: res.ok },
          { toolDirection: 'return' },
        );
      } else if (name === 'list_files') {
        toolObs.push(`[tool_result: list_files]\n${this.codeStudio.getWorkspaceOverview()}`);
      }
    }

    const hasExplicitVerdict = /<verdict\b[^>]*status\s*=\s*["']?(APPROVE|REVISE)["']?[^>]*>[\s\S]*?<\/verdict>/i.test(
      answer,
    );

    if (toolObs.length > 0 && !hasExplicitVerdict && this.agentStepCount < this.maxAgentSteps && !this.autoFixCancelled) {
      this.agentStepCount += 1;
      this.updateChatMessagesView();
      await this.runPrompt(
        toolObs.join('\n\n') + '\n\nТеперь вынеси итоговый вердикт: <verdict status="APPROVE">...</verdict> или <verdict status="REVISE">...</verdict>.',
        false,
        {
          agentRole: 'reviewer',
          isAgentStep: true,
          displayPrompt: `👁 Ревьюер изучил код → выносит вердикт...`,
        },
      );
      return;
    }

    const verdict = this.parseReviewerVerdict(answer) || { status: 'APPROVE', body: 'Проверка завершена.' };
    liveTurnRef.reviewVerdict = verdict;
    this.updateChatMessagesView();

    const fname = this.codeStudio.getActiveContext()?.filename || 'файл';

    if (verdict.status === 'APPROVE') {
      this.pushAgentStep(
        {
          role: 'reviewer',
          phase: 'approved',
          tool: null,
          title: `✓ APPROVE · ${fname}`,
          detail: verdict.body.slice(0, 140),
          ok: true,
          verdict: 'APPROVE',
          tokensUsed: liveTurnRef.tokenCount || 0,
          handoffTo: 'coder',
        },
        {
          handoffFrom: 'reviewer',
          handoffTo: 'coder',
          handoffLabel: '✓ Одобрено (APPROVE)',
          handoffStamp: Date.now(),
          activeTool: null,
          toolDirection: 'idle',
        },
      );
      this.codeStudio.setAutoFixStatus('passed', `✓ Кодер + Ревьюер: ОДОБРЕНО (APPROVE) · ${fname}`);
      this.agentStepCount = 0;
      this.reviewRound = 0;
      return;
    }

    if (this.reviewRound >= this.maxReviewRounds || this.agentStepCount >= this.maxAgentSteps || this.autoFixCancelled) {
      this.pushAgentStep({
        role: 'reviewer',
        phase: 'revise',
        tool: null,
        title: `⚠ REVISE (лимит раундов)`,
        detail: verdict.body.slice(0, 140),
        ok: false,
        verdict: 'REVISE',
        tokensUsed: liveTurnRef.tokenCount || 0,
      });
      this.codeStudio.setAutoFixStatus('failed', `⚠ Ревьюер отметил замечания (достигнут лимит ${this.maxReviewRounds} раундов)`);
      return;
    }

    this.reviewRound += 1;
    this.agentStepCount += 1;
    const round = this.reviewRound;
    this.pushAgentStep(
      {
        role: 'reviewer',
        phase: 'revise',
        tool: null,
        title: `⚠ REVISE → Кодеру (${round}/${this.maxReviewRounds})`,
        detail: verdict.body.slice(0, 160),
        ok: false,
        verdict: 'REVISE',
        tokensUsed: liveTurnRef.tokenCount || 0,
        handoffTo: 'coder',
      },
      {
        handoffFrom: 'reviewer',
        handoffTo: 'coder',
        handoffLabel: `⚠ Замечания REVISE (${round}/${this.maxReviewRounds})`,
        handoffStamp: Date.now(),
        activeTool: null,
        toolDirection: 'idle',
      },
    );
    this.codeStudio.setAutoFixStatus(
      'fixing',
      `👁 Ревьюер → ⚡ Кодер (раунд ${round}/${this.maxReviewRounds}): переданы замечания на точечную правку...`,
    );

    const revisePrompt = [
      `Агент-РЕВЬЮЕР проверил файл \`${fname}\` (${targetRuntime}) и вернул статус REVISE (раунд ${round}/${this.maxReviewRounds}).`,
      'Замечания Ревьюера:',
      verdict.body,
      '',
      `Внеси точечную правку через <edit_file path="${fname}"> (при необходимости сначала прочитай нужные строки через <read_file .../>). НЕ переписывай весь файл заново!`,
    ].join('\n');

    await this.runPrompt(revisePrompt, false, {
      agentRole: 'coder',
      isAgentStep: true,
      displayPrompt: `👁 Ревьюер → ⚡ Кодер (REVISE ${round}/${this.maxReviewRounds}):\n${verdict.body.slice(0, 240)}`,
    });
  }

  private buildCodeSystemPrompt(
    runtime: SandboxRuntime,
    filename: string,
    includeCodeBody: boolean,
  ): string {
    const langMeta: Record<SandboxRuntime, { label: string; fence: string; sampleFile: string; rules: string }> = {
      python: {
        label: 'Python 3',
        fence: 'python',
        sampleFile: 'fractal.py',
        rules:
          'Доступны numpy, matplotlib, Pillow (PIL). Графики выводи через `plt.show()` (автосохранение PNG). Также можно сохранять `preview.svg` / `preview.html`. Добавляй самопроверки `assert`.',
      },
      web: {
        label: 'HTML / CSS / JS / Three.js',
        fence: 'html',
        sampleFile: 'fluid_sim.html',
        rules:
          'Пиши полный самодостаточный HTML-документ (`<!doctype html>...</html>`). Для 3D используй локальные ES modules: `import * as THREE from \'three\'; import { OrbitControls } from \'three/addons/controls/OrbitControls.js\';` (работает офлайн через importmap, НЕ используй внешние CDN). Для `<canvas>` всегда проверяй `if (W <= 0 || H <= 0) return;` и корректно инициализируй размеры при загрузке и resize.',
      },
      node: {
        label: 'Node.js (JavaScript)',
        fence: 'js',
        sampleFile: 'app.js',
        rules:
          'Пиши чистый JavaScript под Node.js (только встроенные модули `node:*` / `fs` / `assert`). Для визуального превью можно сохранить `preview.svg` или `preview.html`. Добавляй проверки через `node:assert`.',
      },
      rust: {
        label: 'Rust (нативный rustc -O, только std)',
        fence: 'rust',
        sampleFile: 'program.rs',
        rules:
          'Используй ТОЛЬКО стандартную библиотеку `std::*` (внешние крейты недоступны, компиляция `rustc -O`). Для визуального превью пиши `preview.svg`, `preview.html` или `preview.ppm` (P6, авто-PNG). Всегда включай `#[cfg(test)] mod tests { #[test] ... }` — песочница автоматически прогоняет `rustc --test`.',
      },
    };

    const spec = langMeta[runtime] || langMeta.python;
    const workspaceOverview = this.codeStudio.getWorkspaceOverview();
    const fileOutline = includeCodeBody ? this.codeStudio.getFileOutline(filename) : '';
    const hasVision = Boolean(this.info?.model_config?.supports_vision);

    const lines = [
      'Ты — автономный AI-инженер внутри IDE-среды DK NEURO Coding Studio (как Cursor / Antigravity).',
      'У ТЕБЯ ЕСТЬ ПРЯМЫЕ ИНСТРУМЕНТЫ для чтения любых строк своих файлов, поиска по коду, точечных правок прямо в редакторе, запуска программ и инспекции живого окна превью.',
      `АКТИВНЫЙ ЯЗЫК В ВЕРХНЕМ МЕНЮ: ${spec.label} (активная вкладка: ${filename}). Пиши и правь код СТРОГО на языке ${spec.label}.`,
      spec.rules,
      '',
      '=== ТВОИ ИНСТРУМЕНТЫ (единый XML-формат) ===',
      '1) Прочитать точные пронумерованные строки любого файла (НИКОГДА не угадывай строки и не говори «нет доступа к файлу» — просто вызови read_file!):',
      `<read_file path="${filename}" start_line="1" end_line="220" />`,
      '2) Найти строку/функцию/переменную в файле:',
      `<search_in_file path="${filename}" query="createImageData" />`,
      '3) Список всех файлов/вкладок:',
      '<list_files />',
      `4) Запустить код и проинспектировать живое окно превью (JS-ошибки, размеры canvas, заполненность пикселей, FPS${hasVision ? ', + реальный Vision-скриншот превью!' : ''}):`,
      `<run_and_inspect capture_screenshot="${hasVision ? 'true' : 'false'}" />`,
      '5) Внести ТОЧЕЧНУЮ правку прямо внутрь существующего файла (НЕ переписывай весь файл целиком!):',
      `Вариант А — по контексту SEARCH/REPLACE:`,
      `<edit_file path="${filename}">`,
      '<<<<<<< SEARCH',
      'точные существующие строки из файла (3–8 строк)',
      '=======',
      'новые изменённые строки',
      '>>>>>>> REPLACE',
      '</edit_file>',
      `Вариант Б — по точным номерам строк из read_file:`,
      `<edit_file path="${filename}" start_line="42" end_line="50">`,
      'новый код вместо строк 42–50',
      '</edit_file>',
      `6) Создать НОВУЮ программу в НОВОЙ вкладке редактора (код пойдёт сразу в редактор, а не в чат):`,
      `<create_file path="${spec.sampleFile}">`,
      'полный законченный код программы до самого конца',
      '</create_file>',
      '',
      '=== ПРАВИЛА РАБОТЫ АГЕНТА ===',
      '- При правке существующего файла: если нужных строк нет целиком в обзоре ниже — СНАЧАЛА вызови read_file или search_in_file (и больше ничего, жди результата инструмента), затем внеси точечную правку через <edit_file>.',
      '- Не пиши длинные рассуждения вслух («пользователь просит... мне нужно...») и не цитируй ошибки в ``` — сразу вызывай инструмент или вноси правку.',
      '- При создании НОВОЙ программы используй <create_file path="..."> — после завершения песочница сама запустит код и проверит превью.',
      `- ${tr('После успешного выполнения дай краткий итог пользователю (1–3 предложения по-русски).', 'After successful execution, give the user a concise summary (1–3 sentences in English).')}`,
      '',
      workspaceOverview,
    ];

    if (fileOutline) {
      lines.push('', '=== КОД АКТИВНОЙ ВКЛАДКИ ===', fileOutline);
    }

    return lines.join('\n');
  }

  private async handleCodeReplyAndAutoTest(
    answer: string,
    targetRuntime: SandboxRuntime,
    wasAutoFix: boolean,
    liveTurnRef: {
      editorFilePath?: string;
      editorLines?: number;
      isPatchTurn?: boolean;
      truncated?: boolean;
      tokenCount?: number;
      toolSteps?: Array<{
        icon: string;
        label: string;
        detail?: string;
        ok?: boolean;
        screenshot?: string | null;
      }>;
    },
    liveTabPromise: Promise<string> | null,
    promptHint: string,
    wasTruncated: boolean,
  ): Promise<void> {
    if (this.autoFixCancelled) return;
    if (liveTabPromise) {
      await liveTabPromise.catch(() => '');
    }
    if (this.autoFixCancelled) return;

    const parsed = this.parseStreamingCodeResponse(answer);
    const autoFixOn = this.codeStudio.isAutoFixEnabled();
    const hasVision = Boolean(this.info?.model_config?.supports_vision);
    const stepsLog = (liveTurnRef.toolSteps = liveTurnRef.toolSteps || []);
    const toolObservations: string[] = [];
    let needsFollowupTurn = false;
    let followupScreenshot: string | null = null;
    let didModifyCode = false;
    let explicitRunRequested = false;
    let explicitWantShot = false;

    // 1) Execute read-only / inspection tool calls (list_files, read_file, search_in_file, run_and_inspect)
    for (const tc of parsed.toolCalls) {
      const name = tc.name.toLowerCase();
      const args = tc.arguments || {};
      if (name === 'list_files') {
        const overview = this.codeStudio.getWorkspaceOverview();
        stepsLog.push({ icon: '📂', label: `list_files (${this.codeStudio.getFileNames().length} ф.)`, ok: true });
        toolObservations.push(`[tool_result: list_files]\n${overview}`);
        needsFollowupTurn = true;
      } else if (name === 'read_file') {
        const p = String(args.path || this.codeStudio.getActiveContext()?.filename || '');
        const sLine = Number(args.start_line ?? args.startLine ?? 1);
        const eLine = Number(args.end_line ?? args.endLine ?? sLine + 219);
        const res = this.codeStudio.readFileLines(p, sLine, eLine);
        stepsLog.push({
          icon: '📖',
          label: `read_file ${res.path} (стр. ${res.startLine}–${res.endLine}/${res.totalLines})`,
          ok: res.ok,
        });
        toolObservations.push(`[tool_result: read_file]\n${res.ok ? res.text : res.error}`);
        needsFollowupTurn = true;
      } else if (name === 'search_in_file' || name === 'grep' || name === 'search') {
        const p = String(args.path || this.codeStudio.getActiveContext()?.filename || '');
        const q = String(args.query || args.pattern || '');
        const res = this.codeStudio.searchInFile(p, q);
        stepsLog.push({
          icon: '🔎',
          label: `search «${q.slice(0, 28)}» в ${p} (${res.matchCount} совп.)`,
          ok: res.ok,
        });
        toolObservations.push(`[tool_result: search_in_file]\n${res.text}`);
        needsFollowupTurn = true;
      } else if (name === 'run_and_inspect' || name === 'run' || name === 'inspect_preview') {
        explicitRunRequested = true;
        if (args.capture_screenshot !== false && hasVision) {
          explicitWantShot = true;
        }
        if (typeof args.entry === 'string' && args.entry.trim()) {
          await this.codeStudio.focusFileTab(args.entry.trim());
        }
      } else if (name === 'edit_file') {
        // Also support JSON-encoded edit_file tool calls gracefully
        const p = String(args.path || this.codeStudio.getActiveContext()?.filename || '');
        if (typeof args.start_line === 'number' && typeof args.end_line === 'number' && typeof args.new_code === 'string') {
          const r = await this.codeStudio.applyLineRangeEdit(p, args.start_line, args.end_line, args.new_code, false);
          didModifyCode = true;
          liveTurnRef.isPatchTurn = true;
          liveTurnRef.editorFilePath = this.codeStudio.getActiveContext()?.filename;
          stepsLog.push({
            icon: '✦',
            label: `edit_file ${p} (стр. ${args.start_line}–${args.end_line} · +${r.addedLines}/-${r.removedLines})`,
            ok: r.applied > 0,
          });
          const around = this.codeStudio.readFileLines(p, Math.max(1, r.firstChangedLine - 4), r.firstChangedLine + r.addedLines + 4);
          toolObservations.push(`[tool_result: edit_file OK]\n${around.text}`);
        } else if (typeof args.search === 'string' && typeof args.replace === 'string') {
          const r = await this.codeStudio.applySearchReplaceToFile(p, [{ search: args.search, replace: args.replace }], false);
          didModifyCode = r.applied > 0;
          liveTurnRef.isPatchTurn = true;
          liveTurnRef.editorFilePath = this.codeStudio.getActiveContext()?.filename;
          stepsLog.push({
            icon: '✦',
            label: `edit_file ${p} (+${r.addedLines}/-${r.removedLines})`,
            ok: r.applied > 0,
          });
          toolObservations.push(
            r.applied > 0
              ? `[tool_result: edit_file OK]\nПрименено (+${r.addedLines}/-${r.removedLines} стр.)`
              : `[tool_result: edit_file FAILED]\nФрагмент search не совпал с файлом ${p}. Вызови read_file для просмотра точных строк.`,
          );
          if (r.applied === 0) needsFollowupTurn = true;
        }
      }
    }

    // 2) Execute <edit_file ...> XML blocks (both line-range and SEARCH/REPLACE!)
    if (parsed.editBlocks.length > 0 && !this.codeStudio.isEditorStreaming()) {
      liveTurnRef.isPatchTurn = true;
      for (const eb of parsed.editBlocks) {
        const targetPath = eb.path || this.codeStudio.getActiveContext()?.filename || '';
        if (eb.hunks.length > 0) {
          const pRes = await this.codeStudio.applySearchReplaceToFile(targetPath, eb.hunks, false);
          liveTurnRef.editorFilePath = this.codeStudio.getActiveContext()?.filename || targetPath;
          if (pRes.applied > 0) {
            didModifyCode = true;
            stepsLog.push({
              icon: '✦',
              label: `Правка ${liveTurnRef.editorFilePath} (${pRes.applied} бл. · +${pRes.addedLines}/-${pRes.removedLines})`,
              ok: true,
            });
            const around = this.codeStudio.readFileLines(
              liveTurnRef.editorFilePath || targetPath,
              Math.max(1, pRes.firstChangedLine - 4),
              pRes.firstChangedLine + pRes.addedLines + 5,
            );
            toolObservations.push(`[tool_result: edit_file OK (${liveTurnRef.editorFilePath})]\n${around.text}`);
          } else {
            stepsLog.push({
              icon: '⚠',
              label: `Правка ${targetPath} не совпала (SEARCH не найден)`,
              ok: false,
            });
            toolObservations.push(
              `[tool_result: edit_file FAILED (${targetPath})]\nБлок SEARCH не совпал с текущим содержимым ${targetPath}. Вызови read_file или search_in_file, чтобы получить точные номера строк и текст, и повтори <edit_file>.`,
            );
            needsFollowupTurn = true;
          }
        } else if (eb.startLine !== undefined && eb.endLine !== undefined) {
          const pRes = await this.codeStudio.applyLineRangeEdit(
            targetPath,
            eb.startLine,
            eb.endLine,
            eb.rawBody,
            false,
          );
          liveTurnRef.editorFilePath = this.codeStudio.getActiveContext()?.filename || targetPath;
          didModifyCode = true;
          stepsLog.push({
            icon: '✦',
            label: `Правка ${liveTurnRef.editorFilePath} (стр. ${eb.startLine}–${eb.endLine} · +${pRes.addedLines}/-${pRes.removedLines})`,
            ok: true,
          });
          const around = this.codeStudio.readFileLines(
            liveTurnRef.editorFilePath || targetPath,
            Math.max(1, eb.startLine - 4),
            eb.startLine + pRes.addedLines + 4,
          );
          toolObservations.push(`[tool_result: edit_file OK (${liveTurnRef.editorFilePath})]\n${around.text}`);
        }
      }
      this.updateChatMessagesView();
    } else if (!this.codeStudio.isEditorStreaming()) {
      // 3) Fallback: standalone ```patch SEARCH/REPLACE blocks
      const hunks = this.extractPatchHunks(answer);
      if (hunks.length > 0) {
        liveTurnRef.isPatchTurn = true;
        const pRes = await this.codeStudio.applySearchReplacePatches(hunks, false);
        liveTurnRef.editorFilePath = this.codeStudio.getActiveContext()?.filename;
        if (pRes.applied > 0) {
          didModifyCode = true;
          stepsLog.push({
            icon: '✦',
            label: `Правка ${liveTurnRef.editorFilePath} (${pRes.applied} бл. · +${pRes.addedLines}/-${pRes.removedLines})`,
            ok: true,
          });
        } else {
          stepsLog.push({
            icon: '⚠',
            label: `Патч не совпал с ${liveTurnRef.editorFilePath}`,
            ok: false,
          });
          toolObservations.push(
            `[tool_result: patch FAILED]\nФрагмент SEARCH не совпал с файлом ${liveTurnRef.editorFilePath}. Вызови read_file с нужным диапазоном строк и примени точную правку через <edit_file>.`,
          );
          needsFollowupTurn = true;
        }
        this.updateChatMessagesView();
      }
    }

    // 4) Finalize live-streamed new file tab (or create from valid <create_file> / language-tagged fence)
    if (this.codeStudio.isEditorStreaming()) {
      const cleanCode = parsed.codeBody.trim() || this.codeStudio.getActiveContext()?.code || '';
      const savedPath = await this.codeStudio.finishLiveCodeTab(cleanCode, parsed.explicitFilename);
      liveTurnRef.editorFilePath = savedPath;
      liveTurnRef.editorLines = Math.max(1, cleanCode.split('\n').length);
      didModifyCode = true;
      stepsLog.push({ icon: '📄', label: `Создана вкладка ${savedPath} (${liveTurnRef.editorLines} стр.)`, ok: true });
      this.updateChatMessagesView();
    } else if (!didModifyCode && parsed.hasFence && !parsed.isPatch && parsed.codeBody.trim().length > 20) {
      const rt = this.runtimeFromFenceLang(parsed.fenceLang, targetRuntime);
      const fn = wasAutoFix
        ? this.codeStudio.getActiveContext()?.filename || this.codeStudio.pickNewFilename(rt, promptHint)
        : this.codeStudio.pickNewFilename(rt, promptHint, parsed.explicitFilename);
      await this.codeStudio.beginLiveCodeTab(fn, rt, wasAutoFix);
      const savedPath = await this.codeStudio.finishLiveCodeTab(parsed.codeBody.trim());
      liveTurnRef.editorFilePath = savedPath;
      liveTurnRef.editorLines = Math.max(1, parsed.codeBody.trim().split('\n').length);
      didModifyCode = true;
      stepsLog.push({ icon: '📄', label: `Создана вкладка ${savedPath} (${liveTurnRef.editorLines} стр.)`, ok: true });
      this.updateChatMessagesView();
    }

    if (wasTruncated && !parsed.isClosed && didModifyCode) {
      liveTurnRef.truncated = true;
      this.updateChatMessagesView();
      this.codeStudio.setAutoFixStatus(
        'failed',
        '⚠ Код оборвался на лимите токенов — нажмите «↻ Дописать код» в чате',
      );
      return;
    }

    // 5) If model only called read_file / search_in_file / list_files (and didn't edit or run yet), hand observations right back!
    if (needsFollowupTurn && !didModifyCode && !explicitRunRequested) {
      this.updateChatMessagesView();
      this.pushAgentStep(
        {
          role: 'coder',
          phase: 'observing',
          tool: 'files',
          title: stepsLog.at(-1)?.label || 'Чтение файла',
          detail: `${toolObservations.length} инструмент(а)`,
          ok: true,
          tokensUsed: liveTurnRef.tokenCount || 0,
        },
        { toolDirection: 'return' },
      );
      if (this.agentStepCount >= this.maxAgentSteps || this.autoFixCancelled) {
        this.codeStudio.setAutoFixStatus('failed', `⚠ Достигнут лимит шагов агента (${this.maxAgentSteps})`);
        return;
      }
      this.agentStepCount += 1;
      const stepNo = this.agentStepCount;
      const labelsSummary = stepsLog.map((s) => `${s.icon} ${s.label}`).join(' · ');
      this.codeStudio.setAutoFixStatus(
        'testing',
        `⟳ Агент (шаг ${stepNo}/${this.maxAgentSteps}): изучает файл и готовит правку...`,
      );
      await this.runPrompt(
        toolObservations.join('\n\n') +
          '\n\nТеперь внеси нужную точечную правку через <edit_file ...> (или вызови ещё один инструмент, если нужно прочитать другие строки).',
        false,
        {
          agentRole: 'coder',
          isAgentStep: true,
          displayPrompt: `🔧 Шаг агента ${stepNo}/${this.maxAgentSteps}: ${labelsSummary}`,
        },
      );
      return;
    }

    // 6) Run & Inspect sandbox whenever code was created/modified OR explicitly requested by run_and_inspect!
    if (!didModifyCode && !explicitRunRequested) {
      if (wasAutoFix) {
        this.codeStudio.setAutoFixStatus('failed', '✕ Модель не вернула правку или вызов инструмента');
      }
      this.updateChatMessagesView();
      return;
    }

    if (this.autoFixCancelled) return;
    const ctxNow = this.codeStudio.getActiveContext();
    const fname = ctxNow?.filename || 'code';
    const rt = ctxNow?.runtime || targetRuntime;
    const captureShot =
      explicitWantShot ||
      this.multiAgentEnabled ||
      (hasVision && (rt === 'web' || rt === 'rust' || rt === 'python'));

    this.pushAgentStep(
      {
        role: 'coder',
        phase: 'executing',
        tool: 'sandbox',
        title: `Запуск ${fname}`,
        detail: rt === 'rust' ? 'rustc -O + #[test]' : rt,
        ok: true,
        tokensUsed: liveTurnRef.tokenCount || 0,
      },
      { toolDirection: 'exec' },
    );

    this.codeStudio.setAutoFixStatus(
      'testing',
      `⟳ Запуск и инспекция ${fname} (${rt === 'rust' ? 'rustc -O + #[test]' : rt})...`,
    );
    const runRes = await this.codeStudio.runActiveCode({ captureScreenshot: captureShot });
    if (runRes.aborted || this.autoFixCancelled) {
      this.codeStudio.setAutoFixStatus(null);
      return;
    }

    if (runRes.screenshotDataUrl) {
      this.pushPreviewScreenshotToVision3D(runRes.screenshotDataUrl);
    }

    const telemetryTxt = runRes.telemetry ? this.codeStudio.formatTelemetrySummary(runRes.telemetry) : '';
    const zeroCanvas = Boolean(runRes.telemetry?.canvases.some((c) => c.width === 0 || c.height === 0));
    const blankCanvas = Boolean(
      runRes.telemetry?.canvases.length &&
        runRes.telemetry.canvases.every((c) => c.width > 0 && c.nonBgPct < 0.25 && c.distinctColors <= 2),
    );
    const c0 = runRes.telemetry?.canvases?.[0];
    const runBadgeDetail = c0
      ? `${c0.width}×${c0.height} · ${c0.nonBgPct}% · ${runRes.telemetry?.rafFrames ?? 0} fps`
      : `${runRes.durationMs} мс${runRes.artifactsCount > 0 ? ` · превью: ${runRes.artifactsCount}` : ''}`;

    stepsLog.push({
      icon: runRes.ok && !zeroCanvas ? '👁' : '✕',
      label: `Инспекция ${fname} · ${runRes.ok && !zeroCanvas ? 'OK' : `код ${runRes.exitCode}`}`,
      detail: runBadgeDetail,
      ok: runRes.ok && !zeroCanvas,
      screenshot: explicitRunRequested || !runRes.ok || zeroCanvas || blankCanvas ? runRes.screenshotDataUrl : null,
    });
    this.updateChatMessagesView();

    const runOk = runRes.ok && !zeroCanvas;
    this.pushAgentStep(
      {
        role: 'coder',
        phase: runOk ? 'observing' : 'revise',
        tool: runRes.screenshotDataUrl ? 'vision' : 'sandbox',
        title: runOk ? `Превью OK · ${fname}` : `Ошибка код ${runRes.exitCode}`,
        detail: runBadgeDetail,
        ok: runOk,
        durationMs: runRes.durationMs,
        screenshotUrl: runRes.screenshotDataUrl || null,
      },
      { toolDirection: 'return', toolStatusOk: runOk },
    );

    if (explicitRunRequested || !runOk || needsFollowupTurn) {
      if (runOk && !explicitRunRequested && !needsFollowupTurn) {
        // clean pass!
      } else {
        const shouldContinue =
          (explicitRunRequested || needsFollowupTurn || (autoFixOn && !runOk)) &&
          this.agentStepCount < this.maxAgentSteps &&
          !this.autoFixCancelled;

        if (!shouldContinue) {
          if (!runOk) {
            this.codeStudio.setAutoFixStatus(
              'failed',
              autoFixOn
                ? `✕ Ошибка сохраняется после ${this.agentStepCount} шагов агента (код ${runRes.exitCode})`
                : `✕ Тест завершился с ошибкой (код ${runRes.exitCode}) · авто-фикс выключен`,
            );
          } else {
            this.codeStudio.setAutoFixStatus('passed', `✓ Проверено · ${runBadgeDetail}`);
          }
          return;
        }

        let nearErrorCode = '';
        const errTxt = runRes.errorSummary.trim();
        const lineHit = errTxt.match(/(?:line\s+|:\s*)(\d{1,5})/i);
        if (lineHit) {
          const ln = parseInt(lineHit[1], 10);
          if (Number.isFinite(ln) && ln > 0) {
            const snippet = this.codeStudio.readFileLines(fname, Math.max(1, ln - 14), ln + 14);
            if (snippet.ok) {
              nearErrorCode = `\n\nТочные строки рядом со строкой ${ln} в ${fname}:\n${snippet.text}`;
            }
          }
        }

        const obsParts: string[] = [
          ...toolObservations,
          `[tool_result: run_and_inspect (${fname}, ${rt})]`,
          `Статус: ${runOk ? 'УСПЕХ (код 0)' : `ОШИБКА (код ${runRes.exitCode})`}`,
          `Время: ${runRes.durationMs} мс`,
        ];
        if (errTxt) obsParts.push(`Ошибки:\n${errTxt.slice(0, 2200)}`);
        if (runRes.stdout.trim()) obsParts.push(`STDOUT:\n${runRes.stdout.trim().slice(-1000)}`);
        if (runRes.consoleLogs?.trim()) obsParts.push(`Console:\n${runRes.consoleLogs.trim().slice(-600)}`);
        if (telemetryTxt) obsParts.push(`Живая телеметрия окна превью:\n${telemetryTxt}`);
        if (blankCanvas) {
          obsParts.push(
            '⚠ Внимание: canvas имеет размеры, но заполнен почти одним фоновым цветом (возможно, ничего не рисуется до клика или сломана отрисовка). Проверь приложенный скриншот!',
          );
        }
        if (nearErrorCode) obsParts.push(nearErrorCode);

        followupScreenshot = hasVision ? runRes.screenshotDataUrl || null : null;
        if (followupScreenshot) {
          obsParts.push('К этому сообщению приложен реальный скриншот текущего окна превью — посмотри на него визуально!');
        }

        if (!runOk) {
          obsParts.push(
            `\nИсправь причину ошибки точечной правкой через <edit_file path="${fname}"> (или сначала прочти нужные строки через read_file). НЕ переписывай весь файл заново, если достаточно точечной правки!`,
          );
        } else {
          obsParts.push(
            '\nПроанализируй результат и скриншот: если всё работает и выглядит корректно — просто кратко отчитайся пользователю (без лишних вызовов инструментов). Если заметил дефект — исправь через <edit_file>.',
          );
        }

        this.agentStepCount += 1;
        const stepNo = this.agentStepCount;
        this.codeStudio.setAutoFixStatus(
          runOk ? 'testing' : 'fixing',
          runOk
            ? `👁 Агент (${stepNo}/${this.maxAgentSteps}): проверяет результат${followupScreenshot ? ' и скриншот превью' : ''}...`
            : `⟳ Авто-фикс (${stepNo}/${this.maxAgentSteps}): ошибка + телеметрия переданы модели...`,
        );

        const shortDiag = errTxt
          ? errTxt.split('\n').filter(Boolean).slice(0, 3).join('\n').slice(0, 220)
          : runBadgeDetail;

        await this.runPrompt(obsParts.join('\n'), false, {
          agentRole: 'coder',
          isAutoFix: !runOk,
          isAgentStep: true,
          attachImageDataUrl: followupScreenshot,
          displayPrompt: runOk
            ? `👁 Результат инспекции ${fname} (${runBadgeDetail})${followupScreenshot ? ' + скриншот' : ''}`
            : `🛠 Авто-фикс (${stepNo}/${this.maxAgentSteps} · ${fname}, код ${runRes.exitCode}):\n${shortDiag}`,
        });
        return;
      }
    }

    // MULTI-AGENT HANDOFF: Coder passed sandbox -> independent REVIEWER audits code + telemetry + Vision screenshot!
    if (
      this.multiAgentEnabled &&
      this.reviewRound < this.maxReviewRounds &&
      this.agentStepCount < this.maxAgentSteps &&
      !this.autoFixCancelled
    ) {
      const reviewShot = hasVision ? runRes.screenshotDataUrl || null : null;
      this.pushAgentStep(
        {
          role: 'coder',
          phase: 'reviewing',
          tool: reviewShot ? 'vision' : null,
          title: `Кодер → Ревьюер · ${fname}`,
          detail: runBadgeDetail,
          ok: true,
          handoffTo: 'reviewer',
          screenshotUrl: reviewShot,
        },
        {
          handoffFrom: 'coder',
          handoffTo: 'reviewer',
          handoffLabel: `→ На ревью (${fname})`,
          handoffStamp: Date.now(),
          activeRole: 'reviewer',
          phase: 'reviewing',
          activeTool: reviewShot ? 'vision' : null,
          toolDirection: reviewShot ? 'return' : 'idle',
        },
      );
      this.codeStudio.setAutoFixStatus(
        'testing',
        `👁 Агент-Ревьюер проверяет ${fname}${reviewShot ? ' + скриншот превью (Vision)' : ''}...`,
      );

      const reviewReq = [
        `Исходная задача пользователя: ${this.currentUserTaskGoal || promptHint}`,
        `Файл на проверке: ${fname} (${rt})`,
        `Результат запуска в песочнице: код ${runRes.exitCode} · ${runRes.durationMs} мс`,
        telemetryTxt ? `Телеметрия окна превью:\n${telemetryTxt}` : '',
        runRes.stdout.trim() ? `STDOUT:\n${runRes.stdout.trim().slice(-900)}` : '',
        blankCanvas ? '⚠ Внимание: canvas сейчас почти однотонный (проверь, рисуется ли контент сразу или только по клику).' : '',
        reviewShot ? 'К сообщению приложен реальный скриншот окна превью — оцени его глазами!' : '',
        '',
        'Проведи ревью кода и результата. Верни <verdict status="APPROVE">...</verdict> или <verdict status="REVISE">...</verdict> (при необходимости сначала вызови <read_file .../>).',
      ]
        .filter(Boolean)
        .join('\n');

      await this.runPrompt(reviewReq, false, {
        agentRole: 'reviewer',
        isAgentStep: true,
        attachImageDataUrl: reviewShot,
        displayPrompt: `⚡ Кодер → 👁 Ревьюер · проверка ${fname} (${runBadgeDetail})${reviewShot ? ' + Vision' : ''}`,
      });
      return;
    }

    const stepsDone = this.agentStepCount;
    this.agentStepCount = 0;
    this.autoFixAttempt = 0;
    const passMsg =
      stepsDone > 0
        ? `✓ Проверено и исправлено (${stepsDone} шаг.) · ${runBadgeDetail}`
        : `✓ Авто-тест пройден · ${runBadgeDetail}`;
    this.pushAgentStep(
      {
        role: 'coder',
        phase: 'approved',
        tool: null,
        title: `✓ Готово · ${fname}`,
        detail: runBadgeDetail,
        ok: true,
      },
      { activeTool: null, toolDirection: 'idle' },
    );
    this.codeStudio.setAutoFixStatus('passed', passMsg);
  }

  private async runPrompt(
    prompt: string,
    isRerun = false,
    options?: {
      isAutoFix?: boolean;
      isAgentStep?: boolean;
      agentRole?: AgentRole;
      displayPrompt?: string;
      attachImageDataUrl?: string | null;
    },
  ): Promise<void> {
    const cleanPrompt = prompt.trim();
    const attachedImg = options?.attachImageDataUrl ?? this.pendingImageDataUrl;
    const attachedVis = options?.attachImageDataUrl ? null : this.pendingVisionInfo;
    if (!cleanPrompt && !attachedImg) return;
    const effectivePrompt = cleanPrompt || 'Подробно проанализируй и опиши это изображение.';
    const displayPromptText = options?.displayPrompt?.trim() || effectivePrompt;
    const isAutoFixTurn = Boolean(options?.isAutoFix);
    const isAgentStepTurn = Boolean(options?.isAgentStep) || isAutoFixTurn;
    const turnAgentRole: AgentRole = options?.agentRole ?? 'coder';

    if (!isAgentStepTurn) {
      this.autoFixAttempt = 0;
      this.agentStepCount = 0;
      this.reviewRound = 0;
      this.reviewerHistory = [];
      this.autoFixCancelled = false;
      this.currentUserTaskGoal = effectivePrompt.slice(0, 1200);
      this.codeStudio?.setAutoFixStatus(null);
      if (this.mode === 'code') {
        this.agentSceneState.agents.coder.verdict = null;
        this.agentSceneState.agents.reviewer.verdict = null;
      }
    }

    if (this.info.active_profile === 'unloaded' || this.info.model_config.unloaded) {
      this.statusNotice = 'Модель выгружена — выберите модель в верхнем меню или в «Модели».';
      this.showModelMenu = true;
      this.renderTopBar();
      this.renderLeftPanel();
      return;
    }

    if (this.genAbortCtrl) {
      this.genAbortCtrl.abort();
      this.genAbortCtrl = null;
    }
    const abortCtrl = new AbortController();
    this.genAbortCtrl = abortCtrl;

    const genOriginMode = this.mode;
    if (genOriginMode === 'code' && !this.codeStudio.isInitialized()) {
      await this.codeStudio.ensureInitialized(this.codeStudio.getRuntime(), false);
    }
    const codeCtx = genOriginMode === 'code' ? this.codeStudio.getActiveContext() : null;
    const activeCodeRuntime: SandboxRuntime = codeCtx?.runtime ?? this.codeStudio?.getRuntime() ?? 'python';

    // Collect completed prior dialogue turns for true multi-turn KV-Cache context.
    // In Coding Studio mode, filter history to the active language and compress prior giant code dumps
    // (the active file's full source is already attached in system_prompt) to keep prefill fast and context spacious!
    const completedPriorAll = (
      isRerun && this.chatHistory.length > 0
        ? this.chatHistory.slice(0, -1)
        : this.chatHistory
    ).filter((t) => !t.isStreaming && t.fullAnswer);

    const completedPrior =
      genOriginMode === 'code'
        ? completedPriorAll.filter((t) => t.codeRuntime === activeCodeRuntime)
        : completedPriorAll;

    if (isRerun && this.chatHistory.length > 0) {
      this.chatHistory.pop();
    }

    const historyLimit = genOriginMode === 'code' ? 10 : 8;
    const recentSlice = completedPrior.slice(-historyLimit);
    const historyPayload =
      genOriginMode === 'code' && turnAgentRole === 'reviewer'
        ? this.reviewerHistory.slice(-6)
        : this.memoryEnabled
          ? recentSlice
              .filter((t) => genOriginMode !== 'code' || (t.agentRole ?? 'coder') === 'coder')
              .map((t, idx, arr) => {
                const isRecentAgentStep = idx >= arr.length - 4 && Boolean(t.isAgentStep);
                const rawUserPrompt = t.apiPrompt || t.prompt;
                const userOut = isRecentAgentStep ? rawUserPrompt.slice(0, 18000) : rawUserPrompt.slice(0, 1200);
                if (genOriginMode === 'code' && t.editorFilePath && t.fullAnswer.length > 600) {
                  const p = this.parseStreamingCodeResponse(t.fullAnswer);
                  const note = p.isPatch
                    ? `[Применена точечная правка в ${t.editorFilePath}]`
                    : `[Код записан во вкладку ${t.editorFilePath} (${t.editorLines ?? p.lineCount} стр.)]`;
                  const summary = [p.proseBefore, note, p.proseAfter].filter(Boolean).join('\n').slice(0, 1200);
                  return { prompt: userOut, answer: summary };
                }
                return { prompt: userOut, answer: t.fullAnswer.slice(0, 6000) };
              })
          : [];

    if (this.liveTokTimer !== null) {
      window.clearTimeout(this.liveTokTimer);
      this.liveTokTimer = null;
    }

    this.lastSubmittedPrompt = effectivePrompt;
    this.promptText = '';
    this.pendingImageDataUrl = null;
    this.pendingVisionInfo = null;
    if (attachedVis) {
      this.activeVisionInfo = attachedVis;
      this.scene.setVisionImage(attachedVis);
    }
    this.isTypingDraft = false;
    this.isGenerating = true;
    this.startGenTimer(Boolean(attachedImg));
    if (isAutoFixTurn) {
      this.genStageLabel = `Авто-фикс (${this.autoFixAttempt}/${this.maxAutoFixAttempts}) · анализ ошибки`;
    }
    this.followLiveStream = true;
    this.userPinnedInspector = false;
    this.samplingDirty = false;
    this.livePreviewSampling = null;
    this.inspected = attachedImg
      ? { kind: 'vision', label: 'Vision Encoder (ViT + mmproj)' }
      : { kind: 'tokenizer', label: 'Токенизация и проход промпта' };
    this.scene.clearSelection(false);
    this.scene.setPromptInputText(displayPromptText, true);
    this.scene.setGeneratingState(true, () => this.stopGeneration());

    const activeFault: FaultConfig =
      this.mode === 'faults'
        ? this.fault
        : { mode: 'none', intensity: 1.0, target_layer: 2, disabled_expert: -1 };
    const isFault = activeFault.mode !== 'none';
    const fMeta = this.info.knowledge.faults[activeFault.mode];

    // Instant 0ms feedback in Chat, 3D Summit Platform, 3D Memory Stack, and 3D Tower!
    const liveTurn = {
      prompt: displayPromptText,
      apiPrompt: effectivePrompt,
      imageDataUrl: attachedImg,
      tokens: [] as string[],
      fullAnswer: '',
      isFault,
      faultName: isFault ? fMeta.short : undefined,
      healthyAnswer: null as string | null,
      isStreaming: true,
      errorMessage: null as string | null,
      elapsedSec: undefined as number | undefined,
      tokenCount: undefined as number | undefined,
      tokPerSec: undefined as number | undefined,
      codeRuntime: genOriginMode === 'code' ? activeCodeRuntime : undefined,
      agentRole: genOriginMode === 'code' ? turnAgentRole : undefined,
      reviewVerdict: null as { status: 'APPROVE' | 'REVISE'; body: string } | null,
      isAutoFix: isAutoFixTurn,
      isAgentStep: isAgentStepTurn,
      editorFilePath: undefined as string | undefined,
      editorLines: undefined as number | undefined,
      isPatchTurn: false,
      truncated: false,
      toolSteps: [] as Array<{
        icon: string;
        label: string;
        detail?: string;
        ok?: boolean;
        screenshot?: string | null;
      }>,
    };
    this.chatHistory.push(liveTurn);
    if (this.chatHistory.length > 24) this.chatHistory.shift();

    this.scene.renderStaticMemoryStack(completedPriorAll, this.memoryEnabled);
    this.scene.beginPrefillPhase(
      this.trace?.tokenization && this.trace.tokenization.prompt === effectivePrompt
        ? this.trace.tokenization
        : undefined,
    );
    this.scene.update3DAnswerReadout({
      tokens: [],
      activeStepIdx: 0,
      fullAnswer: '',
      isFault,
      visible: this.mode !== 'training' && this.mode !== 'code',
      isStreaming: true,
    });
    this.renderTopBar();
    this.renderLeftPanel();
    this.renderBottomDock();
    this.renderInspector();

    let effSystemPrompt = this.systemPromptText.trim() || null;
    let effMaxTokens = this.maxNewTokens;
    if (genOriginMode === 'code') {
      const fname =
        codeCtx?.filename ||
        (activeCodeRuntime === 'web'
          ? 'index.html'
          : activeCodeRuntime === 'rust'
            ? 'main.rs'
            : activeCodeRuntime === 'node'
              ? 'index.js'
              : 'main.py');
      const codeSys =
        turnAgentRole === 'reviewer'
          ? this.buildReviewerSystemPrompt(activeCodeRuntime, fname)
          : this.buildCodeSystemPrompt(
              activeCodeRuntime,
              fname,
              this.attachCodeContext || isAgentStepTurn,
            );
      effSystemPrompt = (effSystemPrompt ? `${effSystemPrompt}\n\n` : '') + codeSys;
      effMaxTokens = turnAgentRole === 'reviewer' ? Math.max(this.maxNewTokens, 2048) : Math.max(this.maxNewTokens, 8192);

      const agCap = this.agentSceneState.agents[turnAgentRole];
      agCap.turns += 1;
      agCap.status = turnAgentRole === 'reviewer' ? 'Ревью + Vision' : isAutoFixTurn ? 'Авто-фикс' : 'Думает / Кодит';
      const estPromptToks = Math.round((effSystemPrompt.length + effectivePrompt.length) / 3.8);
      agCap.kvTokens = Math.max(agCap.kvTokens, estPromptToks);
      agCap.kvMb = Number(((agCap.kvTokens * 42) / 1024).toFixed(2));
      this.syncAgentScene({
        visible: true,
        activeRole: turnAgentRole,
        phase: turnAgentRole === 'reviewer' ? 'reviewing' : isAutoFixTurn ? 'revise' : 'coding',
        activeTool: attachedImg && turnAgentRole === 'reviewer' ? 'vision' : null,
        toolDirection: attachedImg && turnAgentRole === 'reviewer' ? 'return' : 'idle',
      });
    }

    // Live editor-streaming state for Coding Studio (streams full code straight into a new editor tab!)
    let liveRawAnswer = '';
    let liveTabState: 'none' | 'opening' | 'open' = 'none';
    let liveTabPromise: Promise<string> | null = null;
    let latestStreamedCode = '';
    let lastChatPhaseKey = '';
    let lastChatPaintMs = 0;

    const handleLiveCodeRouting = (fullText: string) => {
      if (genOriginMode !== 'code') return;
      if (turnAgentRole === 'reviewer') {
        const now = performance.now();
        if (now - lastChatPaintMs > 90) {
          lastChatPaintMs = now;
          this.updateChatMessagesView();
        }
        return;
      }
      const parsed = this.parseStreamingCodeResponse(fullText);
      const genDur = this.genFirstTokenMs > 0 ? Math.max(0.05, (performance.now() - this.genFirstTokenMs) / 1000) : 0.1;
      const rateStr = this.genTokenCount > 2 ? `${(this.genTokenCount / genDur).toFixed(1)} t/s` : '';

      if (parsed.hasFence && !parsed.isPatch) {
        latestStreamedCode = parsed.codeBody;
        liveTurn.editorLines = parsed.lineCount;
        // Wait ~1 line (or 55 chars) so any `<!-- file: ... -->` hint on line 1 names the new tab right away!
        const readyToName =
          parsed.codeBody.includes('\n') || parsed.codeBody.length >= 55 || parsed.isClosed;
        if (liveTabState === 'none' && readyToName) {
          liveTabState = 'opening';
          const targetRt = this.runtimeFromFenceLang(parsed.fenceLang, activeCodeRuntime);
          const chosenName =
            isAutoFixTurn && codeCtx?.filename
              ? codeCtx.filename
              : this.codeStudio.pickNewFilename(targetRt, effectivePrompt, parsed.explicitFilename);
          liveTurn.editorFilePath = chosenName;
          this.genStageLabel = `Пишет в ${chosenName}`;
          this.syncAgentScene({
            activeRole: 'coder',
            phase: 'coding',
            activeTool: 'editor',
            toolDirection: 'out',
            toolStatusOk: true,
          });
          liveTabPromise = this.codeStudio
            .beginLiveCodeTab(chosenName, targetRt, isAutoFixTurn)
            .then((actualName) => {
              liveTurn.editorFilePath = actualName;
              liveTabState = 'open';
              this.codeStudio.updateLiveStreamingCode(latestStreamedCode, rateStr);
              this.updateChatMessagesView();
              return actualName;
            });
          this.updateChatMessagesView();
          lastChatPhaseKey = 'code_stream';
          return;
        }
        if (liveTabState === 'open') {
          this.codeStudio.updateLiveStreamingCode(latestStreamedCode, rateStr);
          // Fast zero-rebuild counter update in chat card while streaming into editor
          const lineEl = document.getElementById('ag-live-editor-lines');
          if (lineEl) {
            lineEl.textContent = `${parsed.lineCount} стр.${rateStr ? ` · ${rateStr}` : ''}`;
          } else if (lastChatPhaseKey !== 'code_stream') {
            lastChatPhaseKey = 'code_stream';
            this.updateChatMessagesView();
          }
          if (parsed.isClosed && parsed.proseAfter) {
            const now = performance.now();
            if (now - lastChatPaintMs > 120) {
              lastChatPaintMs = now;
              this.updateChatMessagesView();
            }
          }
          return;
        }
      } else if (parsed.hasFence && parsed.isPatch) {
        liveTurn.isPatchTurn = true;
        liveTurn.editorFilePath = parsed.explicitFilename || codeCtx?.filename || liveTurn.editorFilePath;
        liveTurn.editorLines = parsed.lineCount;
        this.genStageLabel = `Правка ${liveTurn.editorFilePath || 'файла'}`;
        const lineEl = document.getElementById('ag-live-editor-lines');
        if (lineEl && lastChatPhaseKey === 'patch_stream') {
          lineEl.textContent = `${parsed.lineCount} стр.${rateStr ? ` · ${rateStr}` : ''}`;
        } else {
          lastChatPhaseKey = 'patch_stream';
          this.updateChatMessagesView();
        }
        return;
      } else if (parsed.isToolOnly) {
        this.genStageLabel = 'Вызов инструмента IDE';
        if (lastChatPhaseKey !== 'tool_stream') {
          lastChatPhaseKey = 'tool_stream';
          this.updateChatMessagesView();
        }
        return;
      }

      // Short prose intro before fence
      const now = performance.now();
      if (now - lastChatPaintMs > 70 || lastChatPhaseKey !== 'prose') {
        lastChatPhaseKey = 'prose';
        lastChatPaintMs = now;
        this.updateChatMessagesView();
      }
    };

    try {
      await streamGenerateTrace(
        {
          prompt: effectivePrompt,
          max_new_tokens: effMaxTokens,
          temperature: this.temperature,
          top_k: this.topK,
          top_p: this.topP,
          min_p: this.minP,
          repetition_penalty: this.repPenalty,
          system_prompt: effSystemPrompt,
          rag_context: this.ragContextText.trim() || null,
          images: attachedImg ? [attachedImg] : [],
          fault: activeFault,
          history: historyPayload,
          compact_trace: genOriginMode === 'code',
        },
        {
          onInit: (evt) => {
            if (abortCtrl.signal.aborted) return;
            this.trace = {
              prompt: evt.prompt,
              answer: '',
              tokenization: evt.tokenization,
              vision_init: evt.vision_init ?? null,
              generated_token_ids: [],
              generated_tokens: [],
              steps: [],
              fault: evt.fault,
              healthy_comparison: null,
              model_params: evt.model_params,
            };
            if (evt.vision_init) {
              this.activeVisionInfo = evt.vision_init;
              this.scene.setVisionImage(evt.vision_init);
              this.genStageLabel = evt.vision_init.supports_vision
                ? `ViT-кодирование (${evt.vision_init.vision_tokens_count} ток.) и prefill`
                : 'Обработка промпта в слоях (Prefill)';
            }
            this.scene.renderLiveTokenPreview(evt.tokenization, false);
            this.renderBottomDock();
          },
          onDelta: (evt) => {
            if (abortCtrl.signal.aborted || !this.trace) return;
            if (!evt.is_eos) {
              this.trace.generated_token_ids.push(evt.token_id);
              this.trace.generated_tokens.push(evt.token_display);
            }
            if (this.genFirstTokenMs === 0) {
              this.genFirstTokenMs = performance.now();
              this.genStageLabel = genOriginMode === 'code' ? 'Генерация кода' : 'Генерация';
            }
            this.genTokenCount = this.trace.generated_tokens.length;
            liveRawAnswer += evt.delta;
            this.trace.answer = liveRawAnswer;
            liveTurn.fullAnswer = liveRawAnswer;
            if (genOriginMode === 'code') {
              handleLiveCodeRouting(liveRawAnswer);
            } else {
              this.updateChatMessagesView();
            }
          },
          onStep: (evt) => {
            if (abortCtrl.signal.aborted || !this.trace) return;
            this.trace.steps.push(evt.step);
            if (!evt.is_eos) {
              this.trace.generated_token_ids.push(evt.token_id);
              this.trace.generated_tokens.push(evt.token_display);
            }
            if (this.genFirstTokenMs === 0) {
              this.genFirstTokenMs = performance.now();
              this.genStageLabel = genOriginMode === 'code' ? 'Генерация кода' : 'Генерация';
            }
            this.genTokenCount = this.trace.generated_tokens.length;
            liveRawAnswer = evt.answer;
            this.trace.answer = evt.answer;
            liveTurn.tokens = [...this.trace.generated_tokens];
            liveTurn.fullAnswer = evt.answer;

            if (genOriginMode === 'code') {
              handleLiveCodeRouting(evt.answer);
              return;
            }

            if (this.followLiveStream && !this.slowMotion) {
              this.currentStepIdx = this.trace.steps.length - 1;
              this.currentStageIdx = evt.step.micro_stages.length - 1;
              this.subPhase = 0.85;
              this.isPlaying = false;
              try {
                this.syncSceneToPlayback();
              } catch (sceneErr) {
                console.error('3D scene sync error on step:', sceneErr);
              }
              this.renderBottomDock();
              this.renderInspector();
              this.updateChatMessagesView();
            } else {
              this.updateChatMessagesView();
              this.renderBottomDock();
            }
          },
          onDone: (evt) => {
            if (abortCtrl.signal.aborted || !this.trace) return;
            const totalElapsed = Math.max(0.05, (performance.now() - this.genStartMs) / 1000);
            const tokCnt = evt.generated_tokens?.length ?? this.trace.generated_tokens.length;
            const genSpan =
              this.genFirstTokenMs > 0
                ? Math.max(0.05, (performance.now() - this.genFirstTokenMs) / 1000)
                : totalElapsed;
            const wasTruncated = evt.finish_reason === 'length';
            this.stopGenTimer();
            this.trace.answer = evt.answer;
            this.trace.healthy_comparison = evt.healthy_comparison;
            liveTurn.fullAnswer = evt.answer;
            liveTurn.healthyAnswer = evt.healthy_comparison?.healthy_answer ?? null;
            liveTurn.isStreaming = false;
            liveTurn.elapsedSec = Number(totalElapsed.toFixed(1));
            liveTurn.tokenCount = tokCnt;
            liveTurn.tokPerSec = tokCnt > 0 ? Number((tokCnt / genSpan).toFixed(1)) : 0;
            liveTurn.truncated = wasTruncated;
            this.isGenerating = false;
            this.genAbortCtrl = null;
            this.scene.setGeneratingState(false);
            if (this.trace.steps.length > 0) {
              this.currentStepIdx = this.trace.steps.length - 1;
              this.currentStageIdx = Math.max(
                0,
                (this.trace.steps[this.currentStepIdx]?.micro_stages?.length ?? 1) - 1,
              );
              try {
                this.syncSceneToPlayback();
              } catch (sceneErr) {
                console.error('3D scene sync error on done:', sceneErr);
              }
            } else {
              this.currentStepIdx = 0;
              this.currentStageIdx = 0;
            }
            const lastMem = this.trace.steps.at(-1)?.memory;
            if (!lastMem || lastMem.turns_count === 0) {
              this.scene.renderStaticMemoryStack(
                this.chatHistory.filter((t) => !t.isStreaming && t.fullAnswer),
                this.memoryEnabled,
              );
            }
            this.renderLeftPanel();
            this.renderBottomDock();
            this.renderInspector();
            if (genOriginMode === 'code' || this.autoApplyNextCodeReply) {
              this.autoApplyNextCodeReply = false;
              if (turnAgentRole === 'reviewer') {
                void this.handleReviewerReply(evt.answer, activeCodeRuntime, liveTurn, effectivePrompt);
              } else {
                void this.handleCodeReplyAndAutoTest(
                  evt.answer,
                  activeCodeRuntime,
                  isAutoFixTurn,
                  liveTurn,
                  liveTabPromise,
                  effectivePrompt,
                  wasTruncated,
                );
              }
            }
          },
        },
        abortCtrl.signal,
      );
    } catch (err: any) {
      if (err?.name === 'AbortError' || abortCtrl.signal.aborted) return;
      console.error('Stream generation error:', err);
      this.stopGenTimer();
      liveTurn.isStreaming = false;
      liveTurn.elapsedSec = Number(Math.max(0.1, (performance.now() - this.genStartMs) / 1000).toFixed(1));
      liveTurn.errorMessage = `Ошибка: ${String(err?.message || err)}`;
      this.isGenerating = false;
      this.genAbortCtrl = null;
      if (this.codeStudio?.isEditorStreaming()) {
        void this.codeStudio.abortLiveCodeStream();
      }
      this.scene.setGeneratingState(false);
      this.renderLeftPanel();
      this.renderBottomDock();
    }
  }

  private syncSceneToPlayback(): void {
    if (!this.trace || this.trace.steps.length === 0) return;
    this.livePreviewSampling = null;
    const step = this.trace.steps[this.currentStepIdx];
    const effFault: FaultMode = this.mode === 'faults' ? this.fault.mode : 'none';
    const disabledPrior = !this.memoryEnabled
      ? this.chatHistory.slice(0, -1).filter((t) => !t.isStreaming && t.fullAnswer)
      : undefined;
    this.scene.renderInferenceStep(
      step,
      this.currentStageIdx,
      effFault,
      disabledPrior,
      this.ragContextText,
    );
    this.scene.update3DAnswerReadout({
      tokens: this.trace.generated_tokens,
      activeStepIdx: this.currentStepIdx,
      fullAnswer: this.trace.answer,
      partialAnswer: step.partial_answer,
      isFault: effFault !== 'none',
      healthyAnswer: this.trace.healthy_comparison?.healthy_answer ?? null,
      visible: this.mode !== 'training',
      isStreaming: this.isGenerating,
    });
    this.updateChatMessagesView();

    if (!this.userPinnedInspector) {
      const st = step.micro_stages[this.currentStageIdx];
      if (st.kind === 'embed') {
        this.inspected = { kind: 'embedding', label: st.title };
      } else if (st.kind === 'attention') {
        this.inspected = { kind: 'attention', layerIdx: st.layer_idx, label: st.title };
      } else if (st.kind === 'router') {
        this.inspected = { kind: 'router', layerIdx: st.layer_idx, label: st.title };
      } else if (st.kind === 'moe') {
        this.inspected = { kind: 'expert', layerIdx: st.layer_idx, label: st.title };
      } else {
        this.inspected = { kind: 'sampling', label: st.title };
      }
    }
  }

  private startContinuousPlaybackLoop(): void {
    if (this.rafTickerId !== null) cancelAnimationFrame(this.rafTickerId);
    this.lastTickTime = performance.now();

    const loop = (now: number) => {
      this.rafTickerId = requestAnimationFrame(loop);
      const dt = Math.min(0.1, (now - this.lastTickTime) / 1000);
      this.lastTickTime = now;

      if (!this.isPlaying || this.mode === 'training' || !this.trace || this.trace.steps.length === 0) {
        return;
      }

      const step = this.trace.steps[this.currentStepIdx];
      const stageDurationSec = this.slowMotion ? 2.85 : 0.42 / this.playSpeed;
      this.subPhase += dt / stageDurationSec;

      if (this.subPhase >= 1.0) {
        this.subPhase = 0.0;
        if (this.currentStageIdx < step.micro_stages.length - 1) {
          this.currentStageIdx++;
        } else if (this.currentStepIdx < this.trace.steps.length - 1) {
          this.currentStepIdx++;
          this.currentStageIdx = 0;
        } else {
          this.subPhase = 1.0;
          this.isPlaying = false;
        }
        this.syncSceneToPlayback();
        this.renderBottomDock();
        this.renderInspector();
      } else if (this.slowMotion) {
        const curStage = this.trace.steps[this.currentStepIdx].micro_stages[this.currentStageIdx];
        const desc = getSlowMoSubDescription(curStage, this.subPhase);
        this.scene.updateSlowMoSubPhase(this.subPhase, desc);
        const detailEl = document.getElementById('slowmo-live-desc');
        if (detailEl) detailEl.textContent = desc;
      }
    };

    this.rafTickerId = requestAnimationFrame(loop);
  }

  private renderTopBar(): void {
    const isB = this.info.params.total >= 1e9;
    const totalStr = isB
      ? `${(this.info.params.total / 1e9).toFixed(1)}B`
      : `${(this.info.params.total / 1e6).toFixed(1)}M`;
    const activeStr = isB
      ? `${(this.info.params.active_per_token / 1e9).toFixed(1)}B`
      : `${(this.info.params.active_per_token / 1e6).toFixed(1)}M`;
    const nL = this.info.model_config.n_layers;
    const cfgAny = this.info.model_config as unknown as Record<string, number | undefined>;
    const nRawExp = cfgAny.n_raw_experts ?? this.info.model_config.n_experts;
    const nRawLayers = cfgAny.n_raw_layers ?? this.info.model_config.n_layers;
    const isUnloaded = this.info.active_profile === 'unloaded' || Boolean(this.info.model_config.unloaded);
    const isNativeLoaded =
      !isUnloaded &&
      (this.info.active_profile === 'qwen_moe' ||
        this.info.active_profile === 'inkling2' ||
        this.info.active_profile === 'universal_hf' ||
        this.info.active_profile === 'gguf');
    const isInkling = !isUnloaded && (this.info.active_profile === 'inkling2' || this.info.model_config.is_looped);
    const isGguf = !isUnloaded && (this.info.active_profile === 'gguf' || Boolean(this.info.model_config.is_gguf));
    const isUniversal = !isUnloaded && this.info.active_profile === 'universal_hf';
    const isQwen3 = !isUnloaded && !isInkling && !isUniversal && !isGguf && nRawExp >= 100;
    const shortModelTitle = this.info.model_config.model_name
      .replace(/^DK NEURO ·\s*/i, '')
      .replace(/\s*\([^)]*\)\s*$/, '')
      .slice(0, 24);
    const profTag = isUnloaded
      ? 'НЕТ МОДЕЛИ'
      : isInkling
        ? 'INKLING-2 · LOOP 3×12'
        : isGguf
          ? `GGUF · ${shortModelTitle.toUpperCase()}`
          : isUniversal
            ? shortModelTitle.toUpperCase()
            : this.info.active_profile === 'qwen_moe'
              ? isQwen3
                ? 'QWEN3-MoE'
                : 'QWEN1.5-MoE'
              : this.info.active_profile === 'ultra'
                ? 'ULTRA'
                : this.info.active_profile === 'demo'
                  ? 'ДЕМО · 0 МБ (БЕЗ ВЕСОВ)'
                  : 'BASE';

    const qStat = this.info.qwen_status;
    const inkStat = this.info.inkling_status;
    const activeDls = this.libraryCache?.active_downloads ?? [];
    const dlAggBytesTotal = activeDls.reduce((s, j) => s + Math.max(0, j.bytes_total || 0), 0);
    const dlAggBytesDone = activeDls.reduce((s, j) => s + Math.max(0, j.bytes_done || 0), 0);
    const dlAggPct =
      dlAggBytesTotal > 0
        ? Math.min(99, Math.round((100 * dlAggBytesDone) / dlAggBytesTotal))
        : activeDls.length > 0
          ? Math.round(activeDls.reduce((s, j) => s + j.pct, 0) / activeDls.length)
          : 0;
    const dlAggSpeed = activeDls.reduce((s, j) => s + (j.speed_mbps || 0), 0);
    const modelsBtnLabel =
      activeDls.length > 1
        ? `Модели · ${activeDls.length}↓ ${dlAggPct}% · ${dlAggSpeed.toFixed(1)} МБ/с`
        : activeDls.length === 1
          ? `Модели · ${dlAggPct}% · ${dlAggSpeed.toFixed(1)} МБ/с`
          : 'Модели';
    let modelBtnLabel = '+ Загрузить (.pt)';
    let modelBtnOn = false;
    if (this.isSwitchingModel) {
      modelBtnLabel = '⟳ GPU...';
      modelBtnOn = true;
    } else if (isUnloaded) {
      modelBtnLabel = '○ Нет модели ▾';
      modelBtnOn = false;
    } else if (isInkling) {
      modelBtnLabel = `⟳ Inkling-2-Mini (3×12) ▾`;
      modelBtnOn = true;
    } else if (isGguf) {
      modelBtnLabel = `⚡ ${shortModelTitle} ▾`;
      modelBtnOn = true;
    } else if (isUniversal) {
      modelBtnLabel = `● ${shortModelTitle} ▾`;
      modelBtnOn = true;
    } else if (qStat?.downloading) {
      modelBtnLabel = `↓ Qwen3-30B ${qStat.gb_done.toFixed(1)}/${qStat.gb_total.toFixed(1)} ГБ`;
    } else if (this.info.active_profile === 'qwen_moe') {
      const dlBadge = inkStat?.downloading ? ` · ↓Ink ${inkStat.pct}%` : '';
      modelBtnLabel = `● Qwen3-30B-A3B${dlBadge} ▾`;
      modelBtnOn = true;
    } else if (this.info.active_profile === 'ultra') {
      modelBtnLabel = '● ULTRA 28M (6L)';
      modelBtnOn = true;
    }

    const rtMode = runtimeManager.getMode();
    const rtBadge = runtimeManager.getModeBadgeText();
    if (rtMode === 'demo') {
      modelBtnLabel = '🎬 Демо (0 МБ) ▾';
      modelBtnOn = false;
    } else if (rtMode === 'browser_gguf') {
      modelBtnLabel = `📂 ${this.info.model_config.model_name.slice(0, 20)} ▾`;
      modelBtnOn = true;
    } else if (rtMode === 'openai_compat') {
      modelBtnLabel = `⚡ ${this.info.model_config.model_name.slice(0, 22)} ▾`;
      modelBtnOn = true;
    }

    const ejectIconSvg = `<svg class="eject-ico" viewBox="0 0 12 12" width="10" height="10" aria-hidden="true"><path d="M6 2L11 7.2H1L6 2ZM1 9H11V10.5H1V9Z" fill="currentColor"/></svg>`;

    const installedLibModels = (this.libraryCache?.models ?? []).filter((m) => m.installed);
    const dynamicModelItemsHtml =
      installedLibModels.length > 0
        ? installedLibModels
            .map((m) => {
              const tagColor = m.arch_family.includes('Loop')
                ? '#f0abfc'
                : m.engine_type === 'gguf' || m.arch_family.includes('GGUF')
                  ? '#fcd34d'
                  : m.arch_family.includes('MoE')
                    ? '#6ee7b7'
                    : '#7dd3fc';
              const subBits = [
                m.params_total_b ? `${m.params_total_b}B` : '',
                m.layers ? `${m.layers}L` : '',
                m.n_experts ? `${m.n_experts}E Top-${m.top_k_experts}` : m.arch_family,
                m.disk_gb ? `${m.disk_gb.toFixed(1)} ГБ` : '',
              ]
                .filter(Boolean)
                .join(' · ');
              return `
                <div class="model-opt-item ${m.active ? 'active' : ''}" data-switch-model="${this.escapeAttr(m.id)}" data-switch-name="${this.escapeAttr(m.name)}">
                  <div class="model-opt-top">
                    <span>${m.active ? (m.arch_family.includes('Loop') ? '⟳ ' : '● ') : ''}${this.escapeHtml(m.name)}</span>
                    <span class="model-opt-tag" style="color:${tagColor};">${this.escapeHtml(m.arch_family)}</span>
                  </div>
                  <div class="model-opt-sub">${this.escapeHtml(subBits)}</div>
                </div>
              `;
            })
            .join('')
        : `
          <div class="model-opt-item ${!isInkling ? 'active' : ''}" data-switch-model="qwen3-30b-a3b" data-switch-name="Qwen3-30B-A3B">
            <div class="model-opt-top">
              <span>${!isInkling ? '● ' : ''}Qwen3-30B-A3B</span>
              <span class="model-opt-tag" style="color:#6ee7b7;">48 линейных</span>
            </div>
            <div class="model-opt-sub">30.5B весов · 3.3B акт. · 128 экспертов · 32Q→4KV</div>
          </div>
          <div class="model-opt-item ${isInkling ? 'active' : ''} ${!inkStat?.ready ? 'disabled' : ''}" data-switch-model="inkling-2-mini" data-switch-name="Inkling-2-Mini">
            <div class="model-opt-top">
              <span>${isInkling ? '⟳ ' : ''}Inkling-2-Mini</span>
              <span class="model-opt-tag" style="color:${inkStat?.ready ? '#f0abfc' : '#fbbf24'};">${inkStat?.ready ? '6 + 3×12 + 6' : 'Не скачана'}</span>
            </div>
            <div class="model-opt-sub">26.4B весов (3.4B→5.4B выч.) · Looped Core + MessageGate · 1M</div>
          </div>
        `;

    const modelMenuHtml = this.showModelMenu
      ? `
        <div class="vis-menu-popover model-menu-popover" id="model-menu-popover">
          <div class="vis-menu-header">
            <span>Установленные ядра (${installedLibModels.length || 2})</span>
            <span>${this.info.device.toUpperCase()}</span>
          </div>
          <div class="model-menu-scroll">
            ${dynamicModelItemsHtml}
          </div>
          ${
            isNativeLoaded
              ? `
                <button class="model-menu-eject-btn" id="btn-eject-from-menu" ${this.isSwitchingModel ? 'disabled' : ''}>
                  ${ejectIconSvg} Выгрузить текущую модель (Eject)
                </button>
              `
              : ''
          }
          <button class="model-menu-lib-btn" id="btn-open-library-from-menu">
            Библиотека моделей (HF / GitHub)...
          </button>
        </div>
      `
      : '';

    const effCompStr = this.info.params.effective_compute_per_token
      ? `→${(this.info.params.effective_compute_per_token / 1e9).toFixed(1)}B выч.`
      : '';
    const layerStr = isInkling
      ? `24 физ. → 48 лог. (3×12)`
      : nRawLayers > nL
        ? `${nRawLayers} слоёв (${nL} блоков)`
        : `${nL} блоков`;

    const baseVisItems: Array<{ key: keyof SceneVisibilityConfig; label: string; color: string }> = [
      { key: 'promptAnswer', label: 'Промпт и Ответ в 3D', color: '#fde047' },
      { key: 'tokens', label: 'Дорожка BPE-токенов', color: '#38bdf8' },
      { key: 'memory', label: 'Память KV-Cache и лучи', color: '#10b981' },
      { key: 'shelves', label: 'Стеклянные полки слоёв', color: '#94a3b8' },
      { key: 'attention', label: 'Головы Self-Attention', color: '#22d3ee' },
      { key: 'residual', label: 'Остаточный поток и рентген', color: '#f59e0b' },
      { key: 'moe', label: 'Роутеры MoE и Эксперты', color: '#fb923c' },
      { key: 'summit', label: 'LM Head и пики Softmax', color: '#f43f5e' },
      { key: 'particles', label: 'Потоки частиц GPU', color: '#a78bfa' },
      { key: 'labels', label: 'Подписи узлов 3D', color: '#e2e8f0' },
    ];
    const advVisItems: Array<{ key: keyof SceneVisibilityConfig; label: string; color: string }> = [
      { key: 'loopCore', label: 'Цикл Looped Core (Pass 1→2→3)', color: '#e879f9' },
      { key: 'rope', label: 'RoPE · фазы позиций (θ=10⁷)', color: '#7dd3fc' },
      { key: 'gqa', label: 'GQA (KV-группы) и QK-Norm', color: '#2dd4bf' },
      { key: 'attnMatrix', label: 'Causal Mask и Attention Sinks', color: '#fbbf24' },
      { key: 'expertAtlas', label: 'Атлас 128 экспертов и SwiGLU', color: '#fb923c' },
      { key: 'samplingPlane', label: 'Плоскость среза Top-P / Min-P', color: '#fb7185' },
      { key: 'rag', label: 'Колонна RAG и заземление', color: '#c084fc' },
      { key: 'attribution', label: 'Вклад Δh (Attention ⇄ MoE)', color: '#38bdf8' },
      { key: 'agents', label: 'Агенты (Кодер+Ревьюер) и Инструменты', color: '#34d399' },
    ];
    const allVisItems = [...baseVisItems, ...advVisItems];
    const enabledCount = allVisItems.filter((it) => this.visConfig[it.key]).length;
    const renderToggleRow = (it: { key: keyof SceneVisibilityConfig; label: string; color: string }) => {
      const on = this.visConfig[it.key];
      return `
        <div class="vis-toggle-item ${on ? '' : 'off'}" data-vkey="${it.key}">
          <span class="vis-toggle-left">
            <span class="vis-dot" style="background:${on ? it.color : '#334155'};box-shadow:${on ? `0 0 8px ${it.color}` : 'none'};"></span>
            <span>${it.label}</span>
          </span>
          <span class="vis-state-tag" style="color:${on ? '#6ee7b7' : '#64748b'};">${on ? 'ВКЛ' : 'ВЫКЛ'}</span>
        </div>
      `;
    };
    const visMenuHtml = this.showVisMenu
      ? `
        <div class="vis-menu-popover" id="vis-menu-popover">
          <div class="vis-menu-header">
            <span>Блоки 3D-визуализации</span>
            <span>${enabledCount}/${allVisItems.length}</span>
          </div>
          <div class="vis-presets-row">
            <button class="vis-preset-btn" data-vpreset="all">Все (19)</button>
            <button class="vis-preset-btn" data-vpreset="classic">Базовый (10)</button>
            <button class="vis-preset-btn" data-vpreset="attn_kv">Attention+KV+RAG</button>
            <button class="vis-preset-btn" data-vpreset="moe_only">MoE + Атлас 128</button>
            <button class="vis-preset-btn" data-vpreset="sampling">Сэмплинг</button>
            <button class="vis-preset-btn" data-vpreset="minimal">Чистая геометрия</button>
          </div>
          <div class="vis-scroll-body">
            <div class="vis-group-title">Базовая архитектура (${baseVisItems.filter((i) => this.visConfig[i.key]).length}/10)</div>
            <div class="vis-toggle-list">
              ${baseVisItems.map(renderToggleRow).join('')}
            </div>
            <div class="vis-group-title" style="margin-top:9px;color:#7dd3fc;">Продвинутые приёмы LLM и Агенты (${advVisItems.filter((i) => this.visConfig[i.key]).length}/9)</div>
            <div class="vis-toggle-list">
              ${advVisItems.map(renderToggleRow).join('')}
            </div>
          </div>
        </div>
      `
      : '';

    const brandMetaText = isUnloaded
      ? `${profTag} · GPU/RAM свободны — выберите модель`
      : `${profTag} · ${layerStr} · ${totalStr} (${activeStr}${effCompStr}) · V=${this.info.model_config.vocab_size}`;

    this.topBarEl.innerHTML = `
      <div class="brand">
        <span class="brand-title">DK NEURO</span>
        <span class="brand-meta">${brandMetaText}</span>
      </div>
      <nav class="mode-tabs">
        <button class="mode-tab ${this.mode === 'inference' ? 'active' : ''}" data-mode="inference">
          Инференс и Токены
        </button>
        <button class="mode-tab ${this.mode === 'code' ? 'active-code' : ''}" data-mode="code">
          Код · Песочница
        </button>
        <button class="mode-tab ${this.mode === 'faults' ? 'active-fault' : ''}" data-mode="faults">
          Лаборатория Поломок
        </button>
        <button class="mode-tab ${this.mode === 'training' ? 'active-train' : ''}" data-mode="training">
          Открытое Обучение
        </button>
      </nav>
      <div class="topbar-actions">
        <div class="vis-menu-wrap model-switcher-group">
          <button class="top-action-btn ${modelBtnOn ? 'ultra-on' : ''} ${isUnloaded ? 'model-unloaded' : ''}" id="btn-load-ultra" title="Быстрое переключение установленных моделей">
            ${modelBtnLabel}
          </button>
          ${
            isNativeLoaded
              ? `<button class="top-action-btn eject-btn" id="btn-eject-model" title="Выгрузить модель из памяти GPU/RAM (Eject)" ${this.isSwitchingModel ? 'disabled' : ''}>${ejectIconSvg} Eject</button>`
              : ''
          }
          ${modelMenuHtml}
        </div>
        <button
          class="top-action-btn ${rtMode === 'demo' ? 'connect-pulse' : ''}"
          id="btn-open-connect-hub"
          style="border-color:${rtBadge.color}55;color:${rtBadge.color};"
          title="${this.escapeAttr(rtBadge.full)} — открыть выбор локальных весов, VRAM-проверку и инструкцию для AI-агента"
        >
          ${rtMode === 'demo' ? '🔌 Подключить веса' : `🔌 ${this.escapeHtml(rtBadge.short)}`}
        </button>
        <button class="top-action-btn ${activeDls.length > 0 ? 'active' : ''}" id="btn-open-model-browser" title="${runtimeManager.hasFullBridge() ? 'Браузер и загрузчик моделей (Hugging Face + GitHub)' : 'Совместимость моделей, VRAM и инструкция для AI-агента'}">
          ${runtimeManager.hasFullBridge() ? modelsBtnLabel : '💻 VRAM / Модели'}
        </button>
        <button
          class="top-action-btn ${this.sceneCollapsed ? 'active' : ''}"
          id="btn-toggle-collapse-3d"
          ${!this.scene?.hasBuiltTower() ? 'disabled' : ''}
          title="${this.sceneCollapsed ? 'Развернуть все слои и потоки в 3D' : 'Свернуть слои до компактного вида «Промпт ⇄ Ответ»'}"
        >
          ${this.sceneCollapsed ? '⊞ Развернуть' : '⊟ Свернуть'}
        </button>
        <div class="vis-menu-wrap">
          <button class="top-action-btn ${this.showVisMenu || enabledCount < allVisItems.length ? 'active' : ''}" id="btn-toggle-vismenu" title="Включить или отключить отдельные 3D-блоки">
            Слои 3D (${enabledCount}/${allVisItems.length})
          </button>
          ${visMenuHtml}
        </div>
        <button class="top-action-btn ${this.showXRayDrawer ? 'active' : ''}" id="btn-toggle-xray">
          Logit Lens
        </button>
        <button class="top-action-btn" id="btn-reset-cam">Камера</button>
        <button
          class="top-action-btn about-top-btn"
          id="btn-open-about"
          data-no-i18n="true"
          title="${tr('О программе, видео-презентация, лицензия MIT и соглашение', 'About, promo video, MIT license & terms')}"
        >
          ⓘ ${tr('О программе', 'About')}
        </button>
        <div class="lang-switch" data-no-i18n="true" role="group" aria-label="Interface language" title="${tr('Язык интерфейса (RU / EN)', 'Interface language (RU / EN)')}">
          <button type="button" class="lang-btn ${getLang() === 'ru' ? 'active' : ''}" data-set-lang="ru">RU</button>
          <button type="button" class="lang-btn ${getLang() === 'en' ? 'active' : ''}" data-set-lang="en">EN</button>
        </div>
      </div>
    `;

    this.topBarEl.querySelectorAll<HTMLButtonElement>('[data-mode]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const prevMode = this.mode;
        const nextMode = btn.dataset.mode as UIMode;
        if (nextMode === this.mode) return;
        this.mode = nextMode;
        this.applyInspectorLayout();
        if (this.mode === 'code') {
          this.codeStudio.ensureInitialized(runtimeManager.hasFullBridge() ? 'python' : 'web');
          this.scene.update3DAnswerReadout({
            tokens: [],
            activeStepIdx: 0,
            fullAnswer: '',
            isFault: false,
            visible: false,
          });
        } else if (this.mode === 'faults' && this.fault.mode === 'none') {
          this.fault.mode = 'false_refusal';
        }
        if (this.mode === 'training') {
          this.scene.ensureExpandedForTraining();
          this.inspected = { kind: 'training', label: 'Открытое обучение (Forward + Backprop)' };
          this.scene.update3DAnswerReadout({
            tokens: [],
            activeStepIdx: 0,
            fullAnswer: '',
            isFault: false,
            visible: false,
          });
        }
        this.renderTopBar();
        this.renderLeftPanel();
        this.renderBottomDock();
        this.renderInspector();

        // Pure seamless view sync when switching between Visualizer and Code Studio (NEVER abort or restart generation!)
        if (this.mode === 'inference' || this.mode === 'faults') {
          if (this.trace && this.trace.steps.length > 0) {
            try {
              this.syncSceneToPlayback();
            } catch (sceneErr) {
              console.error('Scene sync on tab switch:', sceneErr);
            }
          }
          if (this.mode === 'inference' && this.agentTimeline.length > 0) {
            this.syncAgentScene({ visible: true }, true);
          }
        }
        // Only re-run automatically when toggling Fault Lab on/off while idle (never mid-generation, never for code<->inference!)
        const faultToggleChanged =
          !this.isGenerating &&
          Boolean(this.lastSubmittedPrompt) &&
          ((prevMode !== 'faults' && this.mode === 'faults') ||
            (prevMode === 'faults' && this.mode === 'inference' && this.fault.mode !== 'none'));
        if (faultToggleChanged) {
          await this.runPrompt(this.lastSubmittedPrompt, true);
        }
      });
    });

    document.getElementById('btn-load-ultra')?.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!runtimeManager.hasFullBridge()) {
        this.openConnectHub(runtimeManager.getMode() === 'openai_compat' ? 'local' : 'browser');
        return;
      }
      if (
        this.info.active_profile === 'qwen_moe' ||
        this.info.active_profile === 'inkling2' ||
        this.info.active_profile === 'universal_hf' ||
        this.info.active_profile === 'gguf' ||
        this.info.active_profile === 'unloaded'
      ) {
        this.showModelMenu = !this.showModelMenu;
        this.showVisMenu = false;
        this.renderTopBar();
        if (this.showModelMenu) {
          this.modelBrowser?.refreshLibrary(true);
        }
        return;
      }
      const res = await postLoadUltraCheckpoint();
      if (res.status !== 'missing') {
        this.info = await fetchModelInfo();
        this.statusNotice =
          this.info.active_profile === 'qwen_moe'
            ? 'Ядро Qwen1.5-MoE-A2.7B (14.3B, 60 экспертов) подключено!'
            : 'Чекпоинт DK NEURO Ultra (28M) подключён!';
        this.renderTopBar();
        await this.runPrompt(this.promptText);
        return;
      }
      // Open file picker to load/replace any .pt checkpoint bundle directly from Mac!
      const picker = document.createElement('input');
      picker.type = 'file';
      picker.accept = '.pt';
      picker.onchange = async () => {
        const file = picker.files?.[0];
        if (!file) return;
        this.statusNotice = `Загрузка ${file.name}...`;
        this.renderLeftPanel();
        const buf = await file.arrayBuffer();
        const upRes = await fetch(runtimeManager.resolveApiUrl('/api/model/upload_ultra'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: buf,
        });
        if (upRes.ok) {
          this.info = await fetchModelInfo();
          this.statusNotice = 'Чекпоинт DK NEURO Ultra (28M) подключён!';
          this.renderTopBar();
          await this.runPrompt(this.promptText);
        }
      };
      picker.click();
    });

    document.getElementById('btn-eject-model')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.unloadActiveModel();
    });

    document.getElementById('btn-eject-from-menu')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.unloadActiveModel();
    });

    document.getElementById('btn-open-connect-hub')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.openConnectHub();
    });

    document.getElementById('btn-open-about')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.showModelMenu = false;
      this.showVisMenu = false;
      this.openAboutModal('features');
    });

    this.topBarEl.querySelectorAll<HTMLButtonElement>('[data-set-lang]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const next = btn.dataset.setLang;
        if (next === 'ru' || next === 'en') setLang(next);
      });
    });

    document.getElementById('btn-open-model-browser')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.showModelMenu = false;
      this.showVisMenu = false;
      if (!runtimeManager.hasFullBridge()) {
        this.openConnectHub('hardware');
        return;
      }
      this.modelBrowser.open('catalog');
    });

    document.getElementById('btn-open-library-from-menu')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.showModelMenu = false;
      this.renderTopBar();
      this.modelBrowser.open('catalog');
    });

    document.getElementById('model-menu-popover')?.addEventListener('click', (e) => {
      e.stopPropagation();
    });
    this.topBarEl.querySelectorAll<HTMLElement>('[data-switch-model]').forEach((el) => {
      el.addEventListener('click', () => {
        const tgt = el.dataset.switchModel || '';
        const nm = el.dataset.switchName || tgt;
        if (!tgt) return;
        this.switchModelTo(tgt, nm);
      });
    });

    document.getElementById('btn-toggle-collapse-3d')?.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!this.scene.hasBuiltTower()) return;
      this.scene.setCollapsedMode(!this.scene.getCollapsedMode(), true);
    });

    document.getElementById('btn-toggle-vismenu')?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.showVisMenu = !this.showVisMenu;
      this.showModelMenu = false;
      this.renderTopBar();
    });

    const applyVisChange = () => {
      this.scene.setVisibilityConfig(this.visConfig);
      if (this.trace && this.trace.steps.length > 0) {
        this.syncSceneToPlayback();
      }
      this.renderTopBar();
    };

    document.getElementById('vis-menu-popover')?.addEventListener('click', (e) => {
      e.stopPropagation();
    });

    this.topBarEl.querySelectorAll<HTMLElement>('[data-vkey]').forEach((el) => {
      el.addEventListener('click', () => {
        const k = el.dataset.vkey as keyof SceneVisibilityConfig;
        this.visConfig[k] = !this.visConfig[k];
        applyVisChange();
      });
    });

    this.topBarEl.querySelectorAll<HTMLButtonElement>('[data-vpreset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.vpreset;
        if (p === 'all') {
          this.visConfig = {
            promptAnswer: true,
            tokens: true,
            memory: true,
            shelves: true,
            attention: true,
            residual: true,
            moe: true,
            summit: true,
            particles: true,
            labels: true,
            rope: true,
            gqa: true,
            attnMatrix: true,
            expertAtlas: true,
            samplingPlane: true,
            rag: true,
            attribution: true,
            loopCore: true,
            agents: true,
          };
        } else if (p === 'classic') {
          this.visConfig = {
            promptAnswer: true,
            tokens: true,
            memory: true,
            shelves: true,
            attention: true,
            residual: true,
            moe: true,
            summit: true,
            particles: true,
            labels: true,
            rope: false,
            gqa: false,
            attnMatrix: false,
            expertAtlas: false,
            samplingPlane: false,
            rag: false,
            attribution: false,
            loopCore: false,
            agents: false,
          };
        } else if (p === 'attn_kv') {
          this.visConfig = {
            promptAnswer: true,
            tokens: true,
            memory: true,
            shelves: false,
            attention: true,
            residual: true,
            moe: false,
            summit: false,
            particles: true,
            labels: true,
            rope: true,
            gqa: true,
            attnMatrix: true,
            expertAtlas: false,
            samplingPlane: false,
            rag: true,
            attribution: true,
            loopCore: true,
            agents: true,
          };
        } else if (p === 'moe_only') {
          this.visConfig = {
            promptAnswer: true,
            tokens: false,
            memory: false,
            shelves: true,
            attention: false,
            residual: true,
            moe: true,
            summit: true,
            particles: true,
            labels: true,
            rope: false,
            gqa: false,
            attnMatrix: false,
            expertAtlas: true,
            samplingPlane: false,
            rag: false,
            attribution: true,
            loopCore: true,
            agents: false,
          };
        } else if (p === 'sampling') {
          this.visConfig = {
            promptAnswer: true,
            tokens: true,
            memory: false,
            shelves: false,
            attention: false,
            residual: true,
            moe: false,
            summit: true,
            particles: true,
            labels: true,
            rope: false,
            gqa: false,
            attnMatrix: false,
            expertAtlas: false,
            samplingPlane: true,
            rag: false,
            attribution: false,
            loopCore: false,
            agents: false,
          };
        } else if (p === 'minimal') {
          this.visConfig = {
            promptAnswer: true,
            tokens: true,
            memory: true,
            shelves: false,
            attention: true,
            residual: true,
            moe: true,
            summit: true,
            particles: true,
            labels: false,
            rope: true,
            gqa: false,
            attnMatrix: false,
            expertAtlas: true,
            samplingPlane: true,
            rag: true,
            attribution: false,
            loopCore: true,
            agents: true,
          };
        }
        applyVisChange();
      });
    });

    document.getElementById('btn-toggle-xray')?.addEventListener('click', () => {
      this.showXRayDrawer = !this.showXRayDrawer;
      this.renderTopBar();
      this.renderBottomDock();
    });

    document.getElementById('btn-reset-cam')?.addEventListener('click', () => {
      this.scene.resetCamera();
    });
  }

  private formatChatAnswerHtml(rawText: string): string {
    const parts: string[] = [];
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
    let lastIdx = 0;
    let m: RegExpExecArray | null;
    while ((m = fenceRe.exec(rawText)) !== null) {
      if (m.index > lastIdx) {
        parts.push(`<span>${this.escapeHtml(rawText.slice(lastIdx, m.index))}</span>`);
      }
      const lang = (m[1] || 'code').trim().toLowerCase();
      const body = m[2].replace(/\n$/, '');
      const hunks = this.extractPatchHunks(body);
      if (hunks.length > 0) {
        const pIdx = this.chatPatchBlocks.length;
        this.chatPatchBlocks.push(hunks);
        const diffHtml = hunks
          .map((h) => {
            const delL = h.search
              .split('\n')
              .map((l) => `<div class="chat-diff-del">- ${this.escapeHtml(l)}</div>`)
              .join('');
            const addL = h.replace
              .split('\n')
              .map((l) => `<div class="chat-diff-add">+ ${this.escapeHtml(l)}</div>`)
              .join('');
            return `<div class="chat-diff-hunk">${delL}${addL}</div>`;
          })
          .join('<div class="chat-diff-sep"></div>');
        parts.push(`
          <div class="chat-code-card is-patch">
            <div class="chat-code-head">
              <span class="chat-code-lang">PATCH · ${hunks.length} правк.</span>
              <div class="chat-code-btns">
                <button class="chat-code-btn run" data-apply-patch-idx="${pIdx}" title="Применить точечную правку в редактор">▶ Применить правку</button>
              </div>
            </div>
            <div class="chat-diff-body">${diffHtml}</div>
          </div>
        `);
      } else {
        const bIdx = this.chatCodeBlocks.length;
        this.chatCodeBlocks.push({ code: body, lang });
        parts.push(`
          <div class="chat-code-card">
            <div class="chat-code-head">
              <span class="chat-code-lang">${this.escapeHtml(lang || 'code')}</span>
              <div class="chat-code-btns">
                <button class="chat-code-btn run" data-run-code-idx="${bIdx}" title="Открыть и запустить в Кодинг-песочнице">▶ В песочницу</button>
                <button class="chat-code-btn" data-copy-code-idx="${bIdx}">Копировать</button>
              </div>
            </div>
            <pre class="chat-code-pre"><code>${this.escapeHtml(body)}</code></pre>
          </div>
        `);
      }
      lastIdx = m.index + m[0].length;
    }
    if (lastIdx < rawText.length) {
      parts.push(`<span>${this.escapeHtml(rawText.slice(lastIdx))}</span>`);
    }
    return parts.join('');
  }

  private bindChatCodeButtons(): void {
    const box = document.getElementById('ag-chat-messages');
    if (!box) return;
    box.querySelectorAll<HTMLElement>('[data-focus-file]').forEach((el) => {
      el.addEventListener('click', async () => {
        const p = el.dataset.focusFile || '';
        if (!p) return;
        this.mode = 'code';
        this.applyInspectorLayout();
        this.renderTopBar();
        this.renderLeftPanel();
        await this.codeStudio.focusFileTab(p);
      });
    });
    box.querySelectorAll<HTMLButtonElement>('[data-continue-file]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const fname = btn.dataset.continueFile || this.codeStudio.getActiveContext()?.filename || 'file';
        await this.codeStudio.focusFileTab(fname);
        const cur = this.codeStudio.getActiveContext();
        const tail = (cur?.code || '').split('\n').slice(-12).join('\n');
        const contPrompt =
          `Файл \`${fname}\` оборвался и не дописан до конца. Допиши недостающее окончание файла, вернув ТОЛЬКО \`\`\`patch где SEARCH — последние 3–5 строк текущего файла, а REPLACE — те же строки + полное завершение файла.\n\nПоследние строки файла:\n\`\`\`\n${tail}\n\`\`\``;
        void this.runPrompt(contPrompt, false, {
          displayPrompt: `↻ Допиши до конца файл ${fname}`,
        });
      });
    });
    box.querySelectorAll<HTMLButtonElement>('[data-apply-patch-idx]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const idx = parseInt(btn.dataset.applyPatchIdx || '-1', 10);
        const hunks = this.chatPatchBlocks[idx];
        if (!hunks) return;
        this.mode = 'code';
        this.applyInspectorLayout();
        this.renderTopBar();
        this.renderLeftPanel();
        await this.codeStudio.applySearchReplacePatches(hunks, true);
      });
    });
    box.querySelectorAll<HTMLButtonElement>('[data-run-code-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = parseInt(btn.dataset.runCodeIdx || '-1', 10);
        const rec = this.chatCodeBlocks[idx];
        if (rec) this.openCodeInSandbox(rec.code, rec.lang, true);
      });
    });
    box.querySelectorAll<HTMLButtonElement>('[data-copy-code-idx]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const idx = parseInt(btn.dataset.copyCodeIdx || '-1', 10);
        const rec = this.chatCodeBlocks[idx];
        if (rec) {
          await navigator.clipboard.writeText(rec.code).catch(() => {});
          btn.textContent = 'Скопировано';
          window.setTimeout(() => {
            btn.textContent = 'Копировать';
          }, 1200);
        }
      });
    });
  }

  private buildChatTurnsHtml(): string {
    this.chatCodeBlocks = [];
    this.chatPatchBlocks = [];
    const items = this.chatHistory.map((turn, idx) => {
      const isLatest = idx === this.chatHistory.length - 1 && !this.isTypingDraft;
      let botBody = '';
      if (turn.codeRuntime !== undefined) {
        // Coding Studio turns: NEVER dump giant raw code walls into the narrow left chat —
        // show clean human prose + compact clickable Editor File / Patch cards!
        const parsed = this.parseStreamingCodeResponse(turn.fullAnswer || '');
        const rtLabel =
          turn.codeRuntime === 'web'
            ? 'HTML / Three.js'
            : turn.codeRuntime === 'rust'
              ? 'Rust'
              : turn.codeRuntime === 'node'
                ? 'Node.js'
                : 'Python';
        if (turn.isStreaming) {
          const liveTxt = this.formatLiveGenTimerText();
          if (!turn.fullAnswer) {
            botBody = `
              <div class="ag-thinking-row">
                <span class="gen-spinner"></span>
                <span class="ag-thinking-text" id="ag-live-thinking-text">${this.escapeHtml(liveTxt)}</span>
              </div>
            `;
          } else if (turn.agentRole === 'reviewer' && /<verdict\b/i.test(turn.fullAnswer)) {
            const beforeVerdict = turn.fullAnswer.split(/<verdict\b/i)[0].trim();
            botBody = `
              ${beforeVerdict ? `<div class="chat-code-prose">${this.escapeHtml(beforeVerdict)}</div>` : ''}
              <div class="chat-tool-pill is-live" style="border-color:rgba(192,132,252,0.5);color:#e9d5ff;">
                <span class="gen-spinner sm"></span>
                <span>👁 Ревьюер формирует итоговый вердикт (APPROVE / REVISE)...</span>
              </div>
            `;
          } else if (parsed.isToolOnly) {
            const proseHtml = parsed.cleanProse
              ? `<div class="chat-code-prose">${this.escapeHtml(parsed.cleanProse)}</div>`
              : '';
            botBody = `
              ${proseHtml}
              <div class="chat-tool-pill is-live">
                <span class="gen-spinner sm"></span>
                <span>Выполняет инструмент IDE (чтение / поиск / инспекция превью)...</span>
              </div>
            `;
          } else if (parsed.hasFence) {
            const fname = turn.editorFilePath || (parsed.isPatch ? 'текущий файл' : 'новая вкладка...');
            const proseHtml = parsed.proseBefore
              ? `<div class="chat-code-prose">${this.escapeHtml(parsed.proseBefore)}</div>`
              : '';
            const afterHtml =
              parsed.isClosed && parsed.proseAfter
                ? `<div class="chat-code-prose">${this.escapeHtml(parsed.proseAfter)}</div>`
                : '';
            botBody = `
              ${proseHtml}
              <div class="chat-file-card is-live">
                <div class="chat-file-card-main">
                  <span class="gen-spinner sm"></span>
                  <div class="chat-file-meta">
                    <div class="chat-file-name">${parsed.isPatch ? 'Готовит точечную правку' : 'Пишет в редакторе'} · ${this.escapeHtml(fname)}</div>
                    <div class="chat-file-sub">${rtLabel} · <span id="ag-live-editor-lines">${parsed.lineCount} стр.</span></div>
                  </div>
                </div>
              </div>
              ${afterHtml}
            `;
          } else {
            botBody = `<span>${this.escapeHtml(parsed.cleanProse || turn.fullAnswer)}</span><span class="live-caret">▍</span>`;
          }
        } else {
          const hunks = this.extractPatchHunks(turn.fullAnswer || '');
          const proseBeforeHtml = parsed.proseBefore
            ? `<div class="chat-code-prose">${this.escapeHtml(parsed.proseBefore)}</div>`
            : '';
          const proseAfterHtml = parsed.proseAfter
            ? `<div class="chat-code-prose">${this.escapeHtml(parsed.proseAfter)}</div>`
            : '';
          const toolStepsHtml =
            turn.toolSteps && turn.toolSteps.length > 0
              ? `<div class="chat-tool-steps">${turn.toolSteps
                  .map(
                    (ts) => `
                      <div class="chat-tool-pill ${ts.ok === false ? 'err' : 'ok'}">
                        <span>${this.escapeHtml(ts.icon)}</span>
                        <span class="chat-tool-lbl">${this.escapeHtml(ts.label)}</span>
                        ${ts.detail ? `<span class="chat-tool-det">${this.escapeHtml(ts.detail)}</span>` : ''}
                      </div>
                      ${
                        ts.screenshot
                          ? `<div class="chat-tool-shot-wrap"><img src="${ts.screenshot}" class="chat-tool-shot" alt="Скриншот превью для Vision" /></div>`
                          : ''
                      }
                    `,
                  )
                  .join('')}</div>`
              : '';

          if (turn.agentRole === 'reviewer' && turn.reviewVerdict) {
            const v = turn.reviewVerdict;
            const isOk = v.status === 'APPROVE';
            botBody = `
              <div class="chat-verdict-card ${isOk ? 'approve' : 'revise'}">
                <div class="chat-verdict-head">
                  <span>${isOk ? '✓ APPROVE · Принято Ревьюером' : '⚠ REVISE · Передано Кодеру на доработку'}</span>
                </div>
                <div class="chat-verdict-body">${this.escapeHtml(v.body)}</div>
              </div>
              ${toolStepsHtml}
            `;
          } else if (hunks.length > 0) {
            const pIdx = this.chatPatchBlocks.length;
            this.chatPatchBlocks.push(hunks);
            const fname = turn.editorFilePath || 'файл';
            const diffHtml = hunks
              .map((h) => {
                const delL = h.search
                  .split('\n')
                  .map((l) => `<div class="chat-diff-del">- ${this.escapeHtml(l)}</div>`)
                  .join('');
                const addL = h.replace
                  .split('\n')
                  .map((l) => `<div class="chat-diff-add">+ ${this.escapeHtml(l)}</div>`)
                  .join('');
                return `<div class="chat-diff-hunk">${delL}${addL}</div>`;
              })
              .join('<div class="chat-diff-sep"></div>');
            botBody = `
              ${proseBeforeHtml}
              <div class="chat-code-card is-patch">
                <div class="chat-code-head">
                  <span class="chat-code-lang">✦ ${this.escapeHtml(fname)} · ${hunks.length} правк.</span>
                  <div class="chat-code-btns">
                    <button class="chat-code-btn run" data-apply-patch-idx="${pIdx}" title="Применить правку повторно">▶ Повторить</button>
                  </div>
                </div>
                <div class="chat-diff-body">${diffHtml}</div>
              </div>
              ${toolStepsHtml}
              ${proseAfterHtml}
            `;
          } else if (parsed.editBlocks.length > 0) {
            const fname = turn.editorFilePath || parsed.editBlocks[0].path || 'файл';
            botBody = `
              ${proseBeforeHtml}
              <div class="chat-file-card" data-focus-file="${this.escapeAttr(fname)}" title="Открыть ${this.escapeAttr(fname)}">
                <div class="chat-file-card-main">
                  <span class="chat-file-ico">✦</span>
                  <div class="chat-file-meta">
                    <div class="chat-file-name">${this.escapeHtml(fname)}</div>
                    <div class="chat-file-sub">${rtLabel} · точечная правка применена</div>
                  </div>
                  <span class="chat-file-open">Открыть ↗</span>
                </div>
              </div>
              ${toolStepsHtml}
              ${proseAfterHtml}
            `;
          } else if (parsed.hasFence || turn.editorFilePath) {
            const fname = turn.editorFilePath || 'файл';
            const linesCnt = turn.editorLines || parsed.lineCount;
            const truncBar = turn.truncated
              ? `<div class="chat-trunc-row"><span>⚠ Обрыв по лимиту токенов</span><button class="chat-code-btn run" data-continue-file="${this.escapeAttr(fname)}">↻ Дописать код</button></div>`
              : '';
            botBody = `
              ${proseBeforeHtml}
              <div class="chat-file-card" data-focus-file="${this.escapeAttr(fname)}" title="Открыть вкладку ${this.escapeAttr(fname)} в редакторе">
                <div class="chat-file-card-main">
                  <span class="chat-file-ico">📄</span>
                  <div class="chat-file-meta">
                    <div class="chat-file-name">${this.escapeHtml(fname)}</div>
                    <div class="chat-file-sub">${rtLabel} · ${linesCnt} стр. · записано в редактор</div>
                  </div>
                  <span class="chat-file-open">Открыть ↗</span>
                </div>
                ${truncBar}
              </div>
              ${toolStepsHtml}
              ${proseAfterHtml}
            `;
          } else if (toolStepsHtml) {
            botBody = `${parsed.cleanProse ? `<div class="chat-code-prose">${this.escapeHtml(parsed.cleanProse)}</div>` : ''}${toolStepsHtml}`;
          } else {
            botBody = this.formatChatAnswerHtml(parsed.cleanProse || turn.fullAnswer || '…');
          }
        }
      } else if (turn.isStreaming) {
        const liveTxt = this.formatLiveGenTimerText();
        if (!turn.fullAnswer) {
          botBody = `
            <div class="ag-thinking-row">
              <span class="gen-spinner"></span>
              <span class="ag-thinking-text" id="ag-live-thinking-text">${this.escapeHtml(liveTxt)}</span>
            </div>
          `;
        } else {
          botBody = `<span>${this.escapeHtml(turn.fullAnswer)}</span><span class="live-caret">▍</span>`;
        }
      } else if (
        this.mode !== 'code' &&
        isLatest &&
        this.trace?.steps[this.currentStepIdx]?.partial_answer !== undefined &&
        !turn.fullAnswer.includes('```')
      ) {
        const revealed = this.trace.steps[this.currentStepIdx].partial_answer || '';
        const pending = turn.fullAnswer.startsWith(revealed)
          ? turn.fullAnswer.slice(revealed.length)
          : '';
        botBody = `<span>${this.escapeHtml(revealed || '…')}</span>${
          pending ? `<span class="scene-answer-pending">${this.escapeHtml(pending)}</span>` : ''
        }`;
      } else {
        botBody = this.formatChatAnswerHtml(turn.fullAnswer || '…');
      }

      const imgThumbHtml = turn.imageDataUrl
        ? `<div class="ag-user-img-wrap"><img src="${turn.imageDataUrl}" class="ag-user-img-thumb" alt="Изображение" /></div>`
        : '';

      const roleMetaHtml = turn.isStreaming
        ? `<span class="ag-role-live"><span class="gen-spinner sm"></span><span id="ag-live-role-timer">${this.escapeHtml(this.formatLiveGenTimerText())}</span></span>`
        : turn.elapsedSec !== undefined
          ? `<span class="ag-role-done">✓ ${turn.tokenCount ?? 0} ток. · ${turn.elapsedSec.toFixed(1)} с${turn.tokPerSec ? ` · ${turn.tokPerSec} t/s` : ''}</span>`
          : '';

      const errHtml = turn.errorMessage
        ? `<div class="ag-turn-error">${this.escapeHtml(turn.errorMessage)}</div>`
        : '';

      const isSystemStep = Boolean(turn.isAutoFix || turn.isAgentStep);
      const userRoleLbl = turn.isAutoFix
        ? '🛠 Авто-тест / Песочница'
        : turn.isAgentStep
          ? `🔧 Инструмент IDE${turn.imageDataUrl ? ' · 👁 Vision' : ''}`
          : `Вы${turn.imageDataUrl ? ' · 🖼 Vision' : ''}`;

      const assistantBadge =
        turn.agentRole === 'reviewer'
          ? '<span style="color:#d8b4fe;">👁 РЕВЬЮЕР · QA</span>'
          : turn.codeRuntime !== undefined
            ? '<span style="color:#7dd3fc;">⚡ КОДЕР · DK NEURO</span>'
            : '<span>DK NEURO</span>';

      return `
        <div class="ag-turn ${isSystemStep ? 'is-autofix' : ''} ${turn.agentRole === 'reviewer' ? 'is-reviewer' : ''}">
          <div class="ag-role user ${isSystemStep ? 'autofix' : ''}"><span>${userRoleLbl}</span></div>
          <div class="ag-user-msg ${isSystemStep ? 'autofix' : ''}">${imgThumbHtml}${this.escapeHtml(turn.prompt)}</div>
          <div class="ag-role assistant ${turn.isFault ? 'fault' : ''} ${turn.agentRole === 'reviewer' ? 'reviewer' : ''}">
            ${assistantBadge}
            ${turn.faultName ? `<span>⚡ ${this.escapeHtml(turn.faultName)}</span>` : roleMetaHtml}
          </div>
          <div class="ag-bot-msg ${turn.isFault ? 'fault' : ''}">${botBody}</div>
          ${errHtml}
          ${
            turn.isFault && turn.healthyAnswer
              ? `<div style="font-size:11px;color:#6ee7b7;padding-left:8px;">Норма: ${this.escapeHtml(turn.healthyAnswer)}</div>`
              : ''
          }
        </div>
      `;
    });

    if (items.length === 0 && !this.isTypingDraft) {
      return `
        <div style="font-size:11.5px;line-height:1.55;color:#94a3b8;padding:6px 2px;">
          ${
            this.mode === 'code'
              ? 'Опишите программу на <strong style="color:#7dd3fc;">Python</strong>, <strong style="color:#6ee7b7;">HTML / Three.js</strong>, <strong style="color:#fcd34d;">Node.js</strong> или <strong style="color:#fb923c;">Rust</strong> — код автоматически откроется и запустится в изолированной песочнице справа.'
              : 'Напишите запрос или перетащите сюда картинку (<code>Cmd+V</code> / 🖼) — в 3D появится разбор на ViT-патчи, проектор и стек <strong style="color:#6ee7b7;">KV-Cache</strong>.'
          }
        </div>
      `;
    }

    if (this.isTypingDraft) {
      items.push(`
        <div class="ag-turn">
          <div class="ag-role user"><span>Вы (живой ввод BPE)</span></div>
          <div class="ag-user-msg">${this.escapeHtml(this.promptText)}<span style="color:var(--cold-blue);">▍</span></div>
        </div>
      `);
    }

    return items.join('');
  }

  private updateChatMessagesView(): void {
    const box = document.getElementById('ag-chat-messages');
    if (!box) return;
    box.innerHTML = this.buildChatTurnsHtml();
    this.bindChatCodeButtons();
    box.scrollTop = box.scrollHeight;
  }

  private renderLeftPanel(): void {
    if (this.mode === 'training') {
      this.renderTrainingLeftPanel();
      return;
    }

    const maxLayerIdx = Math.max(0, (this.info.model_config.n_layers || 4) - 1);
    let controlsHtml = '';

    if (this.mode === 'code') {
      const ctx = this.codeStudio?.getActiveContext();
      const rt: SandboxRuntime = ctx?.runtime ?? this.codeStudio?.getRuntime() ?? 'python';
      const rtMeta: Record<SandboxRuntime, { title: string; color: string; prompts: Array<[string, string]> }> = {
        python: {
          title: 'PYTHON 3',
          color: '#7dd3fc',
          prompts: [
            [
              'Фрактал Мандельброта',
              'Напиши Python-скрипт с numpy и matplotlib, который строит красивый фрактал Мандельброта в тёмной теме через plt.show() и проверяет через assert форму и значения массива.',
            ],
            [
              '3D-поверхность',
              'Построй 3D-график поверхности sin(r)/r в matplotlib в тёмной теме через plt.show() и добавь assert-проверку максимума в центре.',
            ],
            [
              'Сортировка + тесты',
              'Напиши алгоритм быстрой сортировки на Python с набором assert-тестов (включая пустой список, дубликаты, отрицательные числа) и замером времени.',
            ],
          ],
        },
        web: {
          title: 'HTML / THREE.JS',
          color: '#6ee7b7',
          prompts: [
            [
              'Солнечная система 3D',
              "Напиши интерактивную 3D-сцену солнечной системы на Three.js (HTML + ES module import from 'three' и OrbitControls) со светящимся солнцем и орбитами планет.",
            ],
            [
              'Галактика частиц',
              "Создай в Three.js спиральную галактику из 6000 светящихся частиц с OrbitControls, плавным вращением и градиентом цветов от ядра к краям.",
            ],
            [
              'Canvas физика',
              'Напиши на HTML5 Canvas интерактивную симуляцию упругих столкновений 25 неоновых шаров с гравитацией и добавлением шаров по клику.',
            ],
          ],
        },
        node: {
          title: 'NODE.JS',
          color: '#fcd34d',
          prompts: [
            [
              'Дейкстра + assert',
              'Напиши на Node.js алгоритм Дейкстры для взвешенного графа, выведи таблицу кратчайших маршрутов и проверь корректность через node:assert.',
            ],
            [
              'SVG-график (Node)',
              'Напиши Node.js скрипт, который генерирует красивую столбиковую диаграмму в файл preview.svg в тёмной теме и проверяет расчёты через node:assert.',
            ],
          ],
        },
        rust: {
          title: 'RUST (NATIVE)',
          color: '#fb923c',
          prompts: [
            [
              'Rust SVG-фрактал',
              'Напиши программу на Rust (только std), которая рисует фрактальное дерево в тёмной теме в файл preview.svg и содержит #[cfg(test)] с юнит-тестами.',
            ],
            [
              'Rust Raytracer (PPM)',
              'Напиши на Rust (только std) мини-рейтрейсер 3D-сферы с мягким освещением и тенью, сохраняющий рендер 400x300 в preview.ppm (P6), плюс #[test] для 3D-векторов.',
            ],
            [
              'Rust → HTML превью',
              'Напиши программу на Rust (только std), которая вычисляет 3000 точек аттрактора Лоренца и сохраняет интерактивную 2D-анимацию в preview.html, плюс #[test].',
            ],
          ],
        },
      };
      const curRt = rtMeta[rt] || rtMeta.python;
      controlsHtml = `
        <div class="hud-block">
          <div class="hud-label">
            <span>Язык · <strong style="color:${curRt.color};">${curRt.title}</strong></span>
            <span style="font-family:var(--font-mono);color:#94a3b8;">${ctx ? this.escapeHtml(ctx.filename) : 'sandbox'}</span>
          </div>
          <div style="font-size:10.5px;color:#94a3b8;line-height:1.4;margin-bottom:7px;">
            Модель пишет строго на <strong style="color:${curRt.color};">${curRt.title}</strong>, сама прогоняет код/тесты и исправляет ошибки${rt === 'rust' ? ' · превью: SVG / HTML / PPM' : ''}.
          </div>
          <label class="cs-ctx-toggle">
            <input type="checkbox" id="chk-attach-code-ctx" ${this.attachCodeContext ? 'checked' : ''} />
            <span>Передавать открытый файл в контекст LLM</span>
          </label>
          <div class="cs-quick-prompts">
            ${curRt.prompts
              .map(
                ([lbl, p]) =>
                  `<button class="vis-preset-btn" data-code-prompt="${this.escapeAttr(isEn() ? EN_CODE_PROMPTS[lbl] || p : p)}">${this.escapeHtml(lbl)}</button>`,
              )
              .join('')}
          </div>
        </div>
      `;
    } else if (this.mode === 'inference') {
      const hasRag = this.ragContextText.trim().length > 0;
      const hasCustomSys = this.systemPromptText.trim().length > 0;
      const defSys =
        this.info.model_config.default_system_prompt ||
        'You are a helpful, accurate assistant. Give a clear, complete answer in 2-4 concise sentences...';
      controlsHtml = `
        <div class="hud-block">
          <div class="hud-label">
            <span>Параметры выборки</span>
            <button class="text-btn" id="btn-inspect-bpe">BPE →</button>
          </div>
          ${this.statusNotice ? `<div style="margin-bottom:8px;font-size:11px;color:#fbbf24;">${this.escapeHtml(this.statusNotice)}</div>` : ''}
          <div class="sampling-presets-row">
            <button class="vis-preset-btn ${this.temperature <= 0.1 ? 'on' : ''}" data-spreset="facts">Факты 0.05</button>
            <button class="vis-preset-btn ${this.temperature >= 0.6 && this.temperature <= 0.9 ? 'on' : ''}" data-spreset="balance">Баланс 0.75</button>
            <button class="vis-preset-btn ${this.temperature >= 1.15 ? 'on' : ''}" data-spreset="creative">Креатив 1.3</button>
          </div>
          <div class="slider-row" data-slider-help="param_temperature">
            <span>Temperature <strong id="lbl-temp">${this.temperature.toFixed(2)}</strong></span>
            <input type="range" id="rng-temp" min="0.05" max="2.2" step="0.05" value="${this.temperature}" />
          </div>
          <div class="slider-row" data-slider-help="param_top_k">
            <span>Top-K <strong id="lbl-topk">${this.topK}</strong></span>
            <input type="range" id="rng-topk" min="1" max="32" step="1" value="${this.topK}" />
          </div>
          <div class="slider-row" data-slider-help="param_top_p">
            <span>Top-P <strong id="lbl-topp">${this.topP.toFixed(2)}</strong></span>
            <input type="range" id="rng-topp" min="0.10" max="1.00" step="0.05" value="${this.topP}" />
          </div>
          <div class="slider-row" data-slider-help="param_min_p">
            <span>Min-P <strong id="lbl-minp">${this.minP.toFixed(2)}</strong></span>
            <input type="range" id="rng-minp" min="0.00" max="0.40" step="0.02" value="${this.minP}" />
          </div>
          <div class="slider-row" data-slider-help="param_rep_penalty">
            <span>Rep. Penalty <strong id="lbl-rep">${this.repPenalty.toFixed(2)}</strong></span>
            <input type="range" id="rng-rep" min="1.00" max="1.60" step="0.05" value="${this.repPenalty}" />
          </div>
          <div class="slider-row" data-slider-help="param_max_tokens">
            <span>Макс. токенов <strong id="lbl-maxtok">${this.maxNewTokens}</strong></span>
            <input type="range" id="rng-maxtok" min="60" max="320" step="20" value="${this.maxNewTokens}" />
          </div>
          <div id="sampling-rerun-wrap" style="margin-top:7px;${this.samplingDirty && this.lastSubmittedPrompt ? '' : 'display:none;'}">
            <button class="btn-primary" id="btn-rerun-sampling" style="width:100%;font-size:11px;padding:5px 8px;">
              ↻ Перегенерировать ответ с новыми настройками
            </button>
          </div>
          <div style="font-size:10px;color:var(--text-dim);margin-top:6px;">
            Ползунки сразу меняют 3D-вершину · удержание = подсказка
          </div>
        </div>

        <div class="hud-block">
          <div class="hud-label" style="margin-bottom:${this.showRagDrawer ? '8px' : '0'};">
            <button class="text-btn" id="btn-toggle-rag-drawer" style="color:${hasRag ? '#d8b4fe' : '#cbd5e1'};font-size:10.5px;text-transform:uppercase;letter-spacing:0.08em;">
              ${this.showRagDrawer ? '▾' : '▸'} System Prompt и RAG ${hasRag ? '· ● RAG' : ''}
            </button>
            <button class="text-btn" id="btn-inspect-rag" style="font-size:10.5px;color:#c084fc;">RAG →</button>
          </div>
          ${
            this.showRagDrawer
              ? `
            <div class="rag-drawer-body">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <span style="font-size:10px;color:var(--text-dim);text-transform:uppercase;">System Prompt</span>
                ${hasCustomSys ? `<button class="text-btn" id="btn-reset-sys" style="font-size:10px;color:#fca5a5;">Сброс</button>` : ''}
              </div>
              <textarea
                class="rag-textarea"
                id="txt-sys-prompt"
                rows="2"
                placeholder="${this.escapeAttr(defSys)}"
              >${this.escapeHtml(this.systemPromptText)}</textarea>

              <div style="display:flex;justify-content:space-between;align-items:center;margin:8px 0 4px;">
                <span style="font-size:10px;color:#d8b4fe;text-transform:uppercase;">Внешний документ RAG</span>
                <div style="display:flex;gap:8px;">
                  <button class="text-btn" id="btn-sample-rag" style="font-size:10px;color:#fbbf24;">★ Тест-факт</button>
                  ${hasRag ? `<button class="text-btn" id="btn-clear-rag" style="font-size:10px;color:#fca5a5;">Очистить</button>` : ''}
                </div>
              </div>
              <textarea
                class="rag-textarea rag-doc"
                id="txt-rag-context"
                rows="3"
                placeholder="Вставьте факт или документ — справа в 3D появится колонна RAG с лучами заземления..."
              >${this.escapeHtml(this.ragContextText)}</textarea>
            </div>
          `
              : ''
          }
        </div>
      `;
    } else {
      const faultModes: FaultMode[] = [
        'false_refusal',
        'attention_blindness',
        'temp_chaos',
        'expert_ablation',
        'repetition_loop',
        'activation_noise',
        'none',
      ];
      const fMeta = this.info.knowledge.faults[this.fault.mode];
      const listHtml = faultModes
        .map((fm) => {
          const item = this.info.knowledge.faults[fm];
          return `
            <div class="fault-item ${this.fault.mode === fm ? 'selected' : ''}" data-fmode="${fm}">
              <span class="fault-dot" style="background:${item.badge_color};box-shadow:0 0 8px ${item.badge_color};"></span>
              <span>${this.escapeHtml(item.name)}</span>
            </div>
          `;
        })
        .join('');

      const showLayerCtrl = ['false_refusal', 'expert_ablation', 'activation_noise'].includes(
        this.fault.mode,
      );

      controlsHtml = `
        <div class="hud-block">
          <div class="hud-label"><span>Режимы сбоев и галлюцинаций</span></div>
          <div class="fault-list">${listHtml}</div>
          ${
            this.fault.mode !== 'none'
              ? `
            <div class="slider-row" style="margin-top:10px;">
              <span>Интенсивность <strong id="lbl-fint">${this.fault.intensity.toFixed(1)}×</strong></span>
              <input type="range" id="rng-fint" min="0.4" max="2.0" step="0.1" value="${this.fault.intensity}" />
            </div>
            ${
              showLayerCtrl
                ? `
              <div class="slider-row">
                <span>Точка сбоя <strong id="lbl-flayer">Слой ${this.fault.target_layer + 1}</strong></span>
                <input type="range" id="rng-flayer" min="0" max="${maxLayerIdx}" step="1" value="${Math.min(this.fault.target_layer, maxLayerIdx)}" />
              </div>
            `
                : ''
            }
          `
              : ''
          }
          <div class="insp-section">
            <div class="hud-label"><span>Причина поломки</span></div>
            <p class="insp-text">${this.escapeHtml(fMeta.why_simple)}</p>
          </div>
        </div>
      `;
    }

    const chatBadge =
      runtimeManager.getMode() === 'demo'
        ? 'ДЕМО · 0 МБ'
        : runtimeManager.getMode() === 'browser_gguf'
          ? 'WASM · .GGUF'
          : runtimeManager.getMode() === 'openai_compat'
            ? `${runtimeManager.getModeBadgeText().short.toUpperCase()} · GPU`
            : this.info.active_profile === 'unloaded'
              ? 'ВЫГРУЖЕНА'
              : this.info.active_profile === 'inkling2'
                ? 'INKLING2 · 3×12'
                : this.info.active_profile === 'gguf'
                  ? `GGUF · ${this.info.model_config.model_name.replace(/^DK NEURO ·\s*/i, '').replace(/\s*\([^)]*\)\s*$/, '').slice(0, 16).toUpperCase()}`
                  : this.info.active_profile === 'universal_hf'
              ? this.info.model_config.model_name.replace(/^DK NEURO ·\s*/i, '').slice(0, 18).toUpperCase()
              : this.info.active_profile === 'qwen_moe'
                ? (((this.info.model_config as unknown as Record<string, number>).n_raw_experts ?? 60) >= 100
                    ? 'QWEN3 · 128E'
                    : 'QWEN1.5 · 60E')
                : this.info.active_profile === 'ultra'
                  ? 'ULTRA 28M'
                  : 'BASE';

    const activeStepMem = this.trace?.steps[this.currentStepIdx]?.memory;
    const savedTurnsCount = this.chatHistory.filter((t) => !t.isStreaming && t.fullAnswer).length;
    const memMbStr = activeStepMem
      ? `${activeStepMem.kv_cache_mb.toFixed(1)} МБ`
      : savedTurnsCount > 0
        ? `${savedTurnsCount} ход.`
        : '0 МБ';

    const rtModeLeft = runtimeManager.getMode();
    const cloudCardHtml = !runtimeManager.hasFullBridge()
      ? `
        <div class="cloud-mode-card ${rtModeLeft === 'demo' ? 'is-demo' : 'is-conn'}">
          <div class="cloud-mode-top">
            <span>
              ${
                rtModeLeft === 'demo'
                  ? '🎬 <strong>Веб-версия без весов (0 МБ)</strong>'
                  : rtModeLeft === 'browser_gguf'
                    ? '📂 <strong>Локальный .gguf в браузере (WASM)</strong>'
                    : `⚡ <strong>${this.escapeHtml(runtimeManager.getModeBadgeText().full)}</strong>`
              }
            </span>
          </div>
          <div class="cloud-mode-desc">
            ${
              rtModeLeft === 'demo'
                ? 'Сначала укажите вашу ОС и VRAM, чтобы не скачать неподходящую модель. Откройте <code>.gguf</code> (≤ 3.6 ГБ) или подключите Ollama / Local Bridge.'
                : 'Токены и ответы реальные (строго с вашего ПК). Внутренние слои Attention/MoE аппроксимируются; для честных тензоров и Rust подключите Local Bridge.'
            }
          </div>
          <div class="cloud-mode-btns">
            <button type="button" class="vis-preset-btn" data-open-cm="hardware">💻 VRAM</button>
            <button type="button" class="vis-preset-btn" data-open-cm="browser">📂 .gguf</button>
            <button type="button" class="vis-preset-btn" data-open-cm="local">⚡ GPU</button>
            <button type="button" class="vis-preset-btn" data-open-cm="addons">📦 Софт</button>
            <button type="button" class="vis-preset-btn" data-open-cm="agent">🤖 Агенту</button>
          </div>
        </div>
      `
      : '';

    this.leftBodyEl.innerHTML = `
      ${cloudCardHtml}
      <div class="ag-chat-shell">
        <div class="hud-label">
          <span>Чат (синхронно с 3D)</span>
          <span style="font-family:var(--font-mono);color:#6ee7b7;">${chatBadge}</span>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--hairline);">
          <button
            class="text-btn"
            id="btn-toggle-memory"
            style="color:${this.memoryEnabled ? '#34d399' : '#fb7185'};font-family:var(--font-mono);font-size:11px;"
            title="Включить или отключить передачу прошлых реплик в KV-Cache (проверка эффекта амнезии)"
          >
            ${this.memoryEnabled ? `● KV-Память: ВКЛ (${memMbStr})` : '○ KV-Память: ВЫКЛ (амнезия)'}
          </button>
          <div style="display:flex;align-items:center;gap:8px;">
            <button class="text-btn" id="btn-inspect-memory" style="font-size:11px;color:#7dd3fc;">KV →</button>
            ${
              this.chatHistory.length > 0 || Boolean(this.pendingImageDataUrl) || Boolean(this.activeVisionInfo)
                ? `<button class="text-btn" id="btn-clear-memory" style="font-size:11px;color:#fca5a5;">Сброс</button>`
                : ''
            }
          </div>
        </div>
        <div class="ag-chat-messages" id="ag-chat-messages">
          ${this.buildChatTurnsHtml()}
        </div>
        ${
          this.isGenerating
            ? `
              <div class="ag-gen-banner" id="ag-gen-banner">
                <span class="gen-spinner"></span>
                <span class="ag-gen-banner-text" id="ag-gen-banner-text">${this.escapeHtml(this.formatLiveGenTimerText())}</span>
                <button class="ag-gen-stop-mini" id="btn-gen-banner-stop" title="Остановить генерацию">■ Стоп</button>
              </div>
            `
            : ''
        }
        ${
          this.pendingImageDataUrl
            ? `
              <div class="ag-vision-preview" id="ag-vision-preview">
                <img src="${this.pendingImageDataUrl}" class="ag-vision-thumb" alt="Прикреплённое изображение" />
                <div class="ag-vision-meta">
                  <div class="ag-vision-title">
                    ${
                      this.isAnalyzingImage
                        ? 'Анализ ViT-патчей...'
                        : this.pendingVisionInfo
                          ? `${this.pendingVisionInfo.width}×${this.pendingVisionInfo.height} · ${this.pendingVisionInfo.vision_tokens_count} Vision-ток.`
                          : 'Изображение прикреплено'
                    }
                  </div>
                  <div class="ag-vision-sub ${this.info.model_config.supports_vision ? 'ok' : 'warn'}">
                    ${
                      this.info.model_config.supports_vision
                        ? `⚡ Native Vision (${this.escapeHtml(this.info.model_config.mmproj_name || 'mmproj')})`
                        : 'Текстовая модель · переключитесь на Qwen4 GGUF для анализа пикселей'
                    }
                  </div>
                </div>
                <button class="ag-vision-clear" id="btn-clear-vision-img" title="Убрать изображение">×</button>
              </div>
            `
            : ''
        }
        <div class="ag-chat-composer">
          <input type="file" id="ag-img-file-input" accept="image/*" style="display:none;" />
          <button
            class="ag-chat-attach-btn ${this.pendingImageDataUrl ? 'has-img' : ''}"
            id="ag-chat-attach-img"
            title="Прикрепить изображение для анализа в 3D (также работает Drag&Drop и Cmd+V)"
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
              <rect x="1.8" y="2.6" width="12.4" height="10.8" rx="1.8" />
              <circle cx="5.5" cy="6.2" r="1.2" fill="currentColor" stroke="none" />
              <path d="M2.6 11.4l3.2-3.1 2.4 2.2 2.2-2.1 3 3" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </button>
          <textarea
            class="ag-chat-input ag-chat-textarea"
            id="ag-chat-inp"
            rows="1"
            placeholder="${this.pendingImageDataUrl ? 'Спросите про изображение (Enter — отправить)...' : 'Запрос, фото (Cmd+V) или код (Enter — отправить)...'}"
          >${this.escapeHtml(this.promptText)}</textarea>
          <button class="btn-primary ag-chat-send-btn" id="ag-chat-send" style="${this.isGenerating ? 'border-color:#fbbf24;color:#fef08a;' : ''}">${this.isGenerating ? '■' : '↵'}</button>
        </div>
      </div>
      ${controlsHtml}
    `;

    this.bindChatCodeButtons();
    const msgBox = document.getElementById('ag-chat-messages');
    if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;

    const imgFileInp = document.getElementById('ag-img-file-input') as HTMLInputElement | null;
    document.getElementById('ag-chat-attach-img')?.addEventListener('click', () => {
      imgFileInp?.click();
    });
    imgFileInp?.addEventListener('change', () => {
      const f = imgFileInp.files?.[0];
      if (f) this.attachImageFile(f);
    });
    document.getElementById('btn-clear-vision-img')?.addEventListener('click', () => {
      this.clearPendingImage(true);
    });
    document.getElementById('btn-gen-banner-stop')?.addEventListener('click', () => {
      this.stopGeneration();
    });

    const chatShell = this.leftBodyEl.querySelector('.ag-chat-shell') as HTMLElement | null;
    chatShell?.addEventListener('dragover', (e) => {
      e.preventDefault();
      chatShell.classList.add('drag-over');
    });
    chatShell?.addEventListener('dragleave', () => {
      chatShell.classList.remove('drag-over');
    });
    chatShell?.addEventListener('drop', (e) => {
      e.preventDefault();
      chatShell.classList.remove('drag-over');
      const f = e.dataTransfer?.files?.[0];
      if (f && f.type.startsWith('image/')) {
        this.attachImageFile(f);
      }
    });

    const chkCodeCtx = document.getElementById('chk-attach-code-ctx') as HTMLInputElement | null;
    chkCodeCtx?.addEventListener('change', () => {
      this.attachCodeContext = chkCodeCtx.checked;
    });
    this.leftBodyEl.querySelectorAll<HTMLButtonElement>('[data-code-prompt]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.codePrompt || '';
        if (p) this.runPrompt(p);
      });
    });

    const sideInp = document.getElementById('ag-chat-inp') as HTMLTextAreaElement | null;
    this.autoResizeChatInput(sideInp);
    sideInp?.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const it of Array.from(items)) {
        if (it.type.startsWith('image/')) {
          const f = it.getAsFile();
          if (f) {
            e.preventDefault();
            this.attachImageFile(f);
            break;
          }
        }
      }
    });
    sideInp?.addEventListener('input', () => {
      this.autoResizeChatInput(sideInp);
      this.handleLivePromptTyping(sideInp.value, 'sidebar');
    });
    sideInp?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const val = sideInp.value.trim();
        if (val || this.pendingImageDataUrl) this.runPrompt(val);
      }
    });
    document.getElementById('ag-chat-send')?.addEventListener('click', () => {
      if (this.isGenerating) {
        this.stopGeneration();
        return;
      }
      const val = sideInp?.value.trim() || '';
      if (val || this.pendingImageDataUrl) this.runPrompt(val);
    });

    document.getElementById('btn-toggle-memory')?.addEventListener('click', () => {
      this.memoryEnabled = !this.memoryEnabled;
      const doneTurns = this.chatHistory.filter((t) => !t.isStreaming && t.fullAnswer);
      this.scene.renderStaticMemoryStack(doneTurns, this.memoryEnabled);
      this.inspected = {
        kind: 'memory',
        label: this.memoryEnabled
          ? 'Память диалога KV-Cache: ВКЛЮЧЕНА'
          : 'Память диалога KV-Cache: ОТКЛЮЧЕНА (Амнезия)',
      };
      this.userPinnedInspector = true;
      this.renderLeftPanel();
      this.renderInspector();
    });

    document.getElementById('btn-inspect-memory')?.addEventListener('click', () => {
      this.inspected = { kind: 'memory', label: 'Память диалога и KV-Cache' };
      this.userPinnedInspector = true;
      this.renderInspector();
    });

    document.getElementById('btn-clear-memory')?.addEventListener('click', () => {
      this.clearChatMemory();
    });

    document.getElementById('btn-inspect-bpe')?.addEventListener('click', () => {
      this.inspected = { kind: 'tokenizer', label: 'BPE-Токенизатор и словарь' };
      this.userPinnedInspector = true;
      this.renderInspector();
    });

    const triggerLiveSamplingPreview = () => {
      this.samplingDirty = true;
      const rerunWrap = document.getElementById('sampling-rerun-wrap');
      if (rerunWrap && this.lastSubmittedPrompt) {
        rerunWrap.style.display = '';
      }
      this.applyLiveSamplingPreview();
    };

    this.leftPanelEl.querySelectorAll<HTMLButtonElement>('[data-spreset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const pr = btn.dataset.spreset;
        if (pr === 'facts') {
          this.temperature = 0.05;
          this.topK = 8;
          this.topP = 0.95;
          this.minP = 0.0;
          this.repPenalty = 1.05;
        } else if (pr === 'balance') {
          this.temperature = 0.75;
          this.topK = 12;
          this.topP = 0.92;
          this.minP = 0.06;
          this.repPenalty = 1.08;
        } else if (pr === 'creative') {
          this.temperature = 1.3;
          this.topK = 24;
          this.topP = 0.95;
          this.minP = 0.04;
          this.repPenalty = 1.12;
        }
        this.samplingDirty = Boolean(this.lastSubmittedPrompt);
        this.renderLeftPanel();
        this.applyLiveSamplingPreview();
      });
    });

    document.getElementById('btn-rerun-sampling')?.addEventListener('click', () => {
      if (this.lastSubmittedPrompt) {
        this.runPrompt(this.lastSubmittedPrompt, true);
      }
    });

    const rngTemp = document.getElementById('rng-temp') as HTMLInputElement | null;
    rngTemp?.addEventListener('input', () => {
      this.temperature = parseFloat(rngTemp.value);
      const lbl = document.getElementById('lbl-temp');
      if (lbl) lbl.textContent = this.temperature.toFixed(2);
      triggerLiveSamplingPreview();
    });

    const rngTopK = document.getElementById('rng-topk') as HTMLInputElement | null;
    rngTopK?.addEventListener('input', () => {
      this.topK = parseInt(rngTopK.value, 10);
      const lbl = document.getElementById('lbl-topk');
      if (lbl) lbl.textContent = String(this.topK);
      triggerLiveSamplingPreview();
    });

    const rngTopP = document.getElementById('rng-topp') as HTMLInputElement | null;
    rngTopP?.addEventListener('input', () => {
      this.topP = parseFloat(rngTopP.value);
      const lbl = document.getElementById('lbl-topp');
      if (lbl) lbl.textContent = this.topP.toFixed(2);
      triggerLiveSamplingPreview();
    });

    const rngMinP = document.getElementById('rng-minp') as HTMLInputElement | null;
    rngMinP?.addEventListener('input', () => {
      this.minP = parseFloat(rngMinP.value);
      const lbl = document.getElementById('lbl-minp');
      if (lbl) lbl.textContent = this.minP.toFixed(2);
      triggerLiveSamplingPreview();
    });

    const rngRep = document.getElementById('rng-rep') as HTMLInputElement | null;
    rngRep?.addEventListener('input', () => {
      this.repPenalty = parseFloat(rngRep.value);
      const lbl = document.getElementById('lbl-rep');
      if (lbl) lbl.textContent = this.repPenalty.toFixed(2);
      triggerLiveSamplingPreview();
    });

    const rngMaxTok = document.getElementById('rng-maxtok') as HTMLInputElement | null;
    rngMaxTok?.addEventListener('input', () => {
      this.maxNewTokens = parseInt(rngMaxTok.value, 10);
      const lbl = document.getElementById('lbl-maxtok');
      if (lbl) lbl.textContent = String(this.maxNewTokens);
      this.samplingDirty = true;
      const rerunWrap = document.getElementById('sampling-rerun-wrap');
      if (rerunWrap && this.lastSubmittedPrompt) rerunWrap.style.display = '';
    });

    // Attach long-hover tooltip cards to all 6 sampling sliders!
    this.attachSliderHoverListeners();

    // Collapsible System Prompt & RAG Drawer handlers
    document.getElementById('btn-toggle-rag-drawer')?.addEventListener('click', () => {
      this.showRagDrawer = !this.showRagDrawer;
      this.renderLeftPanel();
    });
    document.getElementById('btn-inspect-rag')?.addEventListener('click', () => {
      this.inspected = { kind: 'rag', label: 'Внешний документ RAG (Grounding)' };
      this.userPinnedInspector = true;
      this.renderInspector();
    });
    const txtSys = document.getElementById('txt-sys-prompt') as HTMLTextAreaElement | null;
    txtSys?.addEventListener('input', () => {
      this.systemPromptText = txtSys.value;
    });
    document.getElementById('btn-reset-sys')?.addEventListener('click', () => {
      this.systemPromptText = '';
      this.renderLeftPanel();
    });
    const txtRag = document.getElementById('txt-rag-context') as HTMLTextAreaElement | null;
    txtRag?.addEventListener('input', () => {
      this.ragContextText = txtRag.value;
      this.scene.renderStaticRagPillar(this.ragContextText);
    });
    document.getElementById('btn-sample-rag')?.addEventListener('click', () => {
      const doc = tr(
        SAMPLE_RAG_DOC,
        'On planet Kepler-99, the capital city is Crystallis and a local day lasts exactly 47 hours. Its primary energy source is singing quartz crystals.',
      );
      const q = tr(
        SAMPLE_RAG_PROMPT,
        'What is the capital of planet Kepler-99 and how long is a day there?',
      );
      this.ragContextText = doc;
      this.promptText = q;
      this.scene.setPromptInputText(q, true);
      this.scene.renderStaticRagPillar(this.ragContextText);
      this.inspected = { kind: 'rag', label: 'Внешний документ RAG (Тест-факт загружен)' };
      this.userPinnedInspector = true;
      this.renderLeftPanel();
      this.renderInspector();
    });
    document.getElementById('btn-clear-rag')?.addEventListener('click', () => {
      this.ragContextText = '';
      this.scene.renderStaticRagPillar('');
      this.renderLeftPanel();
    });

    this.leftPanelEl.querySelectorAll<HTMLElement>('[data-fmode]').forEach((el) => {
      el.addEventListener('click', () => {
        this.fault.mode = el.dataset.fmode as FaultMode;
        if (this.fault.mode === 'false_refusal' && !this.showXRayDrawer) {
          this.showXRayDrawer = true;
          this.renderTopBar();
        }
        if (this.lastSubmittedPrompt) this.runPrompt(this.lastSubmittedPrompt, true);
      });
    });

    const rngFInt = document.getElementById('rng-fint') as HTMLInputElement | null;
    rngFInt?.addEventListener('change', () => {
      this.fault.intensity = parseFloat(rngFInt.value);
      if (this.lastSubmittedPrompt) this.runPrompt(this.lastSubmittedPrompt, true);
    });
    rngFInt?.addEventListener('input', () => {
      const lbl = document.getElementById('lbl-fint');
      if (lbl) lbl.textContent = `${parseFloat(rngFInt.value).toFixed(1)}×`;
    });

    const rngFLayer = document.getElementById('rng-flayer') as HTMLInputElement | null;
    rngFLayer?.addEventListener('change', () => {
      this.fault.target_layer = parseInt(rngFLayer.value, 10);
      if (this.lastSubmittedPrompt) this.runPrompt(this.lastSubmittedPrompt, true);
    });
    rngFLayer?.addEventListener('input', () => {
      const lbl = document.getElementById('lbl-flayer');
      if (lbl) lbl.textContent = `Слой ${parseInt(rngFLayer.value, 10) + 1}`;
    });

    this.leftBodyEl.querySelectorAll<HTMLButtonElement>('[data-open-cm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.openConnectHub(btn.dataset.openCm as ConnectTab);
      });
    });
  }

  private setupSliderHoverCardEvents(): void {
    this.sliderCardEl.addEventListener('mouseenter', () => {
      if (this.sliderHideTimer !== null) {
        window.clearTimeout(this.sliderHideTimer);
        this.sliderHideTimer = null;
      }
    });
    this.sliderCardEl.addEventListener('mouseleave', () => {
      this.scheduleHideSliderCard(160);
    });
  }

  private getSliderValBadge(key: SliderParamKey): string {
    switch (key) {
      case 'param_temperature':
        return this.temperature.toFixed(2);
      case 'param_top_k':
        return String(this.topK);
      case 'param_top_p':
        return this.topP.toFixed(2);
      case 'param_min_p':
        return this.minP.toFixed(2);
      case 'param_rep_penalty':
        return `${this.repPenalty.toFixed(2)}×`;
      case 'param_max_tokens':
        return `${this.maxNewTokens} ток`;
    }
  }

  private showSliderHoverCard(key: SliderParamKey, anchorRow: HTMLElement): void {
    const info = SLIDER_HOVER_CARDS[key];
    if (!info) return;
    this.activeHoverParam = key;
    const valStr = this.getSliderValBadge(key);
    this.sliderCardEl.innerHTML = `
      <div class="shc-head">
        <span class="shc-title">${this.escapeHtml(info.title)}</span>
        <span class="shc-val">${this.escapeHtml(valStr)}</span>
      </div>
      <p class="shc-body">${this.escapeHtml(info.short)}</p>
      <div class="shc-example">${this.escapeHtml(info.example)}</div>
      <div class="shc-foot">
        <button type="button" class="shc-more-btn" id="btn-shc-more">Подробнее →</button>
      </div>
    `;

    const rect = anchorRow.getBoundingClientRect();
    const cardW = 304;
    const cardH = 196;
    const left = Math.min(window.innerWidth - cardW - 16, rect.right + 14);
    const top = Math.max(58, Math.min(window.innerHeight - cardH - 16, rect.top - 16));
    this.sliderCardEl.style.left = `${left}px`;
    this.sliderCardEl.style.top = `${top}px`;
    this.sliderCardEl.classList.add('visible');
    this.sliderCardEl.setAttribute('aria-hidden', 'false');

    document.getElementById('btn-shc-more')?.addEventListener('click', (e) => {
      e.stopPropagation();
      const kItem = this.info?.knowledge?.components?.[key];
      this.inspected = {
        kind: key,
        label: kItem?.title || info.title,
      };
      this.userPinnedInspector = true;
      this.hideSliderHoverCard();
      if (this.inspectorCollapsed) this.setInspectorCollapsed(false);
      this.renderInspector();
    });
  }

  private scheduleHideSliderCard(delayMs = 240): void {
    if (this.sliderHoverTimer !== null) {
      window.clearTimeout(this.sliderHoverTimer);
      this.sliderHoverTimer = null;
    }
    if (this.sliderHideTimer !== null) window.clearTimeout(this.sliderHideTimer);
    this.sliderHideTimer = window.setTimeout(() => {
      this.hideSliderHoverCard();
    }, delayMs);
  }

  private hideSliderHoverCard(): void {
    if (this.sliderHoverTimer !== null) {
      window.clearTimeout(this.sliderHoverTimer);
      this.sliderHoverTimer = null;
    }
    if (this.sliderHideTimer !== null) {
      window.clearTimeout(this.sliderHideTimer);
      this.sliderHideTimer = null;
    }
    this.activeHoverParam = null;
    if (this.sliderCardEl) {
      this.sliderCardEl.classList.remove('visible');
      this.sliderCardEl.setAttribute('aria-hidden', 'true');
    }
  }

  private attachSliderHoverListeners(): void {
    const rows = this.leftPanelEl.querySelectorAll<HTMLElement>('.slider-row[data-slider-help]');
    rows.forEach((row) => {
      const key = row.dataset.sliderHelp as SliderParamKey;
      row.addEventListener('mouseenter', () => {
        if (this.sliderHideTimer !== null) {
          window.clearTimeout(this.sliderHideTimer);
          this.sliderHideTimer = null;
        }
        if (this.sliderHoverTimer !== null) {
          window.clearTimeout(this.sliderHoverTimer);
        }
        // Long-hover (~520ms) before revealing the card (or instant swap if another card is already open)
        const delay = this.activeHoverParam ? 160 : 520;
        this.sliderHoverTimer = window.setTimeout(() => {
          this.showSliderHoverCard(key, row);
        }, delay);
      });
      row.addEventListener('mouseleave', () => {
        this.scheduleHideSliderCard(240);
      });
      row.querySelector('input[type="range"]')?.addEventListener('pointerdown', () => {
        this.hideSliderHoverCard();
      });
    });
  }

  private computeLiveSamplingPreview(base: SamplingInfo): SamplingInfo {
    const effTemp = Math.max(0.01, this.temperature);
    const effTopK = Math.max(1, this.topK);
    const effTopP = Math.max(0.05, Math.min(1.0, this.topP));
    const effMinP = Math.max(0.0, Math.min(0.95, this.minP));
    const effRep = Math.max(1.0, Math.min(2.5, this.repPenalty));

    const sorted = [...base.candidates].slice(0, 8);
    const adjLogits = sorted.map((c) => {
      let z = c.logit;
      if (c.rep_penalized && effRep > 1.001) {
        z = z > 0 ? z / effRep : z * effRep;
      }
      return z;
    });

    const maxZ = Math.max(...adjLogits);
    const exps = adjLogits.map((z) => Math.exp(Math.max(-60, (z - maxZ) / effTemp)));
    const sumExp = exps.reduce((a, b) => a + b, 0) + 1e-12;
    const preProbs = exps.map((e) => e / sumExp);
    const pMax = Math.max(...preProbs);
    const minPThr = effMinP > 1e-4 ? effMinP * pMax : 0;

    let cumPrev = 0;
    let topPCutoff = 0;
    const keptFlags: boolean[] = [];
    const filterReasons: Array<'top_k' | 'top_p' | 'min_p' | null> = [];

    for (let i = 0; i < sorted.length; i++) {
      const p = preProbs[i];
      const okK = i < effTopK;
      const okP = i === 0 || effTopP >= 0.999 || cumPrev < effTopP;
      const okMin = i === 0 || minPThr <= 0 || p >= minPThr;
      cumPrev += p;

      if (okP && effTopP < 0.999) {
        topPCutoff = p;
      }
      const keep = i === 0 || (okK && okP && okMin);
      keptFlags.push(keep);
      if (keep) {
        filterReasons.push(null);
      } else if (!okMin) {
        filterReasons.push('min_p');
      } else if (!okP) {
        filterReasons.push('top_p');
      } else {
        filterReasons.push('top_k');
      }
    }

    const keptSum = preProbs.reduce((acc, p, i) => (keptFlags[i] ? acc + p : acc), 0) + 1e-12;
    const finalProbs = preProbs.map((p, i) => (keptFlags[i] ? p / keptSum : 0));
    const entropy = -finalProbs.reduce((acc, p) => (p > 1e-9 ? acc + p * Math.log(p) : acc), 0);
    const keptCount = keptFlags.filter(Boolean).length;

    const previewCands = sorted.map((c, i) => ({
      ...c,
      pre_prob: Number(preProbs[i].toFixed(4)),
      prob: Number(finalProbs[i].toFixed(4)),
      filtered_by: filterReasons[i],
    }));

    const topPAllKept = keptFlags.every((_, i) => i === 0 || filterReasons[i] !== 'top_p');

    return {
      ...base,
      temperature: Number(effTemp.toFixed(3)),
      top_k: effTopK,
      top_p: Number(effTopP.toFixed(3)),
      min_p: Number(effMinP.toFixed(3)),
      repetition_penalty: Number(effRep.toFixed(3)),
      min_p_threshold: Number(minPThr.toFixed(5)),
      top_p_cutoff_prob: topPAllKept ? 0 : Number(topPCutoff.toFixed(5)),
      kept_count: keptCount,
      entropy: Number(entropy.toFixed(4)),
      candidates: previewCands,
    };
  }

  private applyLiveSamplingPreview(): void {
    if (!this.trace || this.trace.steps.length === 0) return;
    const step = this.trace.steps[this.currentStepIdx];
    if (!step) return;
    const prev = this.computeLiveSamplingPreview(step.sampling);
    this.livePreviewSampling = prev;
    this.scene.previewSummitSampling(prev);
    if (this.inspected.kind === 'sampling' || this.inspected.kind === 'sampling_filters') {
      this.renderInspector();
    }
  }

  private findMostDisputedStepIndex(): number {
    if (!this.trace || this.trace.steps.length === 0) return 0;
    let bestIdx = 0;
    let bestScore = -1;
    const total = this.trace.steps.length;
    this.trace.steps.forEach((st, idx) => {
      // Skip final <eos> when other tokens exist so we jump to real word competition!
      const isLastEos = idx === total - 1 && st.sampling.chosen_display === '<eos>' && total > 1;
      if (isLastEos) return;
      const cands = st.sampling.candidates;
      const top1Raw = cands[0]?.raw_prob ?? 1;
      const top2Raw = cands[1]?.raw_prob ?? 0;
      const score = (1 - top1Raw) + top2Raw * 1.4;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }

  private jumpToDisputedStep(): void {
    if (!this.trace || this.trace.steps.length === 0) return;
    const bestIdx = this.findMostDisputedStepIndex();
    this.followLiveStream = false;
    this.isPlaying = false;
    this.currentStepIdx = bestIdx;
    const st = this.trace.steps[bestIdx];
    this.currentStageIdx = st.micro_stages.length - 1;
    this.subPhase = 0.85;
    this.syncSceneToPlayback();
    if (this.samplingDirty) {
      this.applyLiveSamplingPreview();
    }
    const c0 = st.sampling.candidates[0];
    const c1 = st.sampling.candidates[1];
    this.inspected = {
      kind: 'sampling_filters',
      label: `⚡ Спорный шаг #${bestIdx + 1}: «${c0?.display ?? ''}» (${Math.round((c0?.raw_prob ?? 0) * 100)}%) vs «${c1?.display ?? ''}» (${Math.round((c1?.raw_prob ?? 0) * 100)}%)`,
    };
    this.userPinnedInspector = true;
    this.scene.focusSummit();
    this.renderBottomDock();
    this.renderInspector();
  }

  private renderTrainingLeftPanel(): void {
    const stepNum = this.lastTrainRec?.step ?? this.info.train_step;
    const ce = this.lastTrainRec?.ce_loss ?? (this.lossHistory.at(-1)?.ce_loss ?? 0);
    const ppl = this.lastTrainRec?.perplexity ?? (this.lossHistory.at(-1)?.perplexity ?? 1);

    const probesHtml =
      this.liveProbes.length > 0
        ? this.liveProbes
            .map(
              (pr) => `
          <div style="margin-top:8px;font-size:12px;">
            <div style="color:var(--text-dim);">${this.escapeHtml(pr.prompt)}</div>
            <div style="color:#f1f5f9;margin-top:1px;">→ ${this.escapeHtml(pr.output)}</div>
          </div>
        `,
            )
            .join('')
        : `<p class="insp-text" style="font-size:11.5px;color:var(--text-dim);">Нажмите «С нуля», чтобы увидеть, как обратные потоки градиентов собирают смысл из случайного шума.</p>`;

    const noBridgeTrainHtml = !runtimeManager.hasFullBridge()
      ? `
        <div class="cloud-mode-card is-demo" style="margin-bottom:10px;">
          <div class="cloud-mode-top"><strong>⚠️ Требуется DK NEURO Local Bridge</strong></div>
          <div class="cloud-mode-desc">
            Живое обучение (PyTorch Forward + Backprop градиенты) не выполняется на Cloudflare. Запустите локальный сервер <code>127.0.0.1:8000</code> на вашем ПК и подключите его.
          </div>
          <div class="cloud-mode-btns">
            <button type="button" class="vis-preset-btn" id="btn-train-open-bridge">🔌 Подключить Local Bridge</button>
            <button type="button" class="vis-preset-btn" id="btn-train-open-agent">🤖 Инструкция агенту</button>
          </div>
        </div>
      `
      : '';

    this.leftBodyEl.innerHTML = `
      ${noBridgeTrainHtml}
      <div class="hud-block">
        <div class="hud-label">
          <span>Живое обучение (PyTorch)</span>
          <span style="font-family:var(--font-mono);">Шаг #${stepNum}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          <button class="btn-primary" id="btn-train-scratch" ${this.trainRunning ? 'disabled' : ''}>
            С нуля (0 → 300)
          </button>
          <button class="btn" id="btn-train-cont" ${this.trainRunning ? 'disabled' : ''}>
            Дообучить (+120)
          </button>
          <button class="btn" id="btn-train-step1" ${this.trainRunning ? 'disabled' : ''}>
            +1 Шаг
          </button>
          ${
            this.trainRunning
              ? `<button class="btn" id="btn-train-pause">${this.trainPaused ? '▶ Продолжить' : '⏸ Пауза'}</button>
                 <button class="btn" style="color:#fb7185;" id="btn-train-stop">Стоп</button>`
              : `<button class="btn" id="btn-train-restore">Эталон</button>`
          }
        </div>

        <div class="slider-row" style="margin-top:10px;">
          <span>Темп <strong id="lbl-tdelay">${this.trainDelayMs} мс</strong></span>
          <input type="range" id="rng-tdelay" min="10" max="350" step="10" value="${this.trainDelayMs}" />
        </div>

        <div class="metrics-inline" style="margin-top:12px;">
          <div class="metric-pair"><span class="metric-k">CE Loss</span><span class="metric-v">${ce.toFixed(4)}</span></div>
          <div class="metric-pair"><span class="metric-k">Perplexity</span><span class="metric-v">${ppl.toFixed(2)}</span></div>
          <div class="metric-pair"><span class="metric-k">MoE Aux</span><span class="metric-v">${(this.lastTrainRec?.aux_loss ?? 0.02).toFixed(4)}</span></div>
        </div>

        <canvas id="loss-chart" width="300" height="86" style="width:100%;height:86px;margin-top:10px;"></canvas>
      </div>

      <div class="hud-block">
        <div class="hud-label"><span>Эволюция ответов по эпохам</span></div>
        ${probesHtml}
      </div>
    `;

    this.drawLossChart();

    document.getElementById('btn-train-open-bridge')?.addEventListener('click', () => {
      this.openConnectHub('local');
    });
    document.getElementById('btn-train-open-agent')?.addEventListener('click', () => {
      this.openConnectHub('agent');
    });

    document.getElementById('btn-train-scratch')?.addEventListener('click', () => {
      if (!runtimeManager.hasFullBridge()) {
        this.openConnectHub('local');
        return;
      }
      this.startLiveTraining(true, 300);
    });
    document.getElementById('btn-train-cont')?.addEventListener('click', () => {
      if (!runtimeManager.hasFullBridge()) {
        this.openConnectHub('local');
        return;
      }
      this.startLiveTraining(false, 120);
    });
    document.getElementById('btn-train-step1')?.addEventListener('click', async () => {
      if (!runtimeManager.hasFullBridge()) {
        this.openConnectHub('local');
        return;
      }
      const rec = await postSingleTrainStep();
      this.handleIncomingTrainStep(rec);
    });
    document.getElementById('btn-train-pause')?.addEventListener('click', () => {
      this.trainPaused = !this.trainPaused;
      this.trainSocket.send({ action: this.trainPaused ? 'pause' : 'resume' });
      this.renderTrainingLeftPanel();
    });
    document.getElementById('btn-train-stop')?.addEventListener('click', () => {
      this.trainSocket.send({ action: 'stop' });
      this.trainRunning = false;
      this.trainPaused = false;
      this.renderTrainingLeftPanel();
    });
    document.getElementById('btn-train-restore')?.addEventListener('click', async () => {
      const res = await postRestoreModel();
      this.info.train_step = res.step;
      this.liveProbes = res.probes;
      this.lossHistory = res.loss_history.map((h) => ({
        step: h.step,
        ce_loss: h.ce_loss,
        perplexity: h.perplexity,
      }));
      this.renderTrainingLeftPanel();
    });

    const rngDelay = document.getElementById('rng-tdelay') as HTMLInputElement | null;
    rngDelay?.addEventListener('input', () => {
      this.trainDelayMs = parseInt(rngDelay.value, 10);
      const lbl = document.getElementById('lbl-tdelay');
      if (lbl) lbl.textContent = `${this.trainDelayMs} мс`;
      this.trainSocket.send({ action: 'set_speed', delay_ms: this.trainDelayMs });
    });
  }

  private async startLiveTraining(fromScratch: boolean, steps: number): Promise<void> {
    this.trainRunning = true;
    this.trainPaused = false;
    if (fromScratch) this.lossHistory = [];
    this.renderTrainingLeftPanel();

    await this.trainSocket.connect({
      onReset: (data: any) => {
        if (data?.probes) this.liveProbes = data.probes;
        this.lossHistory = [];
        this.renderTrainingLeftPanel();
      },
      onStep: (msg) => this.handleIncomingTrainStep(msg.data),
      onComplete: (msg) => {
        this.trainRunning = false;
        this.trainPaused = false;
        this.info.train_step = msg.step;
        this.liveProbes = msg.probes;
        this.renderTrainingLeftPanel();
      },
    });

    this.trainSocket.send({
      action: 'start',
      from_scratch: fromScratch,
      steps,
      delay_ms: this.trainDelayMs,
      batch_size: 40,
    });
  }

  private handleIncomingTrainStep(rec: TrainStepRecord): void {
    this.lastTrainRec = rec;
    this.info.train_step = rec.step;
    this.lossHistory.push({
      step: rec.step,
      ce_loss: rec.ce_loss,
      perplexity: rec.perplexity,
    });
    if (this.lossHistory.length > 260) this.lossHistory.shift();
    if (rec.probes) this.liveProbes = rec.probes;
    this.scene.renderTrainingStep(rec);
    if (this.mode === 'training') {
      this.renderTrainingLeftPanel();
      this.renderInspector();
    }
  }

  private drawLossChart(): void {
    const canvas = document.getElementById('loss-chart') as HTMLCanvasElement | null;
    if (!canvas) return;
    const ctx = canvas.getContext('2d')!;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (this.lossHistory.length < 2) return;
    const vals = this.lossHistory.map((p) => p.ce_loss);
    const maxV = Math.max(1.5, ...vals);

    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, '#38bdf8');
    grad.addColorStop(0.5, '#f59e0b');
    grad.addColorStop(1, '#f43f5e');

    ctx.strokeStyle = grad;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = (i / (vals.length - 1)) * (w - 8) + 4;
      const y = h - 6 - (v / (maxV + 1e-5)) * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  private renderBarcodeHtml(barcode: number[], accentHex: string): string {
    const cells = barcode
      .map((v) => {
        const a = (0.2 + Math.abs(v) * 0.8).toFixed(2);
        const col = v >= 0 ? accentHex : '#3b82f6';
        return `<span class="barcode-cell" style="background:${col};opacity:${a};"></span>`;
      })
      .join('');
    return `<div class="barcode-strip-ui">${cells}</div>`;
  }

  private renderInspector(): void {
    const knowMap = this.info.knowledge.components;
    const kItem = knowMap[this.inspected.kind] || knowMap.attention;
    const step = this.trace?.steps[this.currentStepIdx];
    const stage = step?.micro_stages[this.currentStageIdx];
    const totalStages = step?.micro_stages.length || 14;
    const stageThermal = getThermalHex(this.currentStageIdx / Math.max(1, totalStages - 1));

    let liveHtml = '';

    if (this.inspected.kind === 'agent_capsule') {
      const role: AgentRole = this.inspected.agentRole || this.agentSceneState.activeRole || 'coder';
      const cap = this.agentSceneState.agents[role];
      const otherRole: AgentRole = role === 'coder' ? 'reviewer' : 'coder';
      const other = this.agentSceneState.agents[otherRole];
      const isAct = this.agentSceneState.activeRole === role && this.agentSceneState.phase !== 'idle';
      const roleSteps = this.agentTimeline.filter((st) => st.role === role).slice(-6);
      const stepsHtml =
        roleSteps.length > 0
          ? roleSteps
              .map(
                (st) => `
                  <div class="insp-agent-step ${st.ok ? 'ok' : 'err'}">
                    <span class="ias-id">#${st.id}</span>
                    <span class="ias-txt">${this.escapeHtml(st.title)}</span>
                    ${st.detail ? `<span class="ias-det">${this.escapeHtml(st.detail)}</span>` : ''}
                  </div>
                `,
              )
              .join('')
          : `<p class="insp-text">Пока нет выполненных шагов — отправьте задачу в «Код · Песочница».</p>`;

      this.inspectorBodyEl.innerHTML = `
        <div class="hud-block">
          <div class="insp-title" style="color:${role === 'reviewer' ? '#d8b4fe' : '#38bdf8'};">
            ${role === 'reviewer' ? '👁 Агент · РЕВЬЮЕР (QA + Vision)' : '⚡ Агент · КОДЕР (IDE-разработчик)'}
          </div>
          <div class="insp-term">Shared Weights (1 GPU) + Isolated KV-Cache Persona</div>

          <div class="hud-label"><span>Как это устроено на железе</span></div>
          <p class="insp-text">
            В памяти GPU лежит <strong>одна общая башня весов</strong> модели, а у каждого агента — <strong>свой системный промпт и изолированный KV-Cache</strong>. При передаче хода контекстная шина переключает активную капсулу на общую башню.
          </p>

          <div class="insp-section">
            <div class="hud-label">
              <span>Состояние капсулы</span>
              <span style="font-family:var(--font-mono);color:${isAct ? '#6ee7b7' : '#94a3b8'};">${isAct ? '● ВЛАДЕЕТ GPU' : '○ ОЖИДАНИЕ'}</span>
            </div>
            <div class="insp-stat-grid">
              <div class="insp-stat"><span>KV-Cache агента</span><strong>${cap.kvTokens} ток (${cap.kvMb.toFixed(1)} МБ)</strong></div>
              <div class="insp-stat"><span>Ходов / Инструм.</span><strong>${cap.turns} / ${cap.toolCalls}</strong></div>
              <div class="insp-stat"><span>Статус</span><strong>${this.escapeHtml(cap.status)}</strong></div>
              <div class="insp-stat"><span>Напарник (${other.title})</span><strong>${other.kvTokens} ток</strong></div>
            </div>
          </div>

          <div class="insp-section">
            <div class="hud-label"><span>Последние действия (${roleSteps.length})</span></div>
            ${stepsHtml}
          </div>
        </div>
      `;
      return;
    }

    if (this.inspected.kind === 'agent_tool') {
      const tk: AgentToolNodeKind = this.inspected.agentToolKind || 'sandbox';
      const toolInfoMap: Record<AgentToolNodeKind, { title: string; color: string; desc: string; proto: string }> = {
        files: {
          title: '📖 Инструмент · Файлы (read_file / search)',
          color: '#38bdf8',
          desc: 'Позволяет и Кодеру, и Ревьюеру читать любые пронумерованные диапазоны строк и искать функции по всему проекту без обрезки файла.',
          proto: '<read_file path="..." start_line="1" end_line="220" />',
        },
        editor: {
          title: '✦ Инструмент · Редактор (edit_file / create_file)',
          color: '#34d399',
          desc: 'Открывает новые вкладки с потоковой записью кода и вносит точечные правки прямо в файл по SEARCH/REPLACE или номерам строк.',
          proto: '<edit_file path="..." start_line="42" end_line="50">',
        },
        sandbox: {
          title: '▶ Инструмент · Песочница (run_and_inspect)',
          color: '#f59e0b',
          desc: 'Изолированное исполнение (macOS Seatbelt для Python/Node/Rust + rustc --test и iframe для HTML/Three.js) с замером DOM/Canvas, FPS и ошибок.',
          proto: '<run_and_inspect capture_screenshot="true" />',
        },
        vision: {
          title: '👁 Инструмент · Vision Превью (mmproj)',
          color: '#a78bfa',
          desc: 'Снимает реальный скриншот 2D Canvas, Three.js WebGL, matplotlib или Rust SVG/PNG и подаёт его в ViT-энкодер модели (VisionStage3D) для визуального аудита.',
          proto: 'Canvas/SVG → JPEG 640px → ViT patches → mmproj → L1',
        },
      };
      const ti = toolInfoMap[tk];
      const stepObj =
        this.inspected.agentStepIdx !== undefined
          ? this.agentTimeline[this.inspected.agentStepIdx]
          : this.agentTimeline.filter((s) => s.tool === tk).at(-1);
      const shotHtml = stepObj?.screenshotUrl
        ? `<div class="chat-tool-shot-wrap" style="margin-top:8px;"><img src="${stepObj.screenshotUrl}" class="chat-tool-shot" alt="Скриншот превью" /></div>`
        : '';

      this.inspectorBodyEl.innerHTML = `
        <div class="hud-block">
          <div class="insp-title" style="color:${ti.color};">${ti.title}</div>
          <div class="insp-term">Closed Agent Feedback Loop · LM Head → Tool → KV-Cache</div>
          <p class="insp-text">${ti.desc}</p>
          <div class="formula-line">${this.escapeHtml(ti.proto)}</div>
          ${
            stepObj
              ? `
                <div class="insp-section">
                  <div class="hud-label"><span>Последний вызов (Шаг #${stepObj.id})</span><span style="color:${stepObj.ok ? '#6ee7b7' : '#fda4af'};">${stepObj.ok ? '✓ OK' : '✕ ERR'}</span></div>
                  <div style="font-family:var(--font-mono);font-size:11.5px;color:#e2e8f0;">${this.escapeHtml(stepObj.title)}</div>
                  <div style="font-family:var(--font-mono);font-size:10.5px;color:#94a3b8;margin-top:3px;">${this.escapeHtml(stepObj.detail)}</div>
                  ${shotHtml}
                </div>
              `
              : ''
          }
        </div>
      `;
      return;
    }

    if (this.inspected.kind === 'vision') {
      const vInfo = this.trace?.vision_init || this.activeVisionInfo || this.pendingVisionInfo;
      const vStep = step?.vision;
      if (vInfo) {
        const pWeights = vStep?.patch_weights || [];
        const cellsHtml = vInfo.patches
          .map((p) => {
            const w = pWeights.length > p.idx ? pWeights[p.idx] : p.saliency;
            const alpha = (0.08 + w * 0.68).toFixed(2);
            const col = w > 0.68 ? `rgba(251,191,36,${alpha})` : `rgba(56,189,248,${alpha})`;
            return `<div class="vis-hm-cell" style="background:${col};" title="Патч (${p.col + 1},${p.row + 1}) · знач. ${Math.round(w * 100)}% · контур ${Math.round(p.edge * 100)}%"></div>`;
          })
          .join('');
        const swatches = vInfo.dominant_colors
          .map((hx) => `<span class="vis-swatch" style="background:${hx};" title="${hx}"></span>`)
          .join('');
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label">
              <span>Vision Encoder · ViT + Projector</span>
              <span style="font-family:var(--font-mono);color:${vInfo.supports_vision ? '#6ee7b7' : '#fbbf24'};">${vInfo.supports_vision ? 'NATIVE mmproj' : 'PREVIEW'}</span>
            </div>
            <div class="vis-hm-stage">
              <img src="${vInfo.preview_data_url}" class="vis-hm-img" alt="Vision input" />
              <div class="vis-hm-grid" style="grid-template-columns:repeat(${vInfo.grid_cols},1fr);grid-template-rows:repeat(${vInfo.grid_rows},1fr);">
                ${cellsHtml}
              </div>
            </div>
            <div class="insp-stat-grid" style="margin-top:8px;">
              <div class="insp-stat"><span>Кадр (выровн.)</span><strong>${vInfo.width}×${vInfo.height}</strong></div>
              <div class="insp-stat"><span>ViT-токены (2×2)</span><strong>${vInfo.vision_tokens_count}</strong></div>
              <div class="insp-stat"><span>Сетка патчей</span><strong>${vInfo.raw_patches[0]}×${vInfo.raw_patches[1]} (${vInfo.patch_size_px}px)</strong></div>
              <div class="insp-stat"><span>Плотность краёв</span><strong>${Math.round(vInfo.mean_edge_density * 100)}%</strong></div>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;margin-top:8px;font-size:11px;color:#94a3b8;">
              <span>Палитра: <span class="vis-swatches">${swatches}</span></span>
              ${vStep ? `<span style="font-family:var(--font-mono);color:#38bdf8;">Фокус: ${Math.round(vStep.vision_attention_share * 100)}%</span>` : ''}
            </div>
            <p class="insp-text" style="margin-top:8px;">
              Изображение нарезается на патчи <strong>${vInfo.patch_size_px}×${vInfo.patch_size_px} px</strong>, сжимается пространственным объединением <strong>2×2</strong> в проекторе <code>${this.escapeHtml(vInfo.mmproj_name || 'mmproj')}</code> и подаётся в поток внимания рядом с текстовыми токенами.
            </p>
          </div>
        `;
      } else {
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Анализатор изображений (Vision)</span></div>
            <p class="insp-text">Прикрепите изображение кнопкой <strong>🖼</strong>, перетащите файл в чат или нажмите <strong>Cmd+V</strong> — слева в 3D появится пластина кадра, сетка ViT-патчей и поток визуальных токенов в проектор <code>mmproj</code>.</p>
          </div>
        `;
      }
    } else if (this.mode === 'training' && this.lastTrainRec) {
      const tr = this.lastTrainRec;
      const gradsHtml = tr.layer_grads
        .map((lg, idx) => {
          const hex = getThermalHex((idx + 1) / (tr.layer_grads.length + 1));
          const val = lg.attn_grad_norm + lg.moe_grad_norm;
          return `
            <div class="mini-bar-row">
              <span style="width:52px;font-family:var(--font-mono);color:${hex};">L${lg.layer_idx + 1}</span>
              <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.min(100, val * 35)}%;background:${hex};"></div></div>
              <span style="width:44px;text-align:right;font-family:var(--font-mono);">${val.toFixed(2)}</span>
            </div>
          `;
        })
        .join('');

      liveHtml = `
        <div class="insp-section">
          <div class="hud-label"><span>Батч и градиенты Backprop ‖∇W‖</span></div>
          <div style="font-size:12px;color:#93c5fd;">${this.escapeHtml(tr.sample.prompt)}</div>
          <div style="font-size:12px;color:#fde68a;margin:3px 0 10px;">→ ${this.escapeHtml(tr.sample.answer)}</div>
          ${gradsHtml}
        </div>
      `;
    } else if (step && stage) {
      const tStats = stage.tensor_stats;
      const maxL = step.layers.length - 1;
      const lIdx = Math.max(0, Math.min(maxL, this.inspected.layerIdx ?? Math.max(0, stage.layer_idx)));
      const layerObj = step.layers[lIdx];
      const layerHex = getThermalHex((lIdx + 1) / (step.layers.length + 1));

      if (this.inspected.kind === 'tokenizer') {
        const merges = (this.trace?.tokenization.merge_traces ?? [])
          .slice(0, 8)
          .map(
            (m) =>
              `<div style="font-family:var(--font-mono);font-size:11px;margin-top:4px;color:#cbd5e1;">
                <span style="color:#38bdf8;">${this.escapeHtml(m.chunk)}</span> → ${m.final.map((x) => this.escapeHtml(x)).join(' · ')}
              </div>`,
          )
          .join('');
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Слияния BPE (V = ${this.trace?.tokenization.vocab_size})</span></div>
            ${merges}
          </div>
        `;
      } else if (this.inspected.kind === 'embedding') {
        const pos = Math.min(
          step.sequence_tokens.length - 1,
          this.inspected.tokenPos ?? step.sequence_tokens.length - 1,
        );
        const tokMeta = step.sequence_tokens[pos];
        const xtok = stage.logit_lens.seq_tokens[pos];
        const moeStageIndices = step.micro_stages
          .map((ms, i) => (ms.kind === 'embed' || ms.kind === 'moe' ? i : -1))
          .filter((i) => i >= 0);

        const journey = moeStageIndices
          .map((si) => {
            const ms = step.micro_stages[si];
            const st = ms.logit_lens.seq_tokens[pos];
            const hCol = getThermalHex(si / Math.max(1, totalStages - 1));
            return `<div class="mini-bar-row">
              <span style="width:76px;color:${hCol};font-family:var(--font-mono);">${si === 0 ? 'Embed' : `Слой ${ms.layer_idx + 1}`}</span>
              <span style="font-family:var(--font-mono);color:#f1f5f9;">${this.escapeHtml(st?.pred_display || '…')} <span style="color:var(--text-dim);">${Math.round((st?.pred_prob ?? 0) * 100)}%</span></span>
            </div>`;
          })
          .join('');

        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Токен [${pos}] «${this.escapeHtml(tokMeta.display)}» · ID ${tokMeta.id}</span></div>
            ${xtok ? this.renderBarcodeHtml(xtok.barcode, '#38bdf8') : ''}
            <div class="hud-label" style="margin-top:12px;"><span>Трансформация по слоям</span></div>
            ${journey}
          </div>
        `;
      } else if (this.inspected.kind === 'attention') {
        const attn = layerObj.attention;
        const topLinks = step.sequence_tokens
          .map((t, idx) => ({ tok: t.display, w: attn.last_token_mean[idx] ?? 0 }))
          .sort((a, b) => b.w - a.w)
          .slice(0, 5)
          .map(
            (item) => `
            <div class="mini-bar-row">
              <span style="width:88px;font-family:var(--font-mono);overflow:hidden;text-overflow:ellipsis;">${this.escapeHtml(item.tok)}</span>
              <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.round(item.w * 100)}%;background:${layerHex};"></div></div>
              <span style="width:36px;text-align:right;font-family:var(--font-mono);">${Math.round(item.w * 100)}%</span>
            </div>
          `,
          )
          .join('');

        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Фокус внимания · Слой ${lIdx + 1}</span></div>
            ${topLinks}
          </div>
        `;
      } else if (this.inspected.kind === 'router' || this.inspected.kind === 'expert') {
        const moe = layerObj.moe;
        const bars = moe.router_probs
          .map((p, e) => {
            const isSel = moe.selected_experts.includes(e);
            const eid = moe.real_expert_ids?.[e];
            const tag = eid !== undefined ? `E#${eid}` : `E${e + 1}`;
            return `
              <div class="mini-bar-row">
                <span style="width:78px;font-family:var(--font-mono);color:${isSel ? layerHex : '#64748b'};">
                  ${isSel ? '→ ' : ''}${tag}
                </span>
                <div class="mini-bar-track">
                  <div class="mini-bar-fill" style="width:${Math.round(p * 100)}%;background:${isSel ? layerHex : '#334155'};"></div>
                </div>
                <span style="width:42px;text-align:right;font-family:var(--font-mono);">${(p * 100).toFixed(1)}%</span>
              </div>
            `;
          })
          .join('');

        const rawExpTotal = ((this.info.model_config as unknown as Record<string, number>).n_raw_experts) ?? this.info.model_config.n_experts;
        const topKRouted = this.info.model_config.top_k_experts;
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Маршрутизация из ${rawExpTotal} эксп. (Top-${topKRouted}) · Блок ${lIdx + 1}</span></div>
            ${bars}
          </div>
        `;
      } else if (this.inspected.kind === 'logit_lens' || this.inspected.kind === 'residual') {
        const preds = layerObj.post_moe_lens
          .map(
            (pr) => `
            <div class="mini-bar-row">
              <span style="width:90px;font-family:var(--font-mono);">${this.escapeHtml(pr.display)}</span>
              <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.round(pr.prob * 100)}%;background:${layerHex};"></div></div>
              <span style="width:42px;text-align:right;font-family:var(--font-mono);">${(pr.prob * 100).toFixed(1)}%</span>
            </div>
          `,
          )
          .join('');

        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Кандидаты внутри Слоя ${lIdx + 1}</span></div>
            ${preds}
          </div>
        `;
      } else if (this.inspected.kind === 'memory') {
        const mem = step.memory;
        if (!this.memoryEnabled) {
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span style="color:#fb7185;">Режим амнезии (KV-Память отключена)</span></div>
              <p class="insp-text" style="color:#fecdd3;">
                Прошлые сообщения не передаются в KV-Cache: модель видит исключительно текущую фразу и не помнит предыдущие реплики.
              </p>
            </div>
          `;
        } else if (mem && mem.turns_count > 0) {
          const selTurn = this.inspected.memoryTurnIdx;
          const recallRows = mem.turns
            .map((mt) => {
              const pct = Math.round(mt.mean_attention * 100);
              const isPin = selTurn === mt.turn_index;
              const topWords = mt.top_attended_tokens
                .map((tw) => `«${this.escapeHtml(tw.display)}»`)
                .join(', ');
              return `
                <div style="margin-bottom:8px;padding-left:6px;border-left:2px solid ${isPin ? '#34d399' : 'rgba(52,211,153,0.35)'};">
                  <div class="mini-bar-row">
                    <span style="width:74px;font-family:var(--font-mono);color:#6ee7b7;">Ход #${mt.turn_index + 1}</span>
                    <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.min(100, pct * 2)}%;background:#10b981;"></div></div>
                    <span style="width:40px;text-align:right;font-family:var(--font-mono);color:#a7f3d0;">${pct}%</span>
                  </div>
                  <div style="font-size:11px;color:#cbd5e1;margin-top:2px;">
                    ${this.escapeHtml(mt.prompt_preview)} <span style="color:#64748b;">(${mt.total_tokens} ток · ${mt.kv_kb.toFixed(0)} КБ)</span>
                  </div>
                  ${
                    topWords
                      ? `<div style="font-size:10.5px;color:#34d399;font-family:var(--font-mono);margin-top:2px;">↳ Фокус на ключах: ${topWords}</div>`
                      : ''
                  }
                </div>
              `;
            })
            .join('');

          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Буфер KV-Cache в памяти GPU</span></div>
              <div class="metrics-inline" style="margin-bottom:10px;">
                <div class="metric-pair"><span class="metric-k">Прошлые ходы</span><span class="metric-v">${mem.memory_tokens} ток (${mem.memory_kv_mb.toFixed(1)} МБ)</span></div>
                <div class="metric-pair"><span class="metric-k">Весь контекст</span><span class="metric-v">${mem.total_context_tokens} ток (${mem.kv_cache_mb.toFixed(1)} МБ)</span></div>
                <div class="metric-pair"><span class="metric-k">Сжатие GQA</span><span class="metric-v">${mem.gqa_saving_factor}× (${mem.kv_kb_per_token} КБ/ток)</span></div>
              </div>
              <div class="hud-label"><span>Внимание к прошлым репликам (вспоминание)</span></div>
              ${recallRows}
            </div>
          `;
        } else {
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Первый ход диалога (0 прошлых реплик)</span></div>
              <p class="insp-text">
                После завершения этого ответа его K/V-векторы закрепятся в 3D-стеке слева. Задайте второй вопрос по смыслу — и вы увидите живые лучи вспоминания!
              </p>
            </div>
          `;
        }
      } else if (this.inspected.kind === 'sampling' || this.inspected.kind === 'sampling_filters') {
        const smp = this.livePreviewSampling ?? step.sampling;
        const isPrev = Boolean(this.livePreviewSampling);
        const cands = smp.candidates
          .slice(0, 8)
          .map((c, idx) => {
            const filt = c.filtered_by;
            const barPct = filt
              ? Math.round((c.pre_prob ?? c.raw_prob) * 100)
              : Math.round(c.prob * 100);
            const rawPct = Math.round(c.raw_prob * 100);
            const tag = filt
              ? `<span style="color:#fb7185;font-size:9.5px;">✕${filt}</span>`
              : `${(c.prob * 100).toFixed(1)}%${c.rep_penalized ? ' ↺' : ''}`;
            return `
              <div class="mini-bar-row" style="${filt ? 'opacity:0.6;' : ''}">
                <span style="width:94px;font-family:var(--font-mono);color:${c.is_chosen ? '#fde047' : filt ? '#fda4af' : '#cbd5e1'};overflow:hidden;text-overflow:ellipsis;">
                  #${idx + 1} ${this.escapeHtml(c.display)}
                </span>
                <div class="mini-bar-track" style="position:relative;">
                  <div style="position:absolute;inset:0 auto 0 0;width:${rawPct}%;background:rgba(56,189,248,0.38);"></div>
                  <div class="mini-bar-fill" style="position:relative;width:${barPct}%;background:${filt ? '#881337' : '#f43f5e'};"></div>
                </div>
                <span style="width:74px;text-align:right;font-family:var(--font-mono);font-size:10.5px;">${tag} <span style="color:#38bdf8;font-size:9.5px;">(${rawPct}%)</span></span>
              </div>
            `;
          })
          .join('');

        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>${isPrev ? '⚡ Предпросмотр фильтров' : 'Фильтры выборки'} · H = ${smp.entropy.toFixed(2)}</span></div>
            <div class="metrics-inline" style="margin-bottom:8px;">
              <div class="metric-pair"><span class="metric-k">Temp / Top-K</span><span class="metric-v">${smp.temperature} / ${smp.top_k}</span></div>
              <div class="metric-pair"><span class="metric-k">Top-P / Min-P</span><span class="metric-v">${(smp.top_p ?? 1).toFixed(2)} / ${(smp.min_p ?? 0).toFixed(2)}</span></div>
              <div class="metric-pair"><span class="metric-k">Rep.Pen / Выжило</span><span class="metric-v">${(smp.repetition_penalty ?? 1).toFixed(2)}× / ${smp.kept_count ?? smp.candidates.length}</span></div>
            </div>
            <div style="font-size:10px;color:#94a3b8;margin-bottom:5px;">Справа в скобках <span style="color:#38bdf8;">(XX%)</span> — сырой шанс модели до Temperature</div>
            ${cands}
          </div>
        `;
      } else if (this.inspected.kind === 'rope') {
        const theta = this.info.model_config.rope_theta ?? 10_000_000;
        const rows = step.sequence_tokens
          .slice(-10)
          .map((t) => {
            const fDeg = Math.round((((t.rope_fast ?? 0) * 180) / Math.PI) % 360);
            const mDeg = Math.round((((t.rope_mid ?? 0) * 180) / Math.PI) % 360);
            return `
              <div class="mini-bar-row">
                <span style="width:42px;font-family:var(--font-mono);color:#64748b;">p=${t.raw_pos ?? t.pos}</span>
                <span style="width:74px;font-family:var(--font-mono);color:#7dd3fc;overflow:hidden;text-overflow:ellipsis;">${this.escapeHtml(t.display)}</span>
                <span style="flex:1;font-family:var(--font-mono);font-size:10.5px;color:#38bdf8;">fast ${fDeg}°</span>
                <span style="font-family:var(--font-mono);font-size:10.5px;color:#a78bfa;">mid ${mDeg}°</span>
              </div>
            `;
          })
          .join('');
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Фазовые углы RoPE (θ = ${theta.toLocaleString('ru-RU')})</span></div>
            ${rows}
          </div>
        `;
      } else if (this.inspected.kind === 'gqa') {
        const gqa = layerObj.attention.gqa;
        if (gqa) {
          const kvBars = gqa.kv_group_weights
            .map((w, gi) => {
              const fPos = gqa.kv_focus_pos[gi] ?? 0;
              const fTok = step.sequence_tokens[fPos]?.display ?? '…';
              return `
                <div class="mini-bar-row">
                  <span style="width:72px;font-family:var(--font-mono);color:#5eead4;">KV${gi + 1} (×${gqa.q_per_kv}Q)</span>
                  <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.round(w * 100)}%;background:#2dd4bf;"></div></div>
                  <span style="width:68px;text-align:right;font-family:var(--font-mono);font-size:10.5px;color:#99f6e4;overflow:hidden;text-overflow:ellipsis;">${this.escapeHtml(fTok)}</span>
                </div>
              `;
            })
            .join('');
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>GQA ${gqa.n_q_heads}Q → ${gqa.n_kv_heads}KV · QK-Norm (Слой ${lIdx + 1})</span></div>
              <div class="metrics-inline" style="margin-bottom:8px;">
                <div class="metric-pair"><span class="metric-k">Q RMS (до → после)</span><span class="metric-v" style="color:#38bdf8;">${gqa.q_rms_pre.toFixed(2)} → ${gqa.q_rms_post.toFixed(2)}</span></div>
                <div class="metric-pair"><span class="metric-k">K RMS (до → после)</span><span class="metric-v" style="color:#5eead4;">${gqa.k_rms_pre.toFixed(2)} → ${gqa.k_rms_post.toFixed(2)}</span></div>
                <div class="metric-pair"><span class="metric-k">Экономия KV</span><span class="metric-v">${gqa.q_per_kv}×</span></div>
              </div>
              ${kvBars}
            </div>
          `;
        }
      } else if (this.inspected.kind === 'attn_matrix') {
        const sink = step.attn_sink;
        const cm = step.causal_matrix;
        const sinkBars = sink
          ? sink.layer_sink_shares
              .map((sh, li) => {
                const bos = sink.layer_bos_sinks[li] ?? 0;
                return `
                  <div class="mini-bar-row">
                    <span style="width:42px;font-family:var(--font-mono);color:#fbbf24;">L${li + 1}</span>
                    <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.round(sh * 100)}%;background:#f59e0b;"></div></div>
                    <span style="width:82px;text-align:right;font-family:var(--font-mono);font-size:10.5px;">${Math.round(sh * 100)}% (BOS ${Math.round(bos * 100)}%)</span>
                  </div>
                `;
              })
              .join('')
          : '';
        let matHtml = '';
        if (cm && cm.size > 0) {
          const gridRows = cm.rows
            .map((row, ri) => {
              const cells = row
                .map((w, ci) => {
                  if (ci > ri) {
                    return `<span class="cm-cell masked" title="Маскировано (−∞)"></span>`;
                  }
                  const alpha = Math.min(1, 0.14 + Math.pow(w * 2.4, 0.65) * 0.86);
                  return `<span class="cm-cell" style="background:rgba(56,189,248,${alpha.toFixed(2)});" title="${this.escapeAttr(cm.tokens[ri])} → ${this.escapeAttr(cm.tokens[ci])}: ${Math.round(w * 100)}%"></span>`;
                })
                .join('');
              return `<div class="cm-row"><span class="cm-lbl">${this.escapeHtml(cm.tokens[ri].slice(0, 5))}</span>${cells}</div>`;
            })
            .join('');
          matHtml = `<div class="cm-grid">${gridRows}</div>`;
        }
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>⚓ Attention Sinks (средн. ${Math.round((sink?.mean_sink_share ?? 0) * 100)}%)</span></div>
            ${sinkBars}
            <div class="hud-label" style="margin-top:12px;"><span>Нижнетреугольная Causal Mask (${cm?.size ?? 0}×${cm?.size ?? 0})</span></div>
            ${matHtml}
          </div>
        `;
      } else if (this.inspected.kind === 'expert_atlas') {
        const moe = layerObj.moe;
        const nTot = moe.n_total_experts ?? 128;
        const top8Set = new Set(moe.top8_expert_ids ?? []);
        const top2Set = new Set((moe.top8_expert_ids ?? []).slice(0, 2));
        const hits = moe.expert_hits ?? {};
        let maxH = 1;
        Object.values(hits).forEach((v) => {
          if (v > maxH) maxH = v;
        });
        const cells = Array.from({ length: nTot }, (_, eid) => {
          const h = hits[String(eid)] ?? 0;
          const cls = top2Set.has(eid)
            ? 'atlas-cell top2'
            : top8Set.has(eid)
              ? 'atlas-cell top8'
              : h > 0
                ? 'atlas-cell warm'
                : 'atlas-cell';
          const op = !top8Set.has(eid) && h > 0 ? `style="opacity:${(0.28 + (h / maxH) * 0.72).toFixed(2)};"` : '';
          return `<span class="${cls}" ${op} title="E#${eid} · активен ${h} раз"></span>`;
        }).join('');
        const sw = moe.swiglu;
        const swHtml = sw
          ? `
            <div class="hud-label" style="margin-top:12px;"><span>SwiGLU внутри E#${sw.expert_id} (${sw.d_ff} нейронов)</span></div>
            <div class="metrics-inline" style="margin-bottom:6px;">
              <div class="metric-pair"><span class="metric-k">Вентиль SiLU &gt; 0</span><span class="metric-v" style="color:#fde047;">${sw.gate_open_pct}% (${sw.active_neurons}/${sw.d_ff})</span></div>
              <div class="metric-pair"><span class="metric-k">Сильных нейронов</span><span class="metric-v">${sw.strong_pct}% (${sw.strong_neurons})</span></div>
              <div class="metric-pair"><span class="metric-k">‖gate‖ / ‖up‖</span><span class="metric-v">${sw.gate_norm} / ${sw.up_norm}</span></div>
            </div>
            ${this.renderBarcodeHtml(sw.barcode, '#fb923c')}
          `
          : '';
        const top8Str = (moe.top8_expert_ids ?? [])
          .map((eid, i) => `E#${eid} (${Math.round((moe.top8_probs?.[i] ?? 0) * 100)}%)`)
          .join(' · ');
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Атлас ${nTot} экспертов · Блок ${lIdx + 1} (${moe.unique_experts_used ?? 8}/${nTot})</span></div>
            <div class="atlas-grid-ui">${cells}</div>
            <div style="font-family:var(--font-mono);font-size:10px;color:#fbbf24;margin-top:6px;line-height:1.45;">Top-8: ${top8Str}</div>
            ${swHtml}
          </div>
        `;
      } else if (this.inspected.kind === 'attribution') {
        const rows = step.layers
          .map((ly, li) => {
            const a = ly.attribution;
            if (!a) return '';
            const aPct = Math.round(a.attn_share * 100);
            const mPct = 100 - aPct;
            const aLog = (a.attn_logit >= 0 ? '+' : '') + a.attn_logit.toFixed(2);
            const mLog = (a.moe_logit >= 0 ? '+' : '') + a.moe_logit.toFixed(2);
            return `
              <div style="margin-bottom:7px;">
                <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:10.5px;">
                  <span style="color:#94a3b8;">L${li + 1}</span>
                  <span><span style="color:#38bdf8;">Attn ${aPct}% (${aLog})</span> <span style="color:#475569;">⇄</span> <span style="color:#fb923c;">(${mLog}) ${mPct}% MoE</span></span>
                </div>
                <div class="attr-dual-track">
                  <div class="attr-bar-a" style="width:${aPct}%;"></div>
                  <div class="attr-bar-m" style="width:${mPct}%;"></div>
                </div>
              </div>
            `;
          })
          .join('');
        liveHtml = `
          <div class="insp-section">
            <div class="hud-label"><span>Баланс ‖Δh‖ и Direct Logit Attribution → «${this.escapeHtml(step.sampling.chosen_display)}»</span></div>
            ${rows}
          </div>
        `;
      } else if (this.inspected.kind === 'rag') {
        const rag = step.rag;
        if (rag && rag.active) {
          const lBars = rag.layer_attention
            .map(
              (w, li) => `
              <div class="mini-bar-row">
                <span style="width:42px;font-family:var(--font-mono);color:#d8b4fe;">L${li + 1}</span>
                <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.min(100, Math.round(w * 160))}%;background:#a855f7;"></div></div>
                <span style="width:40px;text-align:right;font-family:var(--font-mono);">${Math.round(w * 100)}%</span>
              </div>
            `,
            )
            .join('');
          const topW = rag.top_attended_tokens.map((tw) => `«${this.escapeHtml(tw.display)}»`).join(', ');
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Заземление на документе RAG (${rag.tokens} ток · ${Math.round(rag.mean_attention * 100)}%)</span></div>
              <div style="font-size:11px;color:#e9d5ff;margin-bottom:8px;padding-left:8px;border-left:2px solid #a855f7;">${this.escapeHtml(rag.preview)}</div>
              ${topW ? `<div style="font-family:var(--font-mono);font-size:10.5px;color:#fbbf24;margin-bottom:8px;">↳ Главные факты: ${topW}</div>` : ''}
              ${lBars}
            </div>
          `;
        } else {
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Документ RAG не задан</span></div>
              <p class="insp-text">Откройте раздел <strong>«System Prompt и RAG»</strong> слева и нажмите <strong>«★ Тест-факт»</strong>, чтобы подать выдуманный факт и увидеть, как колонна RAG заземляет ответ лучами внимания.</p>
            </div>
          `;
        }
      } else if (this.inspected.kind === 'loop_core') {
        const lc = step.loop_core;
        if (lc && lc.active) {
          const passCards = lc.passes
            .map((p) => {
              const t3 = p.top3
                .map((x) => `${this.escapeHtml(x.display)} (${Math.round(x.prob * 100)}%)`)
                .join(' · ');
              const exps = p.top_experts.map((id) => `E#${id}`).join(', ');
              return `
                <div class="loop-pass-card">
                  <div class="loop-pass-head">
                    <span style="color:#f0abfc;font-weight:700;">Проход ${p.pass_idx}/${lc.num_passes}${p.pass_idx > 1 ? ' ⟳' : ''}</span>
                    <span style="color:#67e8f9;font-size:10px;">
                      ${p.pass_idx > 1 ? `MsgGate Δ${Math.round(p.msg_gate_delta * 100)}% · сдвиг ${Math.round(p.shift_from_prev * 100)}%` : 'Первый проход ядра'}
                    </span>
                  </div>
                  <div style="font-family:var(--font-mono);font-size:11px;color:#fef08a;margin-top:3px;">
                    Logit Lens: ${t3 || '…'}
                  </div>
                  <div style="font-family:var(--font-mono);font-size:10px;color:#94a3b8;margin-top:2px;">
                    Эксперты: ${exps} · ‖h‖ = ${p.state_norm}
                  </div>
                </div>
              `;
            })
            .join('');
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Циклическое ядро Inkling-2-Mini (L${lc.core_range[0]}–L${lc.core_range[1]} × ${lc.num_passes})</span></div>
              <div class="metrics-inline" style="margin-bottom:8px;">
                <div class="metric-pair"><span class="metric-k">Физ. → Лог. слои</span><span class="metric-v" style="color:#f0abfc;">${lc.physical_layers} → ${lc.logical_layers}</span></div>
                <div class="metric-pair"><span class="metric-k">Веса / Акт. → Выч.</span><span class="metric-v">${lc.stored_params_b}B / ${lc.active_unique_b}B→${lc.effective_compute_b}B</span></div>
                <div class="metric-pair"><span class="metric-k">Гибрид SWA</span><span class="metric-v">${lc.sliding_window_size} / 1M</span></div>
              </div>
              <div class="hud-label"><span>Эволюция мысли за 3 прохода по общим весам</span></div>
              ${passCards}
            </div>
          `;
        } else {
          liveHtml = `
            <div class="insp-section">
              <div class="hud-label"><span>Циклическое ядро активно в Inkling-2-Mini</span></div>
              <p class="insp-text">Переключите модель на <strong>Inkling-2-Mini</strong> в верхней панели, чтобы увидеть живую 3D-арку циклов <code>Pass 1 → 2 → 3</code> и реальные замеры <code>MessageGate</code>!</p>
            </div>
          `;
        }
      }

      if (!this.inspected.kind.startsWith('param_')) {
        liveHtml += `
          <div class="insp-section">
            <div class="hud-label"><span>Живой тензор [${tStats.shape.join(' × ')}]</span></div>
            ${this.renderBarcodeHtml(stage.active_barcode, stageThermal)}
            <div class="metrics-inline">
              <div class="metric-pair"><span class="metric-k">L2 Норма</span><span class="metric-v">${tStats.norm}</span></div>
              <div class="metric-pair"><span class="metric-k">Диапазон</span><span class="metric-v">${tStats.min} … ${tStats.max}</span></div>
              <div class="metric-pair"><span class="metric-k">Mean / Std</span><span class="metric-v">${tStats.mean} / ${tStats.std}</span></div>
            </div>
          </div>
        `;
      }
    } else if (this.inspected.kind.startsWith('param_')) {
      const pKey = this.inspected.kind as SliderParamKey;
      liveHtml = `
        <div class="insp-section">
          <div class="hud-label"><span>Текущее значение регулятора</span></div>
          <div style="font-family:var(--font-mono);font-size:16px;color:#fde047;margin-top:4px;">
            ${this.escapeHtml(this.getSliderValBadge(pKey))}
          </div>
        </div>
      `;
    }

    const watchHtml = kItem.what_to_watch
      ? `
        <div class="insp-section">
          <div class="hud-label"><span style="color:#fbbf24;">На что смотреть / Примеры</span></div>
          <p class="insp-text" style="font-size:11.5px;color:#e2e8f0;">${this.escapeHtml(kItem.what_to_watch)}</p>
        </div>
      `
      : '';

    this.inspectorBodyEl.innerHTML = `
      <div class="hud-block">
        <div class="insp-title" style="color:${stageThermal};">${this.escapeHtml(this.inspected.label || kItem.title)}</div>
        <div class="insp-term">${this.escapeHtml(kItem.term)}</div>

        <div class="hud-label"><span>Суть простыми словами</span></div>
        <p class="insp-text">${this.escapeHtml(kItem.simple)}</p>

        <div class="insp-section">
          <div class="hud-label"><span>Математика и устройство</span></div>
          <p class="insp-text" style="font-size:12px;">${this.escapeHtml(kItem.technical)}</p>
          <div class="formula-line">${this.escapeHtml(kItem.formula)}</div>
        </div>

        ${watchHtml}
        ${liveHtml}
      </div>
    `;
    if (this.inspectorExpandBtnEl && this.inspectorCollapsed) {
      this.inspectorExpandBtnEl.title = `Показать подсказки (${this.inspected.label || kItem.title})`;
    }
  }

  private buildAgentTimelineBarHtml(): string {
    if (this.agentTimeline.length === 0) return '';
    const pills = this.agentTimeline
      .slice(-14)
      .map((st) => {
        const realIdx = this.agentTimeline.indexOf(st);
        const sel = realIdx === this.selectedTimelineIdx;
        const roleCls = st.role === 'reviewer' ? 'rev' : 'cod';
        const roleShort = st.role === 'reviewer' ? 'Р' : 'К';
        return `
          <button
            class="ag-tl-pill ${roleCls} ${st.ok ? 'ok' : 'err'} ${sel ? 'active' : ''}"
            data-ag-step="${realIdx}"
            title="${this.escapeAttr(`${st.role === 'reviewer' ? 'Ревьюер' : 'Кодер'} · ${st.title}${st.detail ? ' — ' + st.detail : ''}`)}"
          >
            <span class="ag-tl-role">${roleShort}${st.id}</span>
            <span>${this.escapeHtml(st.title.slice(0, 26))}</span>
          </button>
        `;
      })
      .join('<span class="ag-tl-arrow">→</span>');
    return `
      <div class="agent-timeline-bar">
        <span class="ag-tl-head">АГЕНТЫ</span>
        <div class="ag-tl-scroll">${pills}</div>
      </div>
    `;
  }

  private bindAgentTimelineEvents(): void {
    this.bottomTimelineEl.querySelectorAll<HTMLButtonElement>('[data-ag-step]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = parseInt(btn.dataset.agStep || '-1', 10);
        if (idx >= 0) this.replayAgentStepIn3D(idx);
      });
    });
  }

  private renderBottomDock(): void {
    const agentBarHtml = this.buildAgentTimelineBarHtml();
    if (!this.trace || this.trace.steps.length === 0) {
      if (this.isGenerating) {
        const promptItems = (this.trace?.tokenization.tokens ?? [])
          .map(
            (t) =>
              `<span class="tok-item">${this.escapeHtml(t.display)}<span class="tok-id">${t.id}</span></span>`,
          )
          .join('');
        this.bottomTimelineEl.innerHTML = `
          ${agentBarHtml}
          ${promptItems ? `<div class="token-strip">${promptItems}</div>` : ''}
          <div style="font-size:12px;color:#38bdf8;font-family:var(--font-mono);padding:4px 0;">
            ⚡ ${this.escapeHtml(this.formatLiveGenTimerText())}
          </div>
        `;
        this.bindAgentTimelineEvents();
      } else if (agentBarHtml) {
        this.bottomTimelineEl.innerHTML = `
          ${agentBarHtml}
          <div style="font-size:11px;color:var(--text-dim);font-family:var(--font-mono);padding-top:3px;">
            Кликните по любому шагу агента выше или по 3D-капсуле Кодера / Ревьюера / Инструмента для инспекции.
          </div>
        `;
        this.bindAgentTimelineEvents();
      } else {
        this.bottomTimelineEl.innerHTML = `<div style="font-size:12px;color:var(--text-dim);font-family:var(--font-mono);">Введите первый вопрос в 3D-поле PROMPT &gt; — слова сразу превратятся в токены, а диалог начнёт формировать 3D-память KV-Cache.</div>`;
      }
      return;
    }

    const promptToks = this.trace.tokenization.tokens;
    const genToks = this.trace.generated_tokens;
    const step = this.trace.steps[this.currentStepIdx];
    const stage = step.micro_stages[this.currentStageIdx];
    const totalStages = step.micro_stages.length;
    const thermalProgress = (this.currentStageIdx + this.subPhase) / Math.max(1, totalStages);
    const stageColor = getThermalHex(this.currentStageIdx / Math.max(1, totalStages - 1));

    const promptItems = promptToks
      .map(
        (t) => `
        <span class="tok-item" data-ppos="${t.pos}">
          ${this.escapeHtml(t.display.replace('▁', '␣'))}<span class="tok-id">${t.id}</span>
        </span>
      `,
      )
      .join('');

    const genItems = genToks
      .map((disp, gIdx) => {
        const tid = this.trace!.generated_token_ids[gIdx];
        const isCur = gIdx === this.currentStepIdx;
        const stObj = this.trace!.steps[gIdx];
        const runnerUp = stObj?.sampling?.candidates?.[1]?.raw_prob ?? 0;
        const isDisputed = runnerUp >= 0.12;
        return `
          <span class="tok-item gen ${isCur ? 'current' : ''} ${isDisputed ? 'disputed' : ''}" data-gstep="${gIdx}" title="${isDisputed ? `Спорный выбор: альтернатива #2 имела ${Math.round(runnerUp * 100)}% до T` : ''}">
            ${this.escapeHtml(disp)}<span class="tok-id">${tid}</span>
          </span>
        `;
      })
      .join('');

    let xrayHtml = '';
    if (this.showXRayDrawer) {
      const moeIndices = step.micro_stages
        .map((ms, idx) => (ms.kind === 'embed' || ms.kind === 'moe' ? idx : -1))
        .filter((i) => i >= 0);
      const seqSlice = step.sequence_tokens.slice(-8);

      const headerCols = seqSlice
        .map((t) => `<th>[${t.pos}] ${this.escapeHtml(t.display)}</th>`)
        .join('');

      const bodyRows = moeIndices
        .map((sIdx) => {
          const ms = step.micro_stages[sIdx];
          const rowHex = getThermalHex(sIdx / Math.max(1, totalStages - 1));
          const hasFaultHere = Boolean(ms.fault);
          const cols = seqSlice
            .map((t) => {
              const cell = ms.logit_lens.seq_tokens[t.pos];
              if (!cell) return '<td>—</td>';
              const isLastCol = t.pos === step.sequence_tokens.length - 1;
              const cls =
                isLastCol && hasFaultHere
                  ? 'xray-cell-fault'
                  : isLastCol && cell.pred_prob > 0.5
                    ? 'xray-cell-strong'
                    : '';
              return `<td class="${cls}">${this.escapeHtml(cell.pred_display)} <span style="opacity:0.55;">${Math.round(cell.pred_prob * 100)}%</span></td>`;
            })
            .join('');
          const rowName = ms.kind === 'embed' ? 'Embed (Cold)' : `Слой ${ms.layer_idx + 1}`;
          return `<tr><th style="color:${rowHex};">${rowName}</th>${cols}</tr>`;
        })
        .join('');

      xrayHtml = `
        <div class="xray-drawer">
          <table class="xray-table">
            <thead><tr><th>Уровень \\ Токен</th>${headerCols}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
      `;
    }

    const slowDesc = this.slowMotion ? getSlowMoSubDescription(stage, this.subPhase) : '';

    this.bottomTimelineEl.innerHTML = `
      ${agentBarHtml}
      <div class="token-strip">
        ${promptItems}
        <span style="color:var(--warm-amber);font-family:var(--font-mono);">→</span>
        ${genItems || '<span class="tok-item current">&lt;eos&gt;</span>'}
      </div>

      <div class="thermal-bar-wrap" id="thermal-bar" title="Кликните для перехода к любому этапу от холодного входа к горячему выходу">
        <div class="thermal-bar-fill" style="width:${Math.min(100, Math.round(thermalProgress * 100))}%;"></div>
      </div>

      <div class="playback-row">
        <div class="playback-btns">
          <button class="text-btn" id="pb-prev-tok" title="Предыдущий токен">⏮</button>
          <button class="text-btn" id="pb-prev-stage" title="Этап назад">◀</button>
          <button class="btn-primary" id="pb-play" style="min-width:82px;">
            ${this.isPlaying ? '⏸ Пауза' : '▶ Поток'}
          </button>
          <button class="text-btn" id="pb-next-stage" title="Этап вперёд">▶</button>
          <button class="text-btn" id="pb-next-tok" title="Следующий токен">⏭</button>
        </div>

        <div class="stage-center-info">
          <div class="stage-headline">
            <span>
              Токен <strong>${this.currentStepIdx + 1}/${this.trace.steps.length}</strong> («${this.escapeHtml(step.sampling.chosen_display)}») ·
              <strong style="color:${stageColor};">${this.escapeHtml(stage.title)}</strong>
            </span>
            <span style="font-family:var(--font-mono);color:var(--text-dim);font-size:11px;">
              Этап ${this.currentStageIdx + 1}/${totalStages}
            </span>
          </div>
          ${
            this.slowMotion
              ? `<div class="slowmo-detail-line" id="slowmo-live-desc">${this.escapeHtml(slowDesc)}</div>`
              : ''
          }
        </div>

        <div class="playback-btns">
          <button class="top-action-btn" id="pb-disputed" title="Перейти к токену с максимальной борьбой между столбцами #1..#8" style="color:#fde047;border-color:rgba(250,204,21,0.38);">
            ⚡ Спорный шаг
          </button>
          <button class="btn-slowmo ${this.slowMotion ? 'on' : ''}" id="pb-slowmo" title="Подробная замедленная физика внутри каждого слоя">
            ✦ Slow Motion
          </button>
          <button class="text-btn ${!this.slowMotion && this.playSpeed === 1 ? 'active' : ''}" data-spd="1">1×</button>
          <button class="text-btn ${!this.slowMotion && this.playSpeed === 2 ? 'active' : ''}" data-spd="2">2×</button>
        </div>
      </div>

      ${xrayHtml}
    `;

    this.bindAgentTimelineEvents();
    this.bottomTimelineEl.querySelectorAll<HTMLElement>('[data-gstep]').forEach((el) => {
      el.addEventListener('click', () => {
        this.followLiveStream = false;
        this.currentStepIdx = parseInt(el.dataset.gstep!, 10);
        this.currentStageIdx = this.trace!.steps[this.currentStepIdx].micro_stages.length - 1;
        this.subPhase = 0.5;
        this.isPlaying = false;
        this.syncSceneToPlayback();
        this.renderBottomDock();
        this.renderInspector();
      });
    });

    this.bottomTimelineEl.querySelectorAll<HTMLElement>('[data-ppos]').forEach((el) => {
      el.addEventListener('click', () => {
        this.followLiveStream = false;
        const pos = parseInt(el.dataset.ppos!, 10);
        this.isPlaying = false;
        this.userPinnedInspector = true;
        this.inspected = { kind: 'embedding', tokenPos: pos, label: `Токен [${pos}]` };
        this.renderBottomDock();
        this.renderInspector();
      });
    });

    document.getElementById('thermal-bar')?.addEventListener('click', (e) => {
      this.followLiveStream = false;
      const bar = e.currentTarget as HTMLElement;
      const rect = bar.getBoundingClientRect();
      const frac = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
      this.currentStageIdx = Math.floor(frac * totalStages);
      this.subPhase = (frac * totalStages) % 1.0;
      this.isPlaying = false;
      this.syncSceneToPlayback();
      if (this.slowMotion) {
        const st = step.micro_stages[this.currentStageIdx];
        this.scene.updateSlowMoSubPhase(this.subPhase, getSlowMoSubDescription(st, this.subPhase));
      }
      this.renderBottomDock();
      this.renderInspector();
    });

    document.getElementById('pb-disputed')?.addEventListener('click', () => {
      this.jumpToDisputedStep();
    });

    document.getElementById('pb-slowmo')?.addEventListener('click', () => {
      this.slowMotion = !this.slowMotion;
      this.scene.setSlowMotion(this.slowMotion);
      if (this.slowMotion) {
        this.followLiveStream = false;
        this.isPlaying = true;
      }
      this.syncSceneToPlayback();
      this.renderBottomDock();
    });

    document.getElementById('pb-play')?.addEventListener('click', () => {
      this.followLiveStream = false;
      if (!this.isPlaying && this.trace) {
        const lastStep = this.trace.steps.length - 1;
        const lastStage = this.trace.steps[lastStep].micro_stages.length - 1;
        if (this.currentStepIdx === lastStep && this.currentStageIdx === lastStage) {
          this.currentStepIdx = 0;
          this.currentStageIdx = 0;
          this.subPhase = 0;
        }
      }
      this.isPlaying = !this.isPlaying;
      this.renderBottomDock();
    });

    document.getElementById('pb-prev-stage')?.addEventListener('click', () => {
      this.isPlaying = false;
      this.subPhase = 0.5;
      if (this.currentStageIdx > 0) {
        this.currentStageIdx--;
      } else if (this.currentStepIdx > 0) {
        this.currentStepIdx--;
        this.currentStageIdx = this.trace!.steps[this.currentStepIdx].micro_stages.length - 1;
      }
      this.syncSceneToPlayback();
      this.renderBottomDock();
      this.renderInspector();
    });

    document.getElementById('pb-next-stage')?.addEventListener('click', () => {
      this.isPlaying = false;
      this.subPhase = 0.5;
      const curStep = this.trace!.steps[this.currentStepIdx];
      if (this.currentStageIdx < curStep.micro_stages.length - 1) {
        this.currentStageIdx++;
      } else if (this.currentStepIdx < this.trace!.steps.length - 1) {
        this.currentStepIdx++;
        this.currentStageIdx = 0;
      }
      this.syncSceneToPlayback();
      this.renderBottomDock();
      this.renderInspector();
    });

    document.getElementById('pb-prev-tok')?.addEventListener('click', () => {
      this.isPlaying = false;
      if (this.currentStepIdx > 0) this.currentStepIdx--;
      this.currentStageIdx = this.trace!.steps[this.currentStepIdx].micro_stages.length - 1;
      this.syncSceneToPlayback();
      this.renderBottomDock();
      this.renderInspector();
    });

    document.getElementById('pb-next-tok')?.addEventListener('click', () => {
      this.isPlaying = false;
      if (this.currentStepIdx < this.trace!.steps.length - 1) this.currentStepIdx++;
      this.currentStageIdx = this.trace!.steps[this.currentStepIdx].micro_stages.length - 1;
      this.syncSceneToPlayback();
      this.renderBottomDock();
      this.renderInspector();
    });

    this.bottomTimelineEl.querySelectorAll<HTMLButtonElement>('[data-spd]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.slowMotion = false;
        this.scene.setSlowMotion(false);
        this.playSpeed = parseFloat(btn.dataset.spd!);
        this.renderBottomDock();
      });
    });
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private escapeAttr(str: string): string {
    return this.escapeHtml(str).replace(/'/g, '&#39;');
  }
}
