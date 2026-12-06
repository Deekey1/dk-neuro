import { tr } from '../i18n/i18n';
import {
  createSandboxSession,
  deleteSandboxFile,
  listSandboxFiles,
  resolveArtifactUrl,
  saveSandboxFile,
  stopSandboxRun,
  streamSandboxRun,
} from '../api';
import type {
  SandboxArtifact,
  SandboxCapabilities,
  SandboxFileInfo,
  SandboxRuntime,
} from '../types';

export interface PatchHunk {
  search: string;
  replace: string;
}

export interface PatchApplyResult {
  applied: number;
  failed: number;
  addedLines: number;
  removedLines: number;
  firstChangedLine: number;
}

export interface PreviewCanvasStats {
  id: string;
  width: number;
  height: number;
  cssWidth: number;
  cssHeight: number;
  nonBgPct: number;
  distinctColors: number;
  meanLuma: number;
}

export interface PreviewProbeTelemetry {
  viewport: { width: number; height: number };
  rafFrames: number;
  canvases: PreviewCanvasStats[];
  controls: string[];
  bodyText: string;
  screenshotDataUrl?: string | null;
}

export interface SandboxRunSummary {
  ok: boolean;
  exitCode: number;
  errorSummary: string;
  stdout: string;
  consoleLogs?: string;
  artifactsCount: number;
  artifactPaths?: string[];
  durationMs: number;
  runtime: SandboxRuntime;
  aborted?: boolean;
  telemetry?: PreviewProbeTelemetry | null;
  screenshotDataUrl?: string | null;
}

export type AutoFixStatusKind = 'testing' | 'fixing' | 'passed' | 'failed';

export interface CodeStudioCallbacks {
  onRequestFixWithLLM: (code: string, filename: string, runtime: SandboxRuntime, errorLog: string) => void;
  onActiveFileChanged?: (filename: string, runtime: SandboxRuntime) => void;
  onToggleMultiAgent?: (enabled: boolean) => void;
  onToggle3DSplit?: (enabled: boolean) => void;
}

interface ConsoleEntry {
  kind: 'stdout' | 'stderr' | 'sys';
  text: string;
}

/**
 * Isolated Coding Studio & Execution Sandbox Panel.
 * Supports:
 * - Python 3 (numpy, matplotlib auto-plot capture, pillow) inside macOS Seatbelt
 * - HTML / CSS / JS / Canvas / SVG / Three.js (offline local vendor importmap) in sandboxed iframe
 * - Node.js inside macOS Seatbelt
 * - Rust (rustc -O compile & run) inside macOS Seatbelt
 */
export class CodeStudioPanel {
  private hostEl: HTMLElement;
  private callbacks: CodeStudioCallbacks;

  private sessionId: string | null = null;
  private capabilities: SandboxCapabilities = {
    python: true,
    node: true,
    rust: false,
    seatbelt: true,
    threejs_local: true,
  };
  private runtime: SandboxRuntime = 'python';
  private files: SandboxFileInfo[] = [];
  private activePath = 'main.py';
  private editorContent = '';
  private isDirty = false;
  private isRunning = false;
  private runAbortCtrl: AbortController | null = null;
  private lastExitCode: number | null = null;
  private lastDurationMs: number | null = null;
  private lastErrorLog = '';
  private consoleEntries: ConsoleEntry[] = [];
  private artifacts: SandboxArtifact[] = [];
  private iframeHtmlDoc: string | null = null;
  private artifactHtmlDoc: string | null = null;
  private artifactHtmlPath = '';
  private iframeMsgBound = false;
  private iframeRunSeq = 0;
  private activeIframeRunToken = 0;
  private iframeCapturedErrors: string[] = [];
  private iframeCapturedLogs: string[] = [];
  private iframeWaitTimer: number | null = null;
  private pendingProbeResolve: ((probe: PreviewProbeTelemetry | null) => void) | null = null;
  private lastPreviewTelemetry: PreviewProbeTelemetry | null = null;
  private autoFixEnabled = true;
  private multiAgentEnabled = true;
  private split3DEnabled = false;
  private autoFixStatus: { kind: AutoFixStatusKind; text: string } | null = null;
  private undoStack: Array<{ path: string; prevCode: string; label: string }> = [];
  private patchBannerText = '';
  private patchFlashTimer: number | null = null;
  private isStreamingIntoEditor = false;
  private streamingFilePath = '';
  private streamingAutoScroll = true;
  private streamingLineCount = 1;

  constructor(hostEl: HTMLElement, callbacks: CodeStudioCallbacks) {
    this.hostEl = hostEl;
    this.callbacks = callbacks;
    this.bindIframeMessageBridge();
  }

  public isInitialized(): boolean {
    return this.sessionId !== null;
  }

  public isCurrentlyRunning(): boolean {
    return this.isRunning;
  }

  public isAutoFixEnabled(): boolean {
    return this.autoFixEnabled;
  }

  public isMultiAgentEnabled(): boolean {
    return this.multiAgentEnabled;
  }

  public isSplit3DEnabled(): boolean {
    return this.split3DEnabled;
  }

  public setAgentControls(multiAgent: boolean, split3D: boolean): void {
    this.multiAgentEnabled = multiAgent;
    this.split3DEnabled = split3D;
    if (this.sessionId) this.render();
  }

  public getRuntime(): SandboxRuntime {
    return this.runtime;
  }

  public getFileNames(): string[] {
    return this.files.filter((f) => !f.is_binary).map((f) => f.path);
  }

  public isEditorStreaming(): boolean {
    return this.isStreamingIntoEditor;
  }

  public pickNewFilename(runtime: SandboxRuntime, promptHint = '', explicitName = ''): string {
    const extMap: Record<SandboxRuntime, string> = {
      web: '.html',
      python: '.py',
      node: '.js',
      rust: '.rs',
    };
    const ext = extMap[runtime] || '.txt';
    const existing = new Set(this.files.map((f) => f.path.toLowerCase()));

    const sanitizeBase = (raw: string): string => {
      const cleaned = raw
        .trim()
        .replace(/^.*[/\\]/, '')
        .replace(/\.[a-zA-Z0-9]+$/, '')
        .replace(/[^a-zA-Z0-9_-]+/g, '_')
        .replace(/^_+|_+$/g, '')
        .slice(0, 32);
      return cleaned;
    };

    let base = sanitizeBase(explicitName);
    if (!base) {
      const low = promptHint.toLowerCase();
      const kwMap: Array<[RegExp, string]> = [
        [/жидк|fluid|вода|water|дым|smoke/i, 'fluid_sim'],
        [/солнеч|планет|solar|orbit/i, 'solar_system'],
        [/галакт|звезд|galaxy|star|частиц|particle/i, 'particles'],
        [/фрактал|мандельб|fractal|mandelbrot|дерев|tree/i, 'fractal'],
        [/рейтрейс|сфер|raytrac|sphere/i, 'raytracer'],
        [/лоренц|аттракт|lorenz|attractor/i, 'lorenz'],
        [/змейк|snake/i, 'snake_game'],
        [/тетрис|tetris/i, 'tetris'],
        [/пинг|понг|pong|арканоид|breakout/i, 'arcade_game'],
        [/шар|физик|ball|physics|маятник|pendulum/i, 'physics_sim'],
        [/граф|дейкстр|dijkstra|graph|лабиринт|maze/i, 'graph_algo'],
        [/сорт|sort|фибонач|fib|прост|prime/i, 'algorithm'],
        [/график|диаграмм|chart|plot|поверхн|surface/i, 'chart'],
        [/час|clock|таймер|timer/i, 'clock'],
        [/калькул|calc/i, 'calculator'],
        [/игр|game/i, 'game'],
        [/3d|three|куб|cube|сцен|scene/i, 'scene_3d'],
      ];
      for (const [rx, slug] of kwMap) {
        if (rx.test(low)) {
          base = slug;
          break;
        }
      }
    }
    if (!base) {
      base = runtime === 'web' ? 'app' : runtime === 'rust' ? 'program' : 'script';
    }

    let candidate = `${base}${ext}`;
    if (!existing.has(candidate.toLowerCase())) return candidate;
    for (let i = 2; i < 99; i++) {
      candidate = `${base}_${i}${ext}`;
      if (!existing.has(candidate.toLowerCase())) return candidate;
    }
    return `${base}_${Date.now() % 1000}${ext}`;
  }

  public async beginLiveCodeTab(
    filename: string,
    runtime: SandboxRuntime,
    reuseExisting = false,
  ): Promise<string> {
    if (!this.sessionId) {
      await this.ensureInitialized(runtime, false);
    }
    if (!this.sessionId) return filename;

    if (this.isDirty && this.activePath) {
      await this.saveCurrentFile();
    }

    let targetName = filename;
    const existing = this.files.find((f) => f.path === targetName);
    if (existing && reuseExisting) {
      if (this.editorContent) {
        this.pushUndo(targetName, this.editorContent, 'перезапись (авто-фикс)');
      }
      existing.content = '';
      existing.size = 0;
    } else {
      if (existing) {
        targetName = this.pickNewFilename(runtime, '', filename);
      }
      this.files.push({ path: targetName, size: 0, is_binary: false, content: '' });
    }

    this.runtime = runtime;
    this.activePath = targetName;
    this.editorContent = '';
    this.isDirty = true;
    this.isStreamingIntoEditor = true;
    this.streamingFilePath = targetName;
    this.streamingAutoScroll = true;
    this.streamingLineCount = 1;
    this.patchBannerText = '';
    this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
    this.render();
    return targetName;
  }

  public updateLiveStreamingCode(code: string, rateHint = ''): void {
    if (!this.isStreamingIntoEditor) return;
    this.editorContent = code;
    const f = this.files.find((x) => x.path === this.activePath);
    if (f) f.content = code;

    const ta = document.getElementById('cs-textarea') as HTMLTextAreaElement | null;
    const gut = document.getElementById('cs-gutter');
    const stEl = document.getElementById('cs-stream-status');

    const lineCount = Math.max(1, code.split('\n').length);
    if (ta) {
      ta.value = code;
      if (this.streamingAutoScroll) {
        ta.scrollTop = ta.scrollHeight;
        if (gut) gut.scrollTop = ta.scrollTop;
      }
    }
    if (gut && lineCount !== this.streamingLineCount) {
      this.streamingLineCount = lineCount;
      gut.textContent = Array.from({ length: lineCount }, (_, i) => i + 1).join('\n');
    }
    if (stEl) {
      stEl.textContent = `✎ Пишет в ${this.streamingFilePath} · ${lineCount} стр.${rateHint ? ` · ${rateHint}` : ''}`;
    }
  }

  public async finishLiveCodeTab(finalCode: string, explicitNameHint = ''): Promise<string> {
    if (!this.sessionId) {
      this.isStreamingIntoEditor = false;
      return this.activePath;
    }

    let finalPath = this.activePath;
    if (explicitNameHint) {
      const betterName = this.pickNewFilename(this.runtime, '', explicitNameHint);
      if (betterName && betterName !== this.activePath) {
        const curEntry = this.files.find((x) => x.path === this.activePath);
        if (curEntry) curEntry.path = betterName;
        finalPath = betterName;
        this.activePath = betterName;
      }
    }

    this.isStreamingIntoEditor = false;
    this.streamingFilePath = '';
    this.editorContent = finalCode;
    this.isDirty = false;
    const lines = Math.max(1, finalCode.split('\n').length);
    this.patchBannerText = `✦ Создана вкладка ${finalPath} (${lines} стр.)`;

    await saveSandboxFile(this.sessionId, finalPath, finalCode);
    const listed = await listSandboxFiles(this.sessionId);
    this.files = listed.files;
    this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
    this.render();
    this.flashPatchedEditor();
    return finalPath;
  }

  public async abortLiveCodeStream(): Promise<void> {
    if (!this.isStreamingIntoEditor) return;
    this.isStreamingIntoEditor = false;
    this.streamingFilePath = '';
    if (this.sessionId && this.activePath && this.editorContent.trim()) {
      await saveSandboxFile(this.sessionId, this.activePath, this.editorContent).catch(() => {});
      const listed = await listSandboxFiles(this.sessionId).catch(() => null);
      if (listed) this.files = listed.files;
      this.isDirty = false;
    }
    this.render();
  }

  public async focusFileTab(path: string): Promise<void> {
    if (!this.sessionId) return;
    if (path === this.activePath) {
      this.render();
      return;
    }
    await this.saveCurrentFile();
    const found = this.files.find((f) => f.path === path && !f.is_binary);
    if (!found) return;
    this.activePath = found.path;
    this.editorContent = found.content || '';
    this.runtime = this.inferRuntime(found.path, this.runtime);
    this.isDirty = false;
    this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
    this.render();
  }

  private getFileContentByPath(path?: string): { path: string; content: string } | null {
    const target = (path || this.activePath || '').trim();
    if (!target) return null;
    if (target === this.activePath) {
      return { path: this.activePath, content: this.editorContent };
    }
    const found = this.files.find((f) => !f.is_binary && f.path === target);
    if (!found) return null;
    return { path: found.path, content: found.content || '' };
  }

  public formatTelemetrySummary(probe: PreviewProbeTelemetry | null | undefined): string {
    if (!probe) return 'Превью ещё не запускалось.';
    const parts: string[] = [
      `Viewport: ${probe.viewport.width}×${probe.viewport.height}`,
      `RAF-кадров за ~1с: ${probe.rafFrames}`,
    ];
    if (probe.canvases.length > 0) {
      for (const c of probe.canvases) {
        const blankFlag =
          c.width === 0 || c.height === 0
            ? '⚠ НУЛЕВОЙ РАЗМЕР!'
            : c.nonBgPct < 0.3 && c.distinctColors <= 2
              ? '⚠ ПОЧТИ ПУСТОЙ/ОДНОТОННЫЙ!'
              : '✓ отрисовка активна';
        parts.push(
          `Canvas ${c.id ? '#' + c.id : '(unnamed)'}: ${c.width}×${c.height} px (CSS ${c.cssWidth}×${c.cssHeight}), заполнено=${c.nonBgPct.toFixed(1)}%, цветов=${c.distinctColors}, яркость=${c.meanLuma} (${blankFlag})`,
        );
      }
    } else {
      parts.push('Canvas элементов: 0');
    }
    if (probe.controls.length > 0) {
      parts.push(`UI-элементы: ${probe.controls.slice(0, 14).join(', ')}`);
    }
    if (probe.bodyText) {
      parts.push(`Текст в окне: ${probe.bodyText.slice(0, 220)}`);
    }
    return parts.join('\n');
  }

  public getWorkspaceOverview(): string {
    const textFiles = this.files.filter((f) => !f.is_binary);
    const fileLines = textFiles.map((f) => {
      const content = f.path === this.activePath ? this.editorContent : f.content || '';
      const cnt = content ? content.split('\n').length : 0;
      const mark = f.path === this.activePath ? ' [АКТИВНАЯ ВКЛАДКА]' : '';
      return `- ${f.path} (${cnt} стр., ${content.length} симв.)${mark}`;
    });
    const out: string[] = [
      '=== СОСТОЯНИЕ РАБОЧЕЙ ОБЛАСТИ И ОКНА ПРЕВЬЮ ===',
      `Активный язык: ${this.runtime} | Активный файл: ${this.activePath}`,
      'Файлы в песочнице:',
      ...(fileLines.length > 0 ? fileLines : ['- (нет файлов)']),
    ];
    if (this.lastExitCode !== null) {
      out.push(`Последний запуск: код ${this.lastExitCode} (${this.lastDurationMs ?? 0} мс)`);
    }
    if (this.lastErrorLog.trim()) {
      out.push(`Последние ошибки консоли:\n${this.lastErrorLog.trim().slice(-900)}`);
    }
    if (this.lastPreviewTelemetry) {
      out.push(`Живое состояние окна превью:\n${this.formatTelemetrySummary(this.lastPreviewTelemetry)}`);
    }
    if (this.artifacts.length > 0) {
      out.push(`Артефакты превью: ${this.artifacts.map((a) => `${a.path} (${a.kind})`).join(', ')}`);
    }
    return out.join('\n');
  }

  public getFileOutline(path?: string): string {
    const rec = this.getFileContentByPath(path);
    if (!rec) return '(файл не найден)';
    const lines = rec.content.split('\n');
    const total = lines.length;
    const fmt = (idx0: number) => `${String(idx0 + 1).padStart(4, ' ')} | ${lines[idx0]}`;

    // Full numbered listing for compact/medium files (zero truncation!)
    if (total <= 180 && rec.content.length <= 16000) {
      return `Файл ${rec.path} (ПОЛНОСТЬЮ, ${total} стр.):\n` + lines.map((_, i) => fmt(i)).join('\n');
    }

    // For larger files (>180 lines): NEVER silently chop in half — show head + exact structural landmarks + tail + instruct read_file!
    const headEnd = Math.min(55, total);
    const tailStart = Math.max(headEnd, total - 35);
    const landmarks: string[] = [];
    const landmarkRe =
      /^\s*(?:async\s+)?(?:function\s+\w+|class\s+\w+|const\s+\w+\s*=\s*(?:async\s*)?\(|def\s+\w+|fn\s+\w+|struct\s+\w+|impl\b|#\[test\]|window\.addEventListener|document\.getElementById|canvas\.addEventListener|<script|<style|\/\/\s*===|#\s*===)/;
    for (let i = headEnd; i < tailStart; i++) {
      if (landmarkRe.test(lines[i])) {
        landmarks.push(fmt(i));
      }
    }

    const sections: string[] = [
      `Файл ${rec.path} (ВСЕГО ${total} стр. — показан обзор; чтобы увидеть точные строки середины, вызови инструмент read_file с start_line и end_line!):`,
      `--- Начало (стр. 1–${headEnd}) ---`,
      ...lines.slice(0, headEnd).map((_, i) => fmt(i)),
      `--- ... пропущено стр. ${headEnd + 1}–${tailStart} (читай через read_file / search_in_file) ---`,
    ];
    if (landmarks.length > 0) {
      sections.push('Ключевые функции и блоки в середине файла:', ...landmarks.slice(0, 45));
    }
    sections.push(
      `--- Конец (стр. ${tailStart + 1}–${total}) ---`,
      ...lines.slice(tailStart).map((_, k) => fmt(tailStart + k)),
    );
    return sections.join('\n');
  }

  public readFileLines(
    path: string,
    startLine = 1,
    endLine = 220,
  ): {
    ok: boolean;
    path: string;
    totalLines: number;
    startLine: number;
    endLine: number;
    text: string;
    error?: string;
  } {
    const rec = this.getFileContentByPath(path || this.activePath);
    if (!rec) {
      return {
        ok: false,
        path: path || this.activePath,
        totalLines: 0,
        startLine: 1,
        endLine: 1,
        text: '',
        error: `Файл "${path}" не найден. Доступные файлы: ${this.getFileNames().join(', ')}`,
      };
    }
    const lines = rec.content.split('\n');
    const total = lines.length;
    const s = Math.max(1, Math.min(total, Math.floor(startLine || 1)));
    const maxSpan = 320;
    const e = Math.max(s, Math.min(total, Math.floor(endLine || s + 200), s + maxSpan - 1));
    const numbered = lines
      .slice(s - 1, e)
      .map((l, idx) => `${String(s + idx).padStart(4, ' ')} | ${l}`)
      .join('\n');
    const moreHint =
      e < total ? `\n[... далее строки ${e + 1}–${total} из ${total}; вызови read_file чтобы прочитать дальше]` : `\n[Конец файла, всего ${total} стр.]`;
    return {
      ok: true,
      path: rec.path,
      totalLines: total,
      startLine: s,
      endLine: e,
      text: `Файл ${rec.path} (строки ${s}–${e} из ${total}):\n${numbered}${moreHint}`,
    };
  }

  public searchInFile(
    path: string,
    query: string,
  ): { ok: boolean; matchCount: number; text: string } {
    const rec = this.getFileContentByPath(path || this.activePath);
    if (!rec) {
      return {
        ok: false,
        matchCount: 0,
        text: `Файл "${path}" не найден. Доступные: ${this.getFileNames().join(', ')}`,
      };
    }
    const q = (query || '').trim();
    if (!q) return { ok: false, matchCount: 0, text: 'Пустой поисковый запрос.' };
    const lines = rec.content.split('\n');
    const qLow = q.toLowerCase();
    const hits: string[] = [];
    let count = 0;
    for (let i = 0; i < lines.length; i++) {
      if (lines[i].toLowerCase().includes(qLow)) {
        count++;
        if (hits.length < 25) {
          const from = Math.max(0, i - 1);
          const to = Math.min(lines.length - 1, i + 1);
          const block = lines
            .slice(from, to + 1)
            .map((l, k) => `${String(from + k + 1).padStart(4, ' ')}${from + k === i ? ' > ' : ' | '}${l}`)
            .join('\n');
          hits.push(block);
        }
      }
    }
    if (count === 0) {
      return { ok: true, matchCount: 0, text: `Совпадений для "${q}" в ${rec.path} не найдено.` };
    }
    return {
      ok: true,
      matchCount: count,
      text: `Найдено ${count} совпадений "${q}" в ${rec.path}:\n${hits.join('\n---\n')}`,
    };
  }

  public async applyLineRangeEdit(
    path: string,
    startLine: number,
    endLine: number,
    replacement: string,
    autoRun = false,
  ): Promise<PatchApplyResult> {
    if (!this.sessionId) {
      await this.ensureInitialized(this.runtime, false);
    }
    if (!this.sessionId) {
      return { applied: 0, failed: 1, addedLines: 0, removedLines: 0, firstChangedLine: 1 };
    }
    if (path && path !== this.activePath) {
      await this.focusFileTab(path);
    }
    const original = this.editorContent;
    const docLines = original.split('\n');
    const total = docLines.length;
    const s = Math.max(1, Math.min(total + 1, Math.floor(startLine)));
    const e = Math.max(s - 1, Math.min(total, Math.floor(endLine)));
    const removed = Math.max(0, e - s + 1);
    const repLines = replacement.replace(/\r\n/g, '\n').split('\n');
    docLines.splice(s - 1, removed, ...repLines);
    const updated = docLines.join('\n');

    this.pushUndo(this.activePath, original, `правка стр. ${s}–${e}`);
    this.editorContent = updated;
    this.isDirty = false;
    this.patchBannerText = `✦ Правка ${this.activePath} (стр. ${s}–${e} · +${repLines.length} / -${removed} стр.)`;
    await saveSandboxFile(this.sessionId, this.activePath, updated);
    const listed = await listSandboxFiles(this.sessionId);
    this.files = listed.files;
    this.render();
    this.scrollEditorToLine(s);
    this.flashPatchedEditor();
    if (autoRun) {
      await this.runActiveCode();
    }
    return {
      applied: 1,
      failed: 0,
      addedLines: repLines.length,
      removedLines: removed,
      firstChangedLine: s,
    };
  }

  public async applySearchReplaceToFile(
    path: string,
    hunks: PatchHunk[],
    autoRun = false,
  ): Promise<PatchApplyResult> {
    if (path && path !== this.activePath) {
      const exists = this.files.some((f) => !f.is_binary && f.path === path);
      if (exists) {
        await this.focusFileTab(path);
      }
    }
    return this.applySearchReplacePatches(hunks, autoRun);
  }

  public setAutoFixStatus(kind: AutoFixStatusKind | null, text = ''): void {
    this.autoFixStatus = kind && text ? { kind, text } : null;
    if (this.sessionId) {
      this.render();
    }
  }

  public getActiveContext(): { filename: string; runtime: SandboxRuntime; code: string } | null {
    if (!this.activePath) return null;
    return {
      filename: this.activePath,
      runtime: this.runtime,
      code: this.editorContent,
    };
  }

  public async ensureInitialized(template: SandboxRuntime = 'python', autoPreview = true): Promise<void> {
    if (this.sessionId) {
      this.render();
      return;
    }
    this.runtime = template;
    this.consoleEntries = [{ kind: 'sys', text: 'Инициализация изолированной песочницы...' }];
    this.render();
    try {
      const res = await createSandboxSession(template);
      this.sessionId = res.session_id;
      this.capabilities = res.capabilities;
      this.files = res.files;
      const first = this.files.find((f) => !f.is_binary) || this.files[0];
      if (first) {
        this.activePath = first.path;
        this.editorContent = first.content || '';
        this.runtime = this.inferRuntime(first.path, template);
      }
      this.consoleEntries = [
        {
          kind: 'sys',
          text: `Песочница готова (сессия ${res.session_id} · ${
            res.capabilities.seatbelt ? 'macOS Seatbelt ON · без сети' : 'локальный процесс'
          }${res.capabilities.threejs_local ? ' · Three.js offline' : ''}${
            res.capabilities.rust ? ' · Rust OK (SVG/HTML/PPM + #[test])' : ''
          })`,
        },
      ];
      this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
      this.render();
      if (autoPreview && (this.runtime === 'web' || (this.runtime === 'rust' && this.capabilities.rust))) {
        void this.runActiveCode();
      }
    } catch (err) {
      this.consoleEntries.push({ kind: 'stderr', text: `Ошибка запуска песочницы: ${String(err)}\n` });
      this.render();
    }
  }

  public async loadCodeFromChat(
    code: string,
    langHint: string,
    autoRun = true,
    preferredRuntime?: SandboxRuntime,
  ): Promise<void> {
    const rt = this.runtimeFromLang(langHint, code, preferredRuntime ?? this.runtime);
    const fname = this.defaultFileForRuntime(rt, langHint);
    if (!this.sessionId) {
      await this.ensureInitialized(rt, false);
    }
    if (!this.sessionId) return;

    if (this.activePath === fname && this.editorContent && this.editorContent !== code) {
      this.pushUndo(fname, this.editorContent, 'перезапись файла');
    }

    this.runtime = rt;
    this.activePath = fname;
    this.editorContent = code;
    this.isDirty = false;
    this.patchBannerText = `Файл ${fname} обновлён целиком`;
    await saveSandboxFile(this.sessionId, fname, code);
    const listed = await listSandboxFiles(this.sessionId);
    this.files = listed.files;
    this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
    this.render();
    if (autoRun) {
      await this.runActiveCode();
    }
  }

  private pushUndo(path: string, prevCode: string, label: string): void {
    this.undoStack.push({ path, prevCode, label });
    if (this.undoStack.length > 15) this.undoStack.shift();
  }

  public async undoLastEdit(): Promise<void> {
    const rec = this.undoStack.pop();
    if (!rec || !this.sessionId) return;
    this.activePath = rec.path;
    this.editorContent = rec.prevCode;
    this.runtime = this.inferRuntime(rec.path, this.runtime);
    this.isDirty = false;
    this.patchBannerText = `↶ Откачено: ${rec.label}`;
    await saveSandboxFile(this.sessionId, rec.path, rec.prevCode);
    const listed = await listSandboxFiles(this.sessionId);
    this.files = listed.files;
    this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
    this.render();
    await this.runActiveCode();
  }

  /**
   * Applies surgical SEARCH/REPLACE hunks directly inside the active file without rewriting untouched lines.
   * Uses exact match first, then whitespace-trimmed line-span matching as fallback.
   */
  public async applySearchReplacePatches(
    hunks: PatchHunk[],
    autoRun = true,
  ): Promise<PatchApplyResult> {
    if (!this.sessionId) {
      await this.ensureInitialized(this.runtime);
    }
    if (!this.sessionId || hunks.length === 0) {
      return { applied: 0, failed: hunks.length, addedLines: 0, removedLines: 0, firstChangedLine: 1 };
    }

    const original = this.editorContent;
    let updated = original;
    let applied = 0;
    let failed = 0;
    let addedLines = 0;
    let removedLines = 0;
    let firstChangedLine = 1;

    for (const h of hunks) {
      const searchClean = h.search.replace(/\r\n/g, '\n');
      const replaceClean = h.replace.replace(/\r\n/g, '\n');
      if (!searchClean.trim()) {
        // Pure append if search is empty
        const prefix = updated.endsWith('\n') || !updated ? '' : '\n';
        firstChangedLine = updated.split('\n').length + 1;
        updated = updated + prefix + replaceClean;
        applied++;
        addedLines += replaceClean.split('\n').length;
        continue;
      }

      // 1) Exact match
      const exactIdx = updated.indexOf(searchClean);
      if (exactIdx >= 0) {
        if (applied === 0) {
          firstChangedLine = updated.slice(0, exactIdx).split('\n').length;
        }
        updated = updated.slice(0, exactIdx) + replaceClean + updated.slice(exactIdx + searchClean.length);
        applied++;
        removedLines += searchClean.split('\n').length;
        addedLines += replaceClean.split('\n').length;
        continue;
      }

      // 2) Line-trimmed fuzzy match (handles minor indentation/trailing-space drift cleanly)
      const docLines = updated.split('\n');
      const srchLines = searchClean.split('\n');
      while (srchLines.length > 0 && srchLines[0].trim() === '') srchLines.shift();
      while (srchLines.length > 0 && srchLines[srchLines.length - 1].trim() === '') srchLines.pop();
      if (srchLines.length === 0) {
        failed++;
        continue;
      }

      let foundAt = -1;
      for (let i = 0; i <= docLines.length - srchLines.length; i++) {
        let ok = true;
        for (let j = 0; j < srchLines.length; j++) {
          if (docLines[i + j].trim() !== srchLines[j].trim()) {
            ok = false;
            break;
          }
        }
        if (ok) {
          foundAt = i;
          break;
        }
      }

      if (foundAt >= 0) {
        if (applied === 0) firstChangedLine = foundAt + 1;
        const repLines = replaceClean.split('\n');
        docLines.splice(foundAt, srchLines.length, ...repLines);
        updated = docLines.join('\n');
        applied++;
        removedLines += srchLines.length;
        addedLines += repLines.length;
      } else {
        failed++;
      }
    }

    if (applied > 0 && updated !== original) {
      this.pushUndo(this.activePath, original, `правки (${applied} бл.)`);
      this.editorContent = updated;
      this.isDirty = false;
      this.patchBannerText = `✦ Точечная правка (${applied} бл. · +${addedLines} / -${removedLines} стр.${failed > 0 ? ` · не найдено: ${failed}` : ''})`;
      await saveSandboxFile(this.sessionId, this.activePath, updated);
      const listed = await listSandboxFiles(this.sessionId);
      this.files = listed.files;
      this.render();
      this.scrollEditorToLine(firstChangedLine);
      this.flashPatchedEditor();
      if (autoRun) {
        await this.runActiveCode();
      }
    } else if (failed > 0) {
      this.patchBannerText = `⚠ Не удалось точно сопоставить фрагмент правки (${failed}) — код не изменён`;
      this.consoleEntries.push({
        kind: 'stderr',
        text: `⚠ Патч не применён: фрагмент SEARCH не совпал с текущим файлом ${this.activePath}.\n`,
      });
      this.render();
    }

    return { applied, failed, addedLines, removedLines, firstChangedLine };
  }

  private scrollEditorToLine(lineNum: number): void {
    const ta = document.getElementById('cs-textarea') as HTMLTextAreaElement | null;
    const gut = document.getElementById('cs-gutter');
    if (!ta) return;
    const targetTop = Math.max(0, (lineNum - 4) * 18.6);
    ta.scrollTop = targetTop;
    if (gut) gut.scrollTop = targetTop;
  }

  private flashPatchedEditor(): void {
    const pane = this.hostEl.querySelector('.cs-editor-pane');
    if (!pane) return;
    pane.classList.add('patched');
    if (this.patchFlashTimer !== null) window.clearTimeout(this.patchFlashTimer);
    this.patchFlashTimer = window.setTimeout(() => {
      pane.classList.remove('patched');
    }, 1400);
  }

  private runtimeFromLang(lang: string, code: string, fallback: SandboxRuntime = 'python'): SandboxRuntime {
    const l = lang.trim().toLowerCase();
    if (l === 'rust' || l === 'rs') return 'rust';
    if (l === 'html' || l === 'htm' || l === 'svg' || l === 'three' || l === 'threejs') return 'web';
    if (l === 'js' || l === 'javascript' || l === 'ts' || l === 'node' || l === 'mjs') {
      if (code.includes("from 'three'") || code.includes('from "three"') || code.includes('document.')) {
        return 'web';
      }
      return 'node';
    }
    if (l === 'python' || l === 'py' || l === 'python3') return 'python';
    if (code.trimStart().startsWith('<!doctype') || code.trimStart().startsWith('<html') || code.includes('THREE.')) {
      return 'web';
    }
    if (code.includes('fn main()') || code.includes('use std::')) return 'rust';
    return fallback;
  }

  private defaultFileForRuntime(rt: SandboxRuntime, langHint = ''): string {
    if (rt === 'web') return langHint.toLowerCase() === 'svg' ? 'drawing.svg' : 'index.html';
    if (rt === 'node') return 'index.js';
    if (rt === 'rust') return 'main.rs';
    return 'main.py';
  }

  private inferRuntime(path: string, fallback: SandboxRuntime = 'python'): SandboxRuntime {
    const low = path.toLowerCase();
    if (low.endsWith('.py')) return 'python';
    if (low.endsWith('.rs')) return 'rust';
    if (low.endsWith('.html') || low.endsWith('.htm') || low.endsWith('.svg')) return 'web';
    if (low.endsWith('.js') || low.endsWith('.mjs')) return 'node';
    return fallback;
  }

  private bindIframeMessageBridge(): void {
    if (this.iframeMsgBound) return;
    this.iframeMsgBound = true;
    window.addEventListener('message', (ev: MessageEvent) => {
      const d = ev.data;
      if (!d || d.__dkSandbox !== true) return;
      if (typeof d.runToken === 'number' && d.runToken !== this.activeIframeRunToken) {
        return;
      }
      if (d.level === 'probe') {
        const probe = (d.probe || null) as PreviewProbeTelemetry | null;
        this.lastPreviewTelemetry = probe;
        if (this.pendingProbeResolve) {
          const fn = this.pendingProbeResolve;
          this.pendingProbeResolve = null;
          fn(probe);
        }
        return;
      }
      if (d.level === 'error') {
        const msg = `${d.text}\n`;
        this.iframeCapturedErrors.push(String(d.text));
        this.consoleEntries.push({ kind: 'stderr', text: msg });
        this.lastErrorLog += msg;
        this.lastExitCode = 1;
      } else if (d.level === 'log') {
        this.iframeCapturedLogs.push(String(d.text));
        if (this.iframeCapturedLogs.length > 40) this.iframeCapturedLogs.shift();
        this.consoleEntries.push({ kind: 'stdout', text: `${d.text}\n` });
      }
      this.renderConsoleOnly();
    });
  }

  public async probeIframePreview(wantImage = false): Promise<PreviewProbeTelemetry | null> {
    const ifr = document.getElementById('cs-live-iframe') as HTMLIFrameElement | null;
    if (!ifr || !ifr.contentWindow) return null;
    return new Promise<PreviewProbeTelemetry | null>((resolve) => {
      let settled = false;
      const done = (val: PreviewProbeTelemetry | null) => {
        if (settled) return;
        settled = true;
        if (this.pendingProbeResolve === done) this.pendingProbeResolve = null;
        resolve(val);
      };
      this.pendingProbeResolve = done;
      try {
        ifr.contentWindow!.postMessage(
          { __dkProbe: true, runToken: this.activeIframeRunToken, wantImage },
          '*',
        );
      } catch {
        done(null);
        return;
      }
      window.setTimeout(() => done(null), 900);
    });
  }

  public async captureVisualArtifactDataUrl(): Promise<string | null> {
    if (this.runtime === 'web' || this.artifactHtmlDoc) {
      const probe = await this.probeIframePreview(true);
      return probe?.screenshotDataUrl || null;
    }
    const vis = this.artifacts.find((a) => a.kind === 'image' || a.kind === 'svg');
    if (!vis) return null;
    return new Promise<string | null>((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        try {
          const maxSide = 640;
          const scale = Math.min(1, maxSide / Math.max(1, img.naturalWidth, img.naturalHeight));
          const w = Math.max(32, Math.round(img.naturalWidth * scale));
          const h = Math.max(32, Math.round(img.naturalHeight * scale));
          const cv = document.createElement('canvas');
          cv.width = w;
          cv.height = h;
          const ctx = cv.getContext('2d');
          if (!ctx) return resolve(null);
          ctx.fillStyle = '#070b14';
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          resolve(cv.toDataURL('image/jpeg', 0.84));
        } catch {
          resolve(null);
        }
      };
      img.onerror = () => resolve(null);
      img.src = vis.url;
    });
  }

  private buildSandboxedHtml(rawCode: string, runToken: number): string {
    let html = rawCode;
    // Wrap standalone JS Three.js snippets or SVG automatically into runnable HTML
    const trimmed = rawCode.trim();
    if (trimmed.startsWith('<svg')) {
      html = `<!doctype html><html><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#070b14;">${rawCode}</body></html>`;
    } else if (!/<html|<body|<!doctype/i.test(trimmed)) {
      html = `<!doctype html><html><head><meta charset="utf-8"/><style>html,body{margin:0;height:100%;overflow:hidden;background:#070b14;color:#cbd5e1;font-family:system-ui;}</style></head><body><script type="module">\n${rawCode}\n</script></body></html>`;
    }

    const origin = window.location.origin;
    const importMapTag = `
<script type="importmap">
{
  "imports": {
    "three": "${origin}/vendor/three/three.module.js",
    "three/addons/": "${origin}/vendor/three/addons/",
    "three/examples/jsm/": "${origin}/vendor/three/addons/"
  }
}
</script>
<script>
(function(){
  const TK = ${runToken};
  let rafCount = 0;
  const origRaf = window.requestAnimationFrame;
  if (origRaf) {
    window.requestAnimationFrame = function(cb) {
      return origRaf.call(window, function(ts) {
        rafCount++;
        return cb(ts);
      });
    };
  }
  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  if (origGetCtx) {
    HTMLCanvasElement.prototype.getContext = function(type, attrs) {
      if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
        attrs = Object.assign({}, attrs || {}, { preserveDrawingBuffer: true });
      }
      return origGetCtx.call(this, type, attrs);
    };
  }
  const post = (level, args) => {
    try {
      const txt = args.map(a => typeof a === 'object' ? JSON.stringify(a) : String(a)).join(' ');
      window.parent.postMessage({ __dkSandbox: true, runToken: TK, level, text: txt }, '*');
    } catch (_) {}
  };
  const origLog = console.log, origWarn = console.warn, origErr = console.error;
  console.log = (...a) => { origLog.apply(console, a); post('log', a); };
  console.warn = (...a) => { origWarn.apply(console, a); post('log', ['[warn]', ...a]); };
  console.error = (...a) => { origErr.apply(console, a); post('error', a); };
  window.addEventListener('error', (e) => post('error', [(e.message || 'Script error') + (e.lineno ? ' (line ' + e.lineno + ')' : '')]));
  window.addEventListener('unhandledrejection', (e) => post('error', ['UnhandledPromise:', e.reason]));
  window.addEventListener('message', (ev) => {
    const req = ev.data;
    if (!req || req.__dkProbe !== true || req.runToken !== TK) return;
    try {
      const canvases = [];
      let screenshotDataUrl = null;
      const cvs = Array.from(document.querySelectorAll('canvas'));
      for (const cv of cvs) {
        const rect = cv.getBoundingClientRect();
        let nonBgPct = 0, distinctColors = 0, meanLuma = 0;
        if (cv.width > 0 && cv.height > 0) {
          try {
            const tmp = document.createElement('canvas');
            tmp.width = 32; tmp.height = 32;
            const tctx = tmp.getContext('2d');
            if (tctx) {
              tctx.drawImage(cv, 0, 0, 32, 32);
              const px = tctx.getImageData(0, 0, 32, 32).data;
              const r0 = px[0], g0 = px[1], b0 = px[2];
              let diff = 0, lSum = 0;
              const buckets = new Set();
              for (let i = 0; i < px.length; i += 4) {
                const r = px[i], g = px[i+1], b = px[i+2];
                if (Math.abs(r - r0) + Math.abs(g - g0) + Math.abs(b - b0) > 18) diff++;
                lSum += 0.299 * r + 0.587 * g + 0.114 * b;
                buckets.add(((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4));
              }
              nonBgPct = Number(((diff / 1024) * 100).toFixed(1));
              distinctColors = buckets.size;
              meanLuma = Math.round(lSum / 1024);
            }
            if (req.wantImage && !screenshotDataUrl) {
              const maxS = 640;
              const sc = Math.min(1, maxS / Math.max(cv.width, cv.height));
              const snap = document.createElement('canvas');
              snap.width = Math.max(32, Math.round(cv.width * sc));
              snap.height = Math.max(32, Math.round(cv.height * sc));
              const sctx = snap.getContext('2d');
              if (sctx) {
                sctx.drawImage(cv, 0, 0, snap.width, snap.height);
                screenshotDataUrl = snap.toDataURL('image/jpeg', 0.82);
              }
            }
          } catch (_) {}
        }
        canvases.push({
          id: cv.id || '',
          width: cv.width,
          height: cv.height,
          cssWidth: Math.round(rect.width),
          cssHeight: Math.round(rect.height),
          nonBgPct,
          distinctColors,
          meanLuma
        });
      }
      const controls = Array.from(document.querySelectorAll('button, input, select'))
        .slice(0, 16)
        .map(el => (el.textContent || el.getAttribute('aria-label') || el.id || el.tagName).trim().slice(0, 32))
        .filter(Boolean);
      const bodyText = (document.body ? document.body.innerText : '').replace(/\s+/g, ' ').trim().slice(0, 300);
      window.parent.postMessage({
        __dkSandbox: true,
        runToken: TK,
        level: 'probe',
        probe: {
          viewport: { width: window.innerWidth, height: window.innerHeight },
          rafFrames: rafCount,
          canvases,
          controls,
          bodyText,
          screenshotDataUrl
        }
      }, '*');
    } catch (_) {
      window.parent.postMessage({ __dkSandbox: true, runToken: TK, level: 'probe', probe: null }, '*');
    }
  });
})();
</script>`;

    if (/<head[^>]*>/i.test(html)) {
      return html.replace(/<head([^>]*)>/i, `<head$1>${importMapTag}`);
    }
    return importMapTag + html;
  }

  public async switchTemplate(template: SandboxRuntime): Promise<void> {
    if (this.isRunning) await this.stopRun();
    this.sessionId = null;
    this.artifacts = [];
    this.iframeHtmlDoc = null;
    this.artifactHtmlDoc = null;
    this.artifactHtmlPath = '';
    this.lastExitCode = null;
    this.lastDurationMs = null;
    this.lastErrorLog = '';
    this.patchBannerText = '';
    this.autoFixStatus = null;
    await this.ensureInitialized(template, true);
  }

  public async saveCurrentFile(): Promise<void> {
    if (!this.sessionId || !this.activePath) return;
    await saveSandboxFile(this.sessionId, this.activePath, this.editorContent);
    this.isDirty = false;
    const f = this.files.find((x) => x.path === this.activePath);
    if (f) {
      f.content = this.editorContent;
      f.size = new Blob([this.editorContent]).size;
    }
  }

  public async runActiveCode(options?: { captureScreenshot?: boolean }): Promise<SandboxRunSummary> {
    if (!this.sessionId) {
      await this.ensureInitialized(this.runtime, false);
    }
    if (!this.sessionId) {
      return {
        ok: false,
        exitCode: 1,
        errorSummary: 'Песочница не инициализирована',
        stdout: '',
        artifactsCount: 0,
        durationMs: 0,
        runtime: this.runtime,
      };
    }

    await this.saveCurrentFile();
    this.lastExitCode = null;
    this.lastDurationMs = null;
    this.lastErrorLog = '';
    this.artifacts = [];
    this.artifactHtmlDoc = null;
    this.artifactHtmlPath = '';
    this.lastPreviewTelemetry = null;

    // Client-side sandboxed iframe execution for HTML / JS / Three.js / SVG with JS error + DOM/Canvas telemetry capture
    if (this.runtime === 'web') {
      const t0 = performance.now();
      const token = ++this.iframeRunSeq;
      this.activeIframeRunToken = token;
      this.iframeCapturedErrors = [];
      this.iframeCapturedLogs = [];
      this.consoleEntries = [{ kind: 'sys', text: `▶ Live Preview (${this.activePath} · Three.js offline + DOM/Canvas инспекция)\n` }];
      this.iframeHtmlDoc = this.buildSandboxedHtml(this.editorContent, token);
      this.lastExitCode = 0;
      this.lastDurationMs = 1;
      this.render();

      await new Promise<void>((resolve) => {
        if (this.iframeWaitTimer !== null) window.clearTimeout(this.iframeWaitTimer);
        this.iframeWaitTimer = window.setTimeout(() => {
          this.iframeWaitTimer = null;
          resolve();
        }, 950);
      });

      const probe = await this.probeIframePreview(Boolean(options?.captureScreenshot));
      const dur = Math.max(1, Math.round(performance.now() - t0));
      const zeroCanvasErr =
        probe && probe.canvases.some((c) => c.width === 0 || c.height === 0)
          ? 'Предупреждение инспектора превью: найден <canvas> с нулевым размером (width=0 или height=0)!'
          : '';
      const hasErr = this.iframeCapturedErrors.length > 0;
      this.lastExitCode = hasErr ? 1 : 0;
      this.lastDurationMs = dur;
      if (probe && probe.canvases.length > 0) {
        const c0 = probe.canvases[0];
        this.consoleEntries.push({
          kind: zeroCanvasErr ? 'stderr' : 'sys',
          text: `👁 Инспектор превью: canvas ${c0.width}×${c0.height}, заполнено ${c0.nonBgPct}%, цветов ${c0.distinctColors}, кадров ${probe.rafFrames}\n`,
        });
      }
      this.renderConsoleOnly();
      return {
        ok: !hasErr,
        exitCode: hasErr ? 1 : 0,
        errorSummary: [this.iframeCapturedErrors.join('\n'), zeroCanvasErr].filter(Boolean).join('\n'),
        stdout: '',
        consoleLogs: this.iframeCapturedLogs.slice(-15).join('\n'),
        artifactsCount: 1,
        artifactPaths: [this.activePath],
        durationMs: dur,
        runtime: 'web',
        telemetry: probe,
        screenshotDataUrl: probe?.screenshotDataUrl || null,
      };
    }

    if (this.isRunning) {
      await this.stopRun();
    }

    this.iframeHtmlDoc = null;
    this.isRunning = true;
    this.consoleEntries = [{ kind: 'sys', text: `▶ Запуск ${this.activePath} (${this.runtime} · macOS Seatbelt)...\n` }];
    this.render();

    const ctrl = new AbortController();
    this.runAbortCtrl = ctrl;
    let accStdout = '';
    let accStderr = '';
    let exitCode = 0;
    let durationMs = 0;
    let aborted = false;

    try {
      await streamSandboxRun(
        this.sessionId,
        { runtime: this.runtime, entry: this.activePath, timeout_sec: this.runtime === 'rust' ? 30 : 15 },
        (evt) => {
          if (evt.type === 'stdout' && evt.text) {
            accStdout += evt.text;
            this.consoleEntries.push({ kind: 'stdout', text: evt.text });
            this.renderConsoleOnly();
          } else if (evt.type === 'stderr' && evt.text) {
            accStderr += evt.text;
            this.consoleEntries.push({ kind: 'stderr', text: evt.text });
            this.lastErrorLog += evt.text;
            this.renderConsoleOnly();
          } else if (evt.type === 'error' && evt.message) {
            const msg = `${evt.message}\n`;
            accStderr += msg;
            this.consoleEntries.push({ kind: 'stderr', text: msg });
            this.lastErrorLog += msg;
            this.lastExitCode = 1;
            exitCode = 1;
            this.renderConsoleOnly();
          } else if (evt.type === 'done') {
            exitCode = evt.exit_code ?? 0;
            durationMs = evt.duration_ms ?? 0;
            this.lastExitCode = exitCode;
            this.lastDurationMs = durationMs;
            this.artifacts = (evt.artifacts || []).map((a) => ({
              ...a,
              url: resolveArtifactUrl(a.url),
            }));
            this.consoleEntries.push({
              kind: 'sys',
              text: `\n${exitCode === 0 ? '✓' : '✕'} Завершено: код ${exitCode} · ${durationMs} мс${
                this.artifacts.length > 0 ? ` · превью/артефактов: ${this.artifacts.length}` : ''
              }\n`,
            });
          }
        },
        ctrl.signal,
      );

      // If Rust / Python / Node generated an interactive HTML preview (e.g. preview.html), load it into sandboxed iframe with Three.js + error bridge
      const htmlArt = this.artifacts.find((a) => a.kind === 'html');
      if (htmlArt && !ctrl.signal.aborted) {
        try {
          const resp = await fetch(htmlArt.url);
          if (resp.ok) {
            const rawHtml = await resp.text();
            const token = ++this.iframeRunSeq;
            this.activeIframeRunToken = token;
            this.iframeCapturedErrors = [];
            this.artifactHtmlDoc = this.buildSandboxedHtml(rawHtml, token);
            this.artifactHtmlPath = htmlArt.path;
          }
        } catch {
          // fallback to standard artifact card
        }
      }

      const listed = await listSandboxFiles(this.sessionId);
      this.files = listed.files;
    } catch (err) {
      if (ctrl.signal.aborted) {
        aborted = true;
      } else {
        const msg = `Ошибка выполнения: ${String(err)}\n`;
        accStderr += msg;
        this.consoleEntries.push({ kind: 'stderr', text: msg });
        this.lastErrorLog += msg;
        this.lastExitCode = 1;
        exitCode = 1;
      }
    } finally {
      this.isRunning = false;
      this.runAbortCtrl = null;
      this.render();
    }

    // If Rust/Python/Node produced an interactive HTML preview, also verify its JS execution + probe DOM/Canvas
    let probeTelemetry: PreviewProbeTelemetry | null = null;
    let shotDataUrl: string | null = null;
    if (this.artifactHtmlDoc && !aborted && exitCode === 0) {
      await new Promise<void>((resolve) => {
        if (this.iframeWaitTimer !== null) window.clearTimeout(this.iframeWaitTimer);
        this.iframeWaitTimer = window.setTimeout(() => {
          this.iframeWaitTimer = null;
          resolve();
        }, 700);
      });
      probeTelemetry = await this.probeIframePreview(Boolean(options?.captureScreenshot));
      shotDataUrl = probeTelemetry?.screenshotDataUrl || null;
      if (this.iframeCapturedErrors.length > 0) {
        exitCode = 1;
        this.lastExitCode = 1;
        accStderr += `\n[HTML Preview JS error]\n${this.iframeCapturedErrors.join('\n')}\n`;
        this.renderConsoleOnly();
      }
    } else if (!aborted && exitCode === 0 && options?.captureScreenshot && this.artifacts.length > 0) {
      shotDataUrl = await this.captureVisualArtifactDataUrl();
    }

    const errParts: string[] = [];
    if (accStderr.trim()) errParts.push(accStderr.trim());
    if (
      exitCode !== 0 &&
      accStdout.trim() &&
      (!accStderr.trim() ||
        accStdout.includes('FAILED') ||
        accStdout.includes('panicked') ||
        accStdout.includes('AssertionError') ||
        accStdout.includes('error'))
    ) {
      errParts.push(`--- STDOUT ---\n${accStdout.trim().slice(-2200)}`);
    }
    const errorSummary =
      errParts.join('\n\n').slice(-3500) || (exitCode !== 0 ? `Процесс завершился с кодом ${exitCode}` : '');

    return {
      ok: !aborted && exitCode === 0,
      exitCode,
      errorSummary,
      stdout: accStdout.slice(-2500),
      artifactsCount: this.artifacts.length,
      artifactPaths: this.artifacts.map((a) => a.path),
      durationMs,
      runtime: this.runtime,
      aborted,
      telemetry: probeTelemetry,
      screenshotDataUrl: shotDataUrl,
    };
  }

  public async stopRun(): Promise<void> {
    if (this.iframeWaitTimer !== null) {
      window.clearTimeout(this.iframeWaitTimer);
      this.iframeWaitTimer = null;
    }
    if (this.runAbortCtrl) {
      this.runAbortCtrl.abort();
      this.runAbortCtrl = null;
    }
    if (this.sessionId) {
      await stopSandboxRun(this.sessionId).catch(() => {});
    }
    this.isRunning = false;
    this.render();
  }

  private esc(s: string): string {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private renderConsoleOnly(): void {
    const outEl = document.getElementById('cs-console-body');
    if (!outEl) return;
    outEl.innerHTML = this.buildConsoleHtml();
    outEl.scrollTop = outEl.scrollHeight;
    const fixBtn = document.getElementById('cs-btn-fix') as HTMLButtonElement | null;
    if (fixBtn) {
      fixBtn.style.display = this.lastExitCode && this.lastExitCode !== 0 ? '' : 'none';
    }
  }

  private buildConsoleHtml(): string {
    if (this.consoleEntries.length === 0) {
      return `<span class="cs-log-sys">Нажмите «▶ Запустить» (Cmd+Enter) для запуска программы в песочнице.</span>`;
    }
    return this.consoleEntries
      .map((e) => `<span class="cs-log-${e.kind}">${this.esc(e.text)}</span>`)
      .join('');
  }

  public render(): void {
    const lineCount = Math.max(1, this.editorContent.split('\n').length);
    const gutterNums = Array.from({ length: lineCount }, (_, i) => i + 1).join('\n');
    const hasErr = this.lastExitCode !== null && this.lastExitCode !== 0;

    const statusBadge = this.isRunning
      ? `<span class="cs-status running">● Выполняется...</span>`
      : this.lastExitCode === null
        ? `<span class="cs-status idle">${this.capabilities.seatbelt ? 'Seatbelt ON · без сети' : 'Sandbox'}</span>`
        : this.lastExitCode === 0
          ? `<span class="cs-status ok">✓ Код 0 · ${this.lastDurationMs ?? 0} мс</span>`
          : `<span class="cs-status err">✕ Код ${this.lastExitCode} · ${this.lastDurationMs ?? 0} мс</span>`;

    const fileTabsHtml = this.files
      .filter((f) => !f.is_binary)
      .map((f) => {
        const act = f.path === this.activePath;
        const isStr = this.isStreamingIntoEditor && f.path === this.streamingFilePath;
        return `
          <div class="cs-file-tab ${act ? 'active' : ''} ${isStr ? 'is-streaming' : ''}" data-cs-file="${this.esc(f.path)}">
            ${isStr ? `<span class="cs-tab-live-dot"></span>` : ''}
            <span>${this.esc(f.path)}${act && this.isDirty && !isStr ? ' •' : ''}</span>
            ${
              !isStr && this.files.filter((x) => !x.is_binary).length > 1
                ? `<button class="cs-file-del" data-cs-del="${this.esc(f.path)}" title="Удалить файл">×</button>`
                : ''
            }
          </div>
        `;
      })
      .join('');

    const rtUpper = this.runtime === 'rust' ? 'RUST' : this.runtime === 'node' ? 'NODE.JS' : 'PYTHON';
    const singleVisualArt =
      this.artifacts.length === 1 && (this.artifacts[0].kind === 'svg' || this.artifacts[0].kind === 'image')
        ? this.artifacts[0]
        : null;

    const previewPaneHtml =
      this.runtime === 'web'
        ? `
          <div class="cs-preview-head">
            <span>LIVE PREVIEW · HTML / THREE.JS</span>
            <span class="cs-preview-meta">iframe sandbox · offline Three.js</span>
          </div>
          <div class="cs-iframe-wrap">
            ${
              this.iframeHtmlDoc
                ? `<iframe id="cs-live-iframe" class="cs-live-iframe" sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>`
                : `<div class="cs-preview-empty">Нажмите «▶ Запустить» для рендера HTML / Three.js сцены.</div>`
            }
          </div>
        `
        : this.artifactHtmlDoc
          ? `
            <div class="cs-preview-head">
              <span>${rtUpper} LIVE PREVIEW · ${this.esc(this.artifactHtmlPath)}</span>
              <span class="cs-preview-meta">интерактивный вывод из ${this.esc(this.activePath)}</span>
            </div>
            <div class="cs-iframe-wrap">
              <iframe id="cs-live-iframe" class="cs-live-iframe" sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>
            </div>
          `
          : singleVisualArt
            ? `
              <div class="cs-preview-head">
                <span>${rtUpper} PREVIEW · ${this.esc(singleVisualArt.path)}</span>
                <a href="${this.esc(singleVisualArt.url)}" target="_blank" rel="noopener" class="cs-preview-meta" style="color:#7dd3fc;text-decoration:none;">Открыть ↗</a>
              </div>
              <div class="cs-hero-preview-wrap">
                <a href="${this.esc(singleVisualArt.url)}" target="_blank" rel="noopener" class="cs-hero-link">
                  <img src="${this.esc(singleVisualArt.url)}" alt="${this.esc(singleVisualArt.path)}" class="cs-hero-img" />
                </a>
              </div>
            `
            : this.artifacts.length > 0
              ? `
                <div class="cs-preview-head">
                  <span>${rtUpper} ПРЕВЬЮ И АРТЕФАКТЫ (${this.artifacts.length})</span>
                  <span class="cs-preview-meta">SVG / HTML / PNG / matplotlib</span>
                </div>
                <div class="cs-artifacts-grid">
                  ${this.artifacts
                    .map((a) => {
                      if (a.kind === 'image' || a.kind === 'svg') {
                        return `
                          <div class="cs-art-card">
                            <div class="cs-art-name">${this.esc(a.path)}</div>
                            <a href="${this.esc(a.url)}" target="_blank" rel="noopener">
                              <img src="${this.esc(a.url)}" alt="${this.esc(a.path)}" class="cs-art-img" />
                            </a>
                          </div>
                        `;
                      }
                      if (a.kind === 'html') {
                        return `
                          <div class="cs-art-card">
                            <div class="cs-art-name">${this.esc(a.path)}</div>
                            <iframe src="${this.esc(a.url)}" class="cs-art-iframe" sandbox="allow-scripts"></iframe>
                          </div>
                        `;
                      }
                      return `
                        <div class="cs-art-card">
                          <a href="${this.esc(a.url)}" target="_blank" rel="noopener" class="cs-art-link">${this.esc(a.path)} (${(a.size / 1024).toFixed(1)} КБ) ↗</a>
                        </div>
                      `;
                    })
                    .join('')}
                </div>
              `
              : `
                <div class="cs-preview-head">
                  <span>ПРЕВЬЮ И АРТЕФАКТЫ · ${rtUpper}</span>
                  <span class="cs-preview-meta">${
                    this.runtime === 'python'
                      ? 'plt.show() автоматически сохранит график сюда'
                      : this.runtime === 'rust'
                        ? 'rustc -O · preview.svg / preview.html / preview.ppm + #[test]'
                        : 'Node.js · preview.svg / preview.html'
                  }</span>
                </div>
                <div class="cs-preview-empty">
                  ${
                    this.runtime === 'rust'
                      ? 'Rust рисует прямо в это превью: сохраняйте графику в <code>preview.svg</code>, интерактивный Canvas/3D в <code>preview.html</code> или растр в <code>preview.ppm</code> (авто-PNG). Юнит-тесты <code>#[test]</code> прогоняются автоматически.'
                      : this.runtime === 'node'
                        ? 'Node.js может сохранять графику в <code>preview.svg</code> или <code>preview.html</code> — она сразу появится здесь.'
                        : 'Здесь появятся графики <code>matplotlib</code> (<code>plt.show()</code>), изображения или HTML-вывод программы.'
                  }
                </div>
              `;

    this.hostEl.innerHTML = `
      <div class="cs-shell">
        <div class="cs-topbar">
          <div class="cs-rt-group">
            ${(
              [
                ['python', 'Python'],
                ['web', 'HTML / Three.js'],
                ['node', 'Node.js'],
                ['rust', 'Rust'],
              ] as Array<[SandboxRuntime, string]>
            )
              .map(
                ([rt, lbl]) => `
                  <button class="cs-rt-btn ${this.runtime === rt ? 'active' : ''}" data-cs-rt="${rt}">
                    ${lbl}${rt === 'rust' && !this.capabilities.rust ? ' ⏳' : ''}
                  </button>
                `,
              )
              .join('')}
          </div>
          <div class="cs-actions">
            ${statusBadge}
            <button
              class="cs-btn ${this.multiAgentEnabled ? 'team-on' : 'autofix-off'}"
              id="cs-btn-team"
              title="Мульти-агентный режим: после Кодера подключается агент-Ревьюер со своим изолированным KV-Cache и Vision-проверкой превью"
            >
              ${this.multiAgentEnabled ? '● Кодер+Ревьюер' : '○ Соло: Кодер'}
            </button>
            <button
              class="cs-btn ${this.split3DEnabled ? 'split3d-on' : ''}"
              id="cs-btn-3d-split"
              title="Открыть живое 3D-окно орбиты агентов и башни слоёв прямо над редактором"
            >
              ${this.split3DEnabled ? '◈ 3D-Агент: ВКЛ' : '◈ 3D-Агент'}
            </button>
            <button
              class="cs-btn ${this.autoFixEnabled ? 'autofix-on' : 'autofix-off'}"
              id="cs-btn-autofix"
              title="Автоматически запускать тесты после ответа модели и отдавать ошибки модели на самоисправление (до 3 попыток)"
            >
              ${this.autoFixEnabled ? '● Авто-тест' : '○ Авто-тест'}
            </button>
            <button class="cs-btn fix" id="cs-btn-fix" style="${hasErr ? '' : 'display:none;'}" title="Отправить код и ошибку активной модели для исправления">
              ✦ Исправить в LLM
            </button>
            ${
              this.undoStack.length > 0
                ? `<button class="cs-btn undo" id="cs-btn-undo" title="Откатить последнюю правку файла">↶ Откатить</button>`
                : ''
            }
            ${
              this.isRunning
                ? `<button class="cs-btn stop" id="cs-btn-stop">■ Стоп</button>`
                : `<button class="cs-btn run" id="cs-btn-run" title="Запустить (Cmd+Enter)">▶ Запустить</button>`
            }
            <button class="cs-btn" id="cs-btn-reset" title="Сбросить на шаблон текущего языка">Шаблон</button>
          </div>
        </div>
        ${
          this.isStreamingIntoEditor
            ? `<div class="cs-stream-banner">
                <span class="gen-spinner sm"></span>
                <span id="cs-stream-status">✎ Пишет в ${this.esc(this.streamingFilePath)} · ${lineCount} стр.</span>
              </div>`
            : ''
        }
        ${
          this.autoFixStatus
            ? `<div class="cs-test-banner ${this.autoFixStatus.kind}">
                <span class="cs-test-banner-left">
                  ${
                    this.autoFixStatus.kind === 'testing' || this.autoFixStatus.kind === 'fixing'
                      ? `<span class="gen-spinner sm"></span>`
                      : ''
                  }
                  <span>${this.esc(this.autoFixStatus.text)}</span>
                </span>
                ${
                  this.autoFixStatus.kind === 'passed' || this.autoFixStatus.kind === 'failed'
                    ? `<button class="cs-mini-btn" id="cs-btn-dismiss-test">×</button>`
                    : ''
                }
              </div>`
            : ''
        }
        ${
          this.patchBannerText
            ? `<div class="cs-patch-banner"><span>${this.esc(this.patchBannerText)}</span><button class="cs-mini-btn" id="cs-btn-dismiss-patch">×</button></div>`
            : ''
        }

        <div class="cs-workspace">
          <div class="cs-editor-pane ${this.isStreamingIntoEditor ? 'streaming' : ''}">
            <div class="cs-file-bar">
              <div class="cs-file-tabs">${fileTabsHtml}</div>
              <button class="cs-new-file-btn" id="cs-btn-newfile" title="Создать новый файл">+</button>
            </div>
            <div class="cs-code-wrap">
              <pre class="cs-gutter" id="cs-gutter">${gutterNums}</pre>
              <textarea
                class="cs-textarea"
                id="cs-textarea"
                spellcheck="false"
                autocomplete="off"
                autocorrect="off"
                autocapitalize="off"
              >${this.esc(this.editorContent)}</textarea>
            </div>
          </div>

          <div class="cs-output-pane">
            <div class="cs-preview-box">${previewPaneHtml}</div>
            <div class="cs-console-box">
              <div class="cs-console-head">
                <span>ТЕРМИНАЛ / STDOUT</span>
                <button class="cs-mini-btn" id="cs-btn-clear-log">Очистить</button>
              </div>
              <pre class="cs-console-body" id="cs-console-body">${this.buildConsoleHtml()}</pre>
            </div>
          </div>
        </div>
      </div>
    `;

    // Populate sandboxed iframe srcdoc safely (both HTML/Three.js and Rust/Python/Node HTML preview artifacts)
    const activeIframeDoc = this.runtime === 'web' ? this.iframeHtmlDoc : this.artifactHtmlDoc;
    if (activeIframeDoc) {
      const ifr = document.getElementById('cs-live-iframe') as HTMLIFrameElement | null;
      if (ifr) {
        ifr.srcdoc = activeIframeDoc;
      }
    }

    // Bind events
    this.hostEl.querySelectorAll<HTMLButtonElement>('[data-cs-rt]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextRt = btn.dataset.csRt as SandboxRuntime;
        if (nextRt === this.runtime) return;
        const matchFile = this.files.find((f) => !f.is_binary && this.inferRuntime(f.path) === nextRt);
        if (matchFile) {
          this.saveCurrentFile().then(() => {
            this.runtime = nextRt;
            this.activePath = matchFile.path;
            this.editorContent = matchFile.content || '';
            this.isDirty = false;
            this.autoFixStatus = null;
            this.patchBannerText = '';
            this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
            this.render();
          });
        } else {
          this.switchTemplate(nextRt);
        }
      });
    });

    document.getElementById('cs-btn-team')?.addEventListener('click', () => {
      this.multiAgentEnabled = !this.multiAgentEnabled;
      this.callbacks.onToggleMultiAgent?.(this.multiAgentEnabled);
      this.render();
    });
    document.getElementById('cs-btn-3d-split')?.addEventListener('click', () => {
      this.split3DEnabled = !this.split3DEnabled;
      this.callbacks.onToggle3DSplit?.(this.split3DEnabled);
      this.render();
    });
    document.getElementById('cs-btn-autofix')?.addEventListener('click', () => {
      this.autoFixEnabled = !this.autoFixEnabled;
      this.render();
    });
    document.getElementById('cs-btn-dismiss-test')?.addEventListener('click', () => {
      this.autoFixStatus = null;
      this.render();
    });

    document.getElementById('cs-btn-run')?.addEventListener('click', () => this.runActiveCode());
    document.getElementById('cs-btn-stop')?.addEventListener('click', () => this.stopRun());
    document.getElementById('cs-btn-reset')?.addEventListener('click', () => this.switchTemplate(this.runtime));
    document.getElementById('cs-btn-undo')?.addEventListener('click', () => this.undoLastEdit());
    document.getElementById('cs-btn-dismiss-patch')?.addEventListener('click', () => {
      this.patchBannerText = '';
      this.render();
    });
    document.getElementById('cs-btn-clear-log')?.addEventListener('click', () => {
      this.consoleEntries = [];
      this.renderConsoleOnly();
    });
    document.getElementById('cs-btn-fix')?.addEventListener('click', () => {
      this.callbacks.onRequestFixWithLLM(
        this.editorContent,
        this.activePath,
        this.runtime,
        this.lastErrorLog || 'Программа завершилась с ошибкой.',
      );
    });

    document.getElementById('cs-btn-newfile')?.addEventListener('click', async () => {
      if (!this.sessionId) return;
      const defaultName = this.runtime === 'python' ? 'utils.py' : this.runtime === 'rust' ? 'lib.rs' : 'script.js';
      const name = window.prompt(tr('Имя нового файла в песочнице:', 'New sandbox file name:'), defaultName)?.trim();
      if (!name) return;
      await this.saveCurrentFile();
      await saveSandboxFile(this.sessionId, name, '');
      const listed = await listSandboxFiles(this.sessionId);
      this.files = listed.files;
      this.activePath = name;
      this.editorContent = '';
      this.runtime = this.inferRuntime(name, this.runtime);
      this.isDirty = false;
      this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
      this.render();
    });

    this.hostEl.querySelectorAll<HTMLElement>('[data-cs-file]').forEach((el) => {
      el.addEventListener('click', async () => {
        const p = el.dataset.csFile || '';
        if (!p || p === this.activePath) return;
        await this.saveCurrentFile();
        const found = this.files.find((f) => f.path === p);
        if (found) {
          this.activePath = found.path;
          this.editorContent = found.content || '';
          this.runtime = this.inferRuntime(found.path, this.runtime);
          this.isDirty = false;
          this.callbacks.onActiveFileChanged?.(this.activePath, this.runtime);
          this.render();
        }
      });
    });

    this.hostEl.querySelectorAll<HTMLButtonElement>('[data-cs-del]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const p = btn.dataset.csDel || '';
        if (!p || !this.sessionId) return;
        await deleteSandboxFile(this.sessionId, p);
        const listed = await listSandboxFiles(this.sessionId);
        this.files = listed.files;
        if (this.activePath === p) {
          const next = this.files.find((f) => !f.is_binary);
          this.activePath = next?.path || '';
          this.editorContent = next?.content || '';
        }
        this.render();
      });
    });

    const ta = document.getElementById('cs-textarea') as HTMLTextAreaElement | null;
    const gut = document.getElementById('cs-gutter');
    ta?.addEventListener('scroll', () => {
      if (gut) gut.scrollTop = ta.scrollTop;
      if (this.isStreamingIntoEditor) {
        this.streamingAutoScroll = ta.scrollHeight - ta.scrollTop - ta.clientHeight < 48;
      }
    });
    ta?.addEventListener('input', () => {
      this.editorContent = ta.value;
      this.isDirty = true;
      if (gut) {
        const cnt = Math.max(1, ta.value.split('\n').length);
        gut.textContent = Array.from({ length: cnt }, (_, i) => i + 1).join('\n');
      }
    });
    ta?.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault();
        this.runActiveCode();
        return;
      }
      if (e.key === 'Tab') {
        e.preventDefault();
        const s = ta.selectionStart;
        const end = ta.selectionEnd;
        ta.value = ta.value.slice(0, s) + '  ' + ta.value.slice(end);
        ta.selectionStart = ta.selectionEnd = s + 2;
        this.editorContent = ta.value;
        this.isDirty = true;
      }
    });
  }
}
