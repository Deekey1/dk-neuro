import {
  createSandboxSession,
  deleteSandboxFile,
  listSandboxFiles,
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

export interface CodeStudioCallbacks {
  onRequestFixWithLLM: (code: string, filename: string, runtime: SandboxRuntime, errorLog: string) => void;
  onActiveFileChanged?: (filename: string, runtime: SandboxRuntime) => void;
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
  private iframeMsgBound = false;
  private undoStack: Array<{ path: string; prevCode: string; label: string }> = [];
  private patchBannerText = '';
  private patchFlashTimer: number | null = null;

  constructor(hostEl: HTMLElement, callbacks: CodeStudioCallbacks) {
    this.hostEl = hostEl;
    this.callbacks = callbacks;
    this.bindIframeMessageBridge();
  }

  public isInitialized(): boolean {
    return this.sessionId !== null;
  }

  public getActiveContext(): { filename: string; runtime: SandboxRuntime; code: string } | null {
    if (!this.activePath) return null;
    return {
      filename: this.activePath,
      runtime: this.runtime,
      code: this.editorContent,
    };
  }

  public async ensureInitialized(template: SandboxRuntime = 'python'): Promise<void> {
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
            res.capabilities.rust ? ' · Rust OK' : ''
          })`,
        },
      ];
      this.render();
      if (this.runtime === 'web') {
        this.runActiveCode();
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
  ): Promise<void> {
    const rt = this.runtimeFromLang(langHint, code);
    const fname = this.defaultFileForRuntime(rt, langHint);
    if (!this.sessionId) {
      await this.ensureInitialized(rt);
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

  private runtimeFromLang(lang: string, code: string): SandboxRuntime {
    const l = lang.trim().toLowerCase();
    if (l === 'rust' || l === 'rs') return 'rust';
    if (l === 'html' || l === 'htm' || l === 'svg' || l === 'three' || l === 'threejs') return 'web';
    if (l === 'js' || l === 'javascript' || l === 'ts' || l === 'node') {
      if (code.includes("from 'three'") || code.includes('from "three"') || code.includes('document.')) {
        return 'web';
      }
      return 'node';
    }
    if (l === 'python' || l === 'py') return 'python';
    if (code.trimStart().startsWith('<!doctype') || code.trimStart().startsWith('<html') || code.includes('THREE.')) {
      return 'web';
    }
    if (code.includes('fn main()')) return 'rust';
    return 'python';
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
      if (d.level === 'error') {
        const msg = `${d.text}\n`;
        this.consoleEntries.push({ kind: 'stderr', text: msg });
        this.lastErrorLog += msg;
        this.lastExitCode = 1;
      } else {
        this.consoleEntries.push({ kind: 'stdout', text: `${d.text}\n` });
      }
      this.renderConsoleOnly();
    });
  }

  private buildSandboxedHtml(rawCode: string): string {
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
    "three": "${origin}/api/sandbox/vendor/three.module.js",
    "three/addons/": "${origin}/api/sandbox/vendor/addons/",
    "three/examples/jsm/": "${origin}/api/sandbox/vendor/addons/"
  }
}
</script>
<script>
(function(){
  const post = (level, args) => {
    try {
      const txt = args.map(a => typeof a === 'object' ? JSON.stringify(a) : String(a)).join(' ');
      window.parent.postMessage({ __dkSandbox: true, level, text: txt }, '*');
    } catch (_) {}
  };
  const origLog = console.log, origWarn = console.warn, origErr = console.error;
  console.log = (...a) => { origLog.apply(console, a); post('log', a); };
  console.warn = (...a) => { origWarn.apply(console, a); post('log', ['[warn]', ...a]); };
  console.error = (...a) => { origErr.apply(console, a); post('error', a); };
  window.addEventListener('error', (e) => post('error', [e.message + (e.lineno ? ' (line ' + e.lineno + ')' : '')]));
  window.addEventListener('unhandledrejection', (e) => post('error', ['UnhandledPromise:', e.reason]));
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
    this.lastExitCode = null;
    this.lastDurationMs = null;
    this.lastErrorLog = '';
    await this.ensureInitialized(template);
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

  public async runActiveCode(): Promise<void> {
    if (!this.sessionId) {
      await this.ensureInitialized(this.runtime);
    }
    if (!this.sessionId) return;

    await this.saveCurrentFile();
    this.lastExitCode = null;
    this.lastDurationMs = null;
    this.lastErrorLog = '';
    this.artifacts = [];

    // Client-side sandboxed iframe execution for HTML / JS / Three.js / SVG
    if (this.runtime === 'web') {
      this.consoleEntries = [{ kind: 'sys', text: `▶ Live Preview (${this.activePath} · Three.js offline + iframe sandbox)\n` }];
      this.iframeHtmlDoc = this.buildSandboxedHtml(this.editorContent);
      this.lastExitCode = 0;
      this.lastDurationMs = 1;
      this.render();
      return;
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

    try {
      await streamSandboxRun(
        this.sessionId,
        { runtime: this.runtime, entry: this.activePath, timeout_sec: this.runtime === 'rust' ? 25 : 15 },
        (evt) => {
          if (evt.type === 'stdout' && evt.text) {
            this.consoleEntries.push({ kind: 'stdout', text: evt.text });
            this.renderConsoleOnly();
          } else if (evt.type === 'stderr' && evt.text) {
            this.consoleEntries.push({ kind: 'stderr', text: evt.text });
            this.lastErrorLog += evt.text;
            this.renderConsoleOnly();
          } else if (evt.type === 'error' && evt.message) {
            this.consoleEntries.push({ kind: 'stderr', text: `${evt.message}\n` });
            this.lastErrorLog += `${evt.message}\n`;
            this.lastExitCode = 1;
            this.renderConsoleOnly();
          } else if (evt.type === 'done') {
            this.lastExitCode = evt.exit_code ?? 0;
            this.lastDurationMs = evt.duration_ms ?? 0;
            this.artifacts = evt.artifacts || [];
            this.consoleEntries.push({
              kind: 'sys',
              text: `\n✓ Завершено: код ${this.lastExitCode} · ${this.lastDurationMs} мс${
                this.artifacts.length > 0 ? ` · артефактов: ${this.artifacts.length}` : ''
              }\n`,
            });
          }
        },
        ctrl.signal,
      );
      const listed = await listSandboxFiles(this.sessionId);
      this.files = listed.files;
    } catch (err) {
      if (!ctrl.signal.aborted) {
        const msg = `Ошибка выполнения: ${String(err)}\n`;
        this.consoleEntries.push({ kind: 'stderr', text: msg });
        this.lastErrorLog += msg;
        this.lastExitCode = 1;
      }
    } finally {
      this.isRunning = false;
      this.runAbortCtrl = null;
      this.render();
    }
  }

  public async stopRun(): Promise<void> {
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
        return `
          <div class="cs-file-tab ${act ? 'active' : ''}" data-cs-file="${this.esc(f.path)}">
            <span>${this.esc(f.path)}${act && this.isDirty ? ' •' : ''}</span>
            ${
              this.files.filter((x) => !x.is_binary).length > 1
                ? `<button class="cs-file-del" data-cs-del="${this.esc(f.path)}" title="Удалить файл">×</button>`
                : ''
            }
          </div>
        `;
      })
      .join('');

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
        : this.artifacts.length > 0
          ? `
            <div class="cs-preview-head">
              <span>АРТЕФАКТЫ И ГРАФИКИ (${this.artifacts.length})</span>
              <span class="cs-preview-meta">автозахват matplotlib / файлов</span>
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
              <span>ПРЕВЬЮ И АРТЕФАКТЫ</span>
              <span class="cs-preview-meta">${
                this.runtime === 'python'
                  ? 'plt.show() автоматически сохранит график сюда'
                  : this.runtime === 'rust'
                    ? 'rustc -O + изолированный запуск'
                    : 'Node.js песочница'
              }</span>
            </div>
            <div class="cs-preview-empty">
              Здесь появятся графики <code>matplotlib</code>, изображения или HTML-вывод программы.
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
          this.patchBannerText
            ? `<div class="cs-patch-banner"><span>${this.esc(this.patchBannerText)}</span><button class="cs-mini-btn" id="cs-btn-dismiss-patch">×</button></div>`
            : ''
        }

        <div class="cs-workspace">
          <div class="cs-editor-pane">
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

    // Populate sandboxed iframe srcdoc safely
    if (this.runtime === 'web' && this.iframeHtmlDoc) {
      const ifr = document.getElementById('cs-live-iframe') as HTMLIFrameElement | null;
      if (ifr) {
        ifr.srcdoc = this.iframeHtmlDoc;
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
            this.render();
          });
        } else {
          this.switchTemplate(nextRt);
        }
      });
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
      const name = window.prompt('Имя нового файла в песочнице:', defaultName)?.trim();
      if (!name) return;
      await this.saveCurrentFile();
      await saveSandboxFile(this.sessionId, name, '');
      const listed = await listSandboxFiles(this.sessionId);
      this.files = listed.files;
      this.activePath = name;
      this.editorContent = '';
      this.runtime = this.inferRuntime(name, this.runtime);
      this.isDirty = false;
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
