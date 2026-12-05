import type {
  FaultConfig,
  GenerateTraceResponse,
  ModelDownloadJob,
  ModelInfoResponse,
  ModelsLibraryResponse,
  RemoteInspectResponse,
  RemoteSearchResponse,
  SandboxFileInfo,
  SandboxRunStreamEvent,
  SandboxRuntime,
  SandboxSessionResponse,
  TokenStepTrace,
  TokenizationTrace,
  TrainStepRecord,
  VisionInitInfo,
} from './types';

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch('/api/info');
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export async function streamGenerateTrace(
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
  handlers: {
    onInit: (evt: {
      prompt: string;
      tokenization: TokenizationTrace;
      vision_init?: VisionInitInfo | null;
      fault: FaultConfig;
      model_params: ModelInfoResponse['params'];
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
  },
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/generate_stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream error: ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nlIdx: number;
    while ((nlIdx = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, nlIdx).trim();
      buffer = buffer.slice(nlIdx + 1);
      if (!line) continue;
      const evt = JSON.parse(line);
      if (evt.type === 'init') {
        handlers.onInit(evt);
      } else if (evt.type === 'step') {
        handlers.onStep(evt);
      } else if (evt.type === 'delta') {
        handlers.onDelta?.(evt);
      } else if (evt.type === 'done') {
        handlers.onDone(evt);
      } else if (evt.type === 'error') {
        throw new Error(evt.message || 'Backend stream error');
      }
    }
  }
}

export async function fetchGenerateTrace(params: {
  prompt: string;
  max_new_tokens?: number;
  temperature?: number;
  top_k?: number;
  fault?: FaultConfig;
}): Promise<GenerateTraceResponse> {
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(`Generate error: ${res.status}`);
  return res.json();
}

export async function fetchTokenize(prompt: string): Promise<TokenizationTrace> {
  const res = await fetch('/api/tokenize', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) throw new Error(`Tokenize error: ${res.status}`);
  return res.json();
}

export async function postResetModel(): Promise<{
  status: string;
  step: number;
  probes: Array<{ prompt: string; output: string }>;
}> {
  const res = await fetch('/api/model/reset', { method: 'POST' });
  if (!res.ok) throw new Error(`Reset error: ${res.status}`);
  return res.json();
}

export async function postRestoreModel(): Promise<{
  status: string;
  step: number;
  probes: Array<{ prompt: string; output: string }>;
  loss_history: Array<{ step: number; ce_loss: number; aux_loss: number; perplexity: number }>;
}> {
  const res = await fetch('/api/model/restore', { method: 'POST' });
  if (!res.ok) throw new Error(`Restore error: ${res.status}`);
  return res.json();
}

export async function postSingleTrainStep(): Promise<TrainStepRecord> {
  const res = await fetch('/api/train/step', { method: 'POST' });
  if (!res.ok) throw new Error(`Train step error: ${res.status}`);
  return res.json();
}

export async function postLoadUltraCheckpoint(): Promise<{
  status: string;
  profile?: string;
  step?: number;
  expected_path?: string;
  probes?: Array<{ prompt: string; output: string }>;
}> {
  const res = await fetch('/api/model/load_ultra', { method: 'POST' });
  if (!res.ok) throw new Error(`Load ultra error: ${res.status}`);
  return res.json();
}

export async function postSwitchModel(target: string): Promise<{
  status: string;
  profile?: string;
  model_id?: string;
}> {
  const res = await fetch('/api/model/switch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target }),
  });
  if (!res.ok) throw new Error(`Switch model error: ${res.status}`);
  return res.json();
}

export async function postUnloadModel(): Promise<{
  status: string;
  previous_model_id?: string;
  previous_profile?: string;
  active_profile?: string;
  active_model_id?: string;
}> {
  const res = await fetch('/api/model/unload', { method: 'POST' });
  if (!res.ok) throw new Error(`Unload model error: ${res.status}`);
  return res.json();
}

export async function fetchModelsLibrary(): Promise<ModelsLibraryResponse> {
  const res = await fetch('/api/models/library');
  if (!res.ok) throw new Error(`Library error: ${res.status}`);
  return res.json();
}

export async function searchRemoteModels(
  query: string,
  source: 'hf' | 'github' = 'hf',
): Promise<RemoteSearchResponse> {
  const qs = new URLSearchParams({ q: query, source, limit: '18' }).toString();
  const res = await fetch(`/api/models/search?${qs}`);
  if (!res.ok) throw new Error(`Search error: ${res.status}`);
  return res.json();
}

export async function inspectRemoteModel(
  ref: string,
  source: 'auto' | 'hf' | 'github' = 'auto',
  token?: string,
  quant?: string,
): Promise<RemoteInspectResponse> {
  const res = await fetch('/api/models/inspect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ref, source, token: token || null, quant: quant || null }),
  });
  if (!res.ok) throw new Error(`Inspect error: ${res.status}`);
  return res.json();
}

export async function startModelDownload(params: {
  model_id?: string;
  source?: string;
  repo_id?: string;
  token?: string;
  quant?: string;
}): Promise<{ status: string; job?: ModelDownloadJob; message?: string }> {
  const res = await fetch('/api/models/download', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(`Download error: ${res.status}`);
  return res.json();
}

export async function cancelModelDownload(model_id: string): Promise<{ status: string; model_id: string }> {
  const res = await fetch('/api/models/download/cancel', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_id }),
  });
  if (!res.ok) throw new Error(`Cancel error: ${res.status}`);
  return res.json();
}

export async function deleteInstalledModel(
  model_id: string,
): Promise<{ status: string; model_id?: string; freed_gb?: number; message?: string }> {
  const res = await fetch(`/api/models/${encodeURIComponent(model_id)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Delete error: ${res.status}`);
  return res.json();
}

export async function ensureModelMmproj(
  model_id: string,
): Promise<{ status: string; mmproj?: string; job?: ModelDownloadJob }> {
  const res = await fetch(`/api/models/${encodeURIComponent(model_id)}/ensure_mmproj`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`Ensure mmproj error: ${res.status}`);
  return res.json();
}

export async function analyzeVisionImage(imageDataUrl: string): Promise<VisionInitInfo> {
  const res = await fetch('/api/vision/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: imageDataUrl }),
  });
  if (!res.ok) throw new Error(`Vision analyze error: ${res.status}`);
  return res.json();
}

// --- Coding Sandbox API ---
export async function createSandboxSession(template: SandboxRuntime = 'python'): Promise<SandboxSessionResponse> {
  const res = await fetch('/api/sandbox/session', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ template }),
  });
  if (!res.ok) throw new Error(`Sandbox session error: ${res.status}`);
  return res.json();
}

export async function listSandboxFiles(sessionId: string): Promise<{ files: SandboxFileInfo[] }> {
  const res = await fetch(`/api/sandbox/${encodeURIComponent(sessionId)}/files`);
  if (!res.ok) throw new Error(`Sandbox list files error: ${res.status}`);
  return res.json();
}

export async function saveSandboxFile(
  sessionId: string,
  path: string,
  content: string,
): Promise<{ status: string; path: string; size: number }> {
  const res = await fetch(`/api/sandbox/${encodeURIComponent(sessionId)}/file`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path, content }),
  });
  if (!res.ok) throw new Error(`Sandbox save error: ${res.status}`);
  return res.json();
}

export async function deleteSandboxFile(sessionId: string, path: string): Promise<{ status: string }> {
  const res = await fetch(
    `/api/sandbox/${encodeURIComponent(sessionId)}/file?path=${encodeURIComponent(path)}`,
    { method: 'DELETE' },
  );
  if (!res.ok) throw new Error(`Sandbox delete error: ${res.status}`);
  return res.json();
}

export async function stopSandboxRun(sessionId: string): Promise<{ status: string }> {
  const res = await fetch(`/api/sandbox/${encodeURIComponent(sessionId)}/stop`, { method: 'POST' });
  if (!res.ok) throw new Error(`Sandbox stop error: ${res.status}`);
  return res.json();
}

export async function streamSandboxRun(
  sessionId: string,
  params: { runtime: SandboxRuntime; entry: string; timeout_sec?: number },
  onEvent: (evt: SandboxRunStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/sandbox/${encodeURIComponent(sessionId)}/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`Sandbox run error: ${res.status}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      onEvent(JSON.parse(line));
    }
  }
}

export class TrainSocket {
  private ws: WebSocket | null = null;

  connect(handlers: {
    onStep: (msg: { steps_done: number; target_steps: number; data: TrainStepRecord }) => void;
    onComplete: (msg: { step: number; probes: Array<{ prompt: string; output: string }> }) => void;
    onReset?: (data: unknown) => void;
    onStatus?: (state: string) => void;
  }): Promise<void> {
    return new Promise((resolve, reject) => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        resolve();
        return;
      }
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${window.location.host}/ws/train`;
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => resolve();
      ws.onerror = (e) => reject(e);
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'train_step') handlers.onStep(msg);
          else if (msg.type === 'train_complete') handlers.onComplete(msg);
          else if (msg.type === 'reset' && handlers.onReset) handlers.onReset(msg.data);
          else if (msg.type === 'status' && handlers.onStatus) handlers.onStatus(msg.state);
        } catch (err) {
          console.error('WS parse error', err);
        }
      };
    });
  }

  send(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  close(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
