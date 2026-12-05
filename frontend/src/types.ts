export interface DKNeuroConfig {
  model_name: string;
  model_id?: string;
  unloaded?: boolean;
  is_gguf?: boolean;
  quant_tag?: string;
  has_engram?: boolean;
  supports_vision?: boolean;
  mmproj_name?: string | null;
  telemetry_mode?: string;
  is_looped?: boolean;
  is_moe?: boolean;
  vocab_size: number;
  block_size: number;
  d_model: number;
  n_layers: number;
  n_raw_layers?: number;
  n_physical_layers?: number;
  loop_start?: number;
  loop_end?: number;
  loop_num_passes?: number;
  sliding_window_size?: number;
  n_heads: number;
  n_raw_heads?: number;
  n_kv_heads?: number;
  head_dim?: number;
  rope_theta?: number;
  default_system_prompt?: string;
  n_experts: number;
  n_raw_experts?: number;
  top_k_experts: number;
  d_ff: number;
  dropout: number;
  aux_loss_coef: number;
}

export type FaultMode =
  | 'none'
  | 'false_refusal'
  | 'attention_blindness'
  | 'temp_chaos'
  | 'expert_ablation'
  | 'repetition_loop'
  | 'activation_noise';

export interface FaultConfig {
  mode: FaultMode;
  intensity: number;
  target_layer: number;
  disabled_expert: number;
}

export interface TensorStats {
  shape: number[];
  min: number;
  max: number;
  mean: number;
  std: number;
  norm: number;
}

export interface TokenMeta {
  pos: number;
  id: number;
  raw?: string;
  display: string;
  text?: string;
  kind?: string;
  role?: 'prompt' | 'generated';
  raw_pos?: number;
  rope_fast?: number;
  rope_mid?: number;
  rope_slow?: number;
}

export interface MergeTrace {
  chunk: string;
  steps: string[][];
  final: string[];
}

export interface TokenizationTrace {
  prompt: string;
  token_ids: number[];
  tokens: TokenMeta[];
  merge_traces: MergeTrace[];
  vocab_size: number;
}

export interface LogitLensPred {
  token_id: number;
  display: string;
  prob: number;
}

export interface SeqTokenXRay {
  pos: number;
  pred_id: number;
  pred_display: string;
  pred_prob: number;
  barcode: number[];
  norm: number;
}

export interface GqaTrace {
  n_q_heads: number;
  n_kv_heads: number;
  q_per_kv: number;
  q_rms_pre: number;
  q_rms_post: number;
  k_rms_pre: number;
  k_rms_post: number;
  kv_group_weights: number[];
  kv_focus_pos: number[];
}

export interface AttentionTrace {
  q_stats: TensorStats;
  k_stats: TensorStats;
  v_stats: TensorStats;
  out_stats: TensorStats;
  last_token_heads: number[][];
  last_token_mean: number[];
  matrix_mean: number[][];
  sink_share?: number;
  bos_sink_share?: number;
  gqa?: GqaTrace;
  fault: Record<string, unknown> | null;
}

export interface SwiGLUTrace {
  expert_id: number;
  d_ff: number;
  active_neurons: number;
  strong_neurons: number;
  gate_open_pct: number;
  strong_pct: number;
  gate_norm: number;
  up_norm: number;
  act_norm: number;
  barcode: number[];
}

export interface MoETrace {
  router_logits: number[];
  router_probs: number[];
  real_expert_ids?: number[];
  selected_experts: number[];
  selected_weights: number[];
  expert_output_norms: number[];
  seq_selected_experts: number[][];
  utilization_batch: number[];
  aux_loss: number;
  out_stats: TensorStats;
  top8_expert_ids?: number[];
  top8_probs?: number[];
  expert_hits?: Record<string, number>;
  unique_experts_used?: number;
  n_total_experts?: number;
  swiglu?: SwiGLUTrace | null;
  fault: Record<string, unknown> | null;
}

export interface AttributionTrace {
  attn_norm: number;
  moe_norm: number;
  attn_share: number;
  moe_share: number;
  attn_logit: number;
  moe_logit: number;
  chosen_display: string;
}

export interface CandidateToken {
  token_id: number;
  display: string;
  logit: number;
  raw_prob: number;
  pre_prob?: number;
  prob: number;
  filtered_by?: 'top_k' | 'top_p' | 'min_p' | null;
  rep_penalized?: boolean;
  is_chosen: boolean;
  is_greedy: boolean;
}

export interface SamplingInfo {
  temperature: number;
  top_k: number;
  top_p?: number;
  min_p?: number;
  repetition_penalty?: number;
  min_p_threshold?: number;
  top_p_cutoff_prob?: number;
  kept_count?: number;
  entropy: number;
  chosen_token_id: number;
  chosen_display: string;
  chosen_text: string;
  chosen_prob: number;
  chosen_raw_prob: number;
  greedy_token_id: number;
  greedy_display: string;
  greedy_raw_prob: number;
  deviated_from_greedy: boolean;
  candidates: CandidateToken[];
  fault: Record<string, unknown> | null;
}

export interface MicroStage {
  stage_id: string;
  kind: 'embed' | 'attention' | 'router' | 'moe' | 'sample';
  layer_idx: number;
  title: string;
  tensor_stats: TensorStats;
  active_barcode: number[];
  logit_lens: {
    active_top: LogitLensPred[];
    seq_tokens: SeqTokenXRay[];
  };
  attention?: AttentionTrace;
  router?: {
    logits: number[];
    probs: number[];
    selected_experts: number[];
    selected_weights: number[];
    seq_selected_experts: number[][];
  };
  moe?: MoETrace;
  refusal_cosine?: number;
  sampling?: SamplingInfo;
  fault: Record<string, unknown> | null;
}

export interface LayerTrace {
  layer_idx: number;
  real_layer_num?: number;
  attention: AttentionTrace;
  moe: MoETrace;
  attribution?: AttributionTrace;
  post_attn_lens: LogitLensPred[];
  post_moe_lens: LogitLensPred[];
  refusal_cosine: number;
  residual_fault: Record<string, unknown> | null;
}

export interface RagTrace {
  active: boolean;
  tokens: number;
  total_tokens: number;
  preview: string;
  layer_attention: number[];
  mean_attention: number;
  top_attended_tokens: Array<{ display: string; weight: number }>;
}

export interface VisionPatchInfo {
  idx: number;
  row: number;
  col: number;
  hex: string;
  rgb: [number, number, number];
  luma: number;
  edge: number;
  contrast: number;
  saturation: number;
  saliency: number;
}

export interface VisionTokenSummary {
  idx: number;
  label: string;
  hex: string;
  rgb: [number, number, number];
  saliency: number;
  source_patches: number[];
  center: [number, number];
}

export interface VisionInitInfo {
  image_id: string;
  orig_width: number;
  orig_height: number;
  width: number;
  height: number;
  aspect: number;
  patch_size_px: number;
  spatial_merge: number;
  raw_patches: [number, number];
  merged_grid: [number, number];
  vision_tokens_count: number;
  grid_cols: number;
  grid_rows: number;
  patches: VisionPatchInfo[];
  top_salient_indices: number[];
  visual_tokens: VisionTokenSummary[];
  dominant_colors: string[];
  mean_brightness: number;
  mean_edge_density: number;
  preview_data_url: string;
  supports_vision?: boolean;
  vision_mode?: 'native_mmproj' | 'metadata_only' | 'none';
  mmproj_name?: string | null;
}

export interface VisionStepTrace {
  active: boolean;
  mode: string;
  patch_weights: number[];
  visual_token_weights: number[];
  top_focus_patches: number[];
  active_visual_token_idx?: number;
  vision_attention_share: number;
}

export interface AttnSinkTrace {
  mean_sink_share: number;
  layer_sink_shares: number[];
  layer_bos_sinks: number[];
  sys_tokens: number;
}

export interface CausalMatrixTrace {
  size: number;
  tokens: string[];
  rows: number[][];
  sink_col: number[];
}

export interface LoopPassSummary {
  pass_idx: number;
  shelf_idx: number;
  top_pred: string;
  top_prob: number;
  top3: LogitLensPred[];
  state_norm: number;
  shift_from_prev: number;
  msg_gate_delta: number;
  msg_gate_retain: number;
  top_experts: number[];
}

export interface LoopShelfMeta {
  shelf_idx: number;
  visit_idx: number;
  physical_layer: number;
  pass_num: number;
  zone: 'entry' | 'loop' | 'exit';
  attn_type: 'sliding' | 'global';
  label: string;
}

export interface LoopCoreTrace {
  active: boolean;
  physical_layers: number;
  logical_layers: number;
  core_range: [number, number];
  num_passes: number;
  stored_params_b: number;
  active_unique_b: number;
  effective_compute_b: number;
  sliding_window_size: number;
  passes: LoopPassSummary[];
  layer_meta: LoopShelfMeta[];
}

export interface MemoryTurnTrace {
  turn_index: number;
  prompt_preview: string;
  answer_preview: string;
  user_tokens: number;
  assistant_tokens: number;
  total_tokens: number;
  kv_kb: number;
  layer_attention: number[];
  mean_attention: number;
  top_attended_tokens: Array<{ display: string; weight: number }>;
}

export interface StepMemoryInfo {
  turns_count: number;
  memory_tokens: number;
  current_tokens: number;
  total_context_tokens: number;
  kv_kb_per_token: number;
  kv_cache_mb: number;
  memory_kv_mb: number;
  gqa_saving_factor: number;
  total_recall_share: number;
  turns: MemoryTurnTrace[];
}

export interface TokenStepTrace {
  step_index: number;
  sequence_tokens: TokenMeta[];
  sep_pos: number | null;
  layers: LayerTrace[];
  micro_stages: MicroStage[];
  sampling: SamplingInfo;
  memory?: StepMemoryInfo;
  rag?: RagTrace | null;
  vision?: VisionStepTrace | null;
  attn_sink?: AttnSinkTrace;
  causal_matrix?: CausalMatrixTrace;
  loop_core?: LoopCoreTrace | null;
  partial_answer?: string;
  next_token_id: number;
}

export interface HealthyComparison {
  healthy_answer: string;
  healthy_first_token: string;
  healthy_first_prob: number;
  healthy_layer_thoughts: string[];
}

export interface GenerateTraceResponse {
  prompt: string;
  answer: string;
  tokenization: TokenizationTrace;
  vision_init?: VisionInitInfo | null;
  generated_token_ids: number[];
  generated_tokens: string[];
  steps: TokenStepTrace[];
  fault: FaultConfig;
  healthy_comparison: HealthyComparison | null;
  model_params: {
    total: number;
    active_per_token: number;
    experts_total: number;
    experts_active_per_layer: number;
  };
}

export interface ComponentKnowledgeItem {
  title: string;
  term: string;
  simple: string;
  technical: string;
  formula: string;
  what_to_watch: string;
}

export interface FaultKnowledgeItem {
  name: string;
  short: string;
  badge_color: string;
  why_simple: string;
  mechanism: string;
  real_world: string;
  where_to_look: string;
}

export interface ModelInfoResponse {
  model_config: DKNeuroConfig;
  params: {
    total: number;
    active_per_token: number;
    effective_compute_per_token?: number;
    experts_total: number;
    experts_active_per_layer: number;
  };
  device: string;
  active_profile?: string;
  active_model_id?: string;
  switching?: boolean;
  switching_target?: string | null;
  has_ultra_checkpoint?: boolean;
  qwen_status?: {
    ready: boolean;
    downloading: boolean;
    gb_done: number;
    gb_total: number;
    pct: number;
  };
  inkling_status?: {
    ready: boolean;
    downloading: boolean;
    gb_done: number;
    gb_total: number;
    pct: number;
  };
  train_step: number;
  loss_history: Array<{ step: number; ce_loss: number; aux_loss: number; perplexity: number }>;
  has_base_checkpoint: boolean;
  dataset_size: number;
  suggested_prompts: Array<{ lang: string; category: string; prompt: string }>;
  knowledge: {
    components: Record<string, ComponentKnowledgeItem>;
    faults: Record<FaultMode, FaultKnowledgeItem>;
  };
}

export interface TrainStepRecord {
  step: number;
  ce_loss: number;
  aux_loss: number;
  total_loss: number;
  perplexity: number;
  emb_grad_norm: number;
  layer_grads: Array<{
    layer_idx: number;
    attn_grad_norm: number;
    moe_grad_norm: number;
    expert_grad_norms: number[];
  }>;
  expert_utilization: number[][];
  sample: {
    prompt: string;
    answer: string;
    domain: string;
    lang: string;
  };
  step_time_ms: number;
  lr: number;
  probes?: Array<{ prompt: string; output: string }>;
}

export interface SceneVisibilityConfig {
  promptAnswer: boolean;
  tokens: boolean;
  memory: boolean;
  shelves: boolean;
  attention: boolean;
  residual: boolean;
  moe: boolean;
  summit: boolean;
  particles: boolean;
  labels: boolean;
  // 7 modern LLM mechanism blocks
  rope: boolean;
  gqa: boolean;
  attnMatrix: boolean;
  expertAtlas: boolean;
  samplingPlane: boolean;
  rag: boolean;
  attribution: boolean;
  loopCore: boolean;
  agents: boolean;
}

export interface HardwareInfo {
  ram_total_gb: number;
  disk_free_gb: number;
  disk_total_gb: number;
  device: string;
  accelerator: string;
  checkpoints_dir: string;
}

export interface ModelFitInfo {
  level: 'optimal' | 'tight' | 'heavy';
  label: string;
}

export interface ModelDownloadJob {
  model_id: string;
  name: string;
  source: string;
  repo_id?: string;
  status: 'queued' | 'downloading' | 'verifying' | 'ready' | 'error' | 'cancelled';
  bytes_done: number;
  bytes_total: number;
  gb_done: number;
  gb_total: number;
  pct: number;
  speed_mbps: number;
  eta_sec: number | null;
  current_file: string;
  files_done: number;
  files_total: number;
  error: string | null;
  started_at?: number;
}

export interface LibraryModelEntry {
  id: string;
  legacy_aliases?: string[];
  name: string;
  publisher: string;
  source: 'hf' | 'github' | 'local';
  repo_id: string;
  github_repo?: string | null;
  local_dir: string;
  local_path: string;
  verified: boolean;
  arch_family: string;
  engine_type?: string;
  gguf_quant?: string;
  params_total_b?: number;
  params_active_b?: number;
  params_effective_b?: number;
  layers?: number;
  physical_layers?: number;
  d_model?: number;
  d_ff?: number;
  n_heads?: number;
  n_kv_heads?: number;
  n_experts?: number;
  top_k_experts?: number;
  context_len?: number;
  vocab_size?: number;
  format?: string;
  disk_gb: number;
  disk_used_gb?: number;
  ram_gb?: number;
  est_tok_s_m4?: number;
  license?: string;
  languages?: string[];
  tags?: string[];
  summary?: string;
  features_3d?: string[];
  installed: boolean;
  active: boolean;
  supports_vision?: boolean;
  has_mmproj?: boolean;
  mmproj_filename?: string | null;
  missing_mmproj?: boolean;
  fit: ModelFitInfo;
  download: ModelDownloadJob | null;
  hf_url?: string | null;
  github_url?: string | null;
}

export interface ModelsLibraryResponse {
  hardware: HardwareInfo;
  active_model_id: string;
  models: LibraryModelEntry[];
  active_downloads: ModelDownloadJob[];
}

export interface RemoteSearchItem {
  source: 'hf' | 'github';
  repo_id: string;
  name: string;
  publisher: string;
  downloads?: number;
  likes?: number;
  stars?: number;
  gated?: boolean;
  has_safetensors?: boolean;
  has_gguf?: boolean;
  library?: string;
  description?: string;
  license?: string;
  tags?: string[];
  url: string;
}

export interface RemoteSearchResponse {
  source: 'hf' | 'github';
  query: string;
  results: RemoteSearchItem[];
  error?: string;
}

export interface GgufQuantOption {
  quant: string;
  disk_gb: number;
  ram_gb: number;
  files_count: number;
  fit: ModelFitInfo;
  recommended: boolean;
}

export interface RemoteInspectFile {
  filename: string;
  remote_path?: string;
  size_bytes: number;
  size_mb: number;
  url: string;
}

export interface RemoteInspectResponse {
  source: 'hf' | 'github';
  id?: string;
  repo_id?: string;
  github_repo?: string;
  name?: string;
  publisher?: string;
  local_dir?: string;
  url?: string;
  downloads?: number;
  likes?: number;
  stars?: number;
  description?: string;
  gated?: boolean;
  license?: string;
  params_total_b?: number;
  arch_family?: string;
  engine_type?: string;
  model_type?: string;
  is_gguf?: boolean;
  has_vision?: boolean;
  mmproj_filename?: string | null;
  selected_quant?: string;
  gguf_quants?: GgufQuantOption[];
  layers?: number;
  d_model?: number;
  d_ff?: number;
  n_heads?: number;
  n_kv_heads?: number;
  n_experts?: number;
  top_k_experts?: number;
  context_len?: number;
  vocab_size?: number;
  quantization?: string | null;
  disk_gb?: number;
  ram_gb?: number;
  fit?: ModelFitInfo;
  compatible: boolean;
  compat_note: string;
  files?: RemoteInspectFile[];
  files_count?: number;
  linked_hf_repos?: string[];
  release_tag?: string | null;
  error?: string;
}

export interface InspectedElement {
  kind:
    | 'tokenizer'
    | 'embedding'
    | 'attention'
    | 'router'
    | 'expert'
    | 'residual'
    | 'logit_lens'
    | 'sampling'
    | 'training'
    | 'memory'
    | 'rope'
    | 'gqa'
    | 'attn_matrix'
    | 'expert_atlas'
    | 'sampling_filters'
    | 'rag'
    | 'vision'
    | 'attribution'
    | 'loop_core'
    | 'agent_capsule'
    | 'agent_tool'
    | 'param_temperature'
    | 'param_top_k'
    | 'param_top_p'
    | 'param_min_p'
    | 'param_rep_penalty'
    | 'param_max_tokens';
  layerIdx?: number;
  expertIdx?: number;
  tokenPos?: number;
  candidateIdx?: number;
  memoryTurnIdx?: number;
  agentRole?: AgentRole;
  agentToolKind?: AgentToolNodeKind;
  agentStepIdx?: number;
  label: string;
}

export type AgentRole = 'coder' | 'reviewer';

export type AgentToolNodeKind = 'files' | 'editor' | 'sandbox' | 'vision';

export type AgentLoopPhase =
  | 'idle'
  | 'plan'
  | 'coding'
  | 'tool_call'
  | 'executing'
  | 'observing'
  | 'reviewing'
  | 'revise'
  | 'approved';

export interface AgentCapsuleState {
  role: AgentRole;
  title: string;
  status: string;
  kvTokens: number;
  kvMb: number;
  turns: number;
  toolCalls: number;
  lastAction: string;
  verdict?: 'APPROVE' | 'REVISE' | null;
}

export interface AgentTimelineStep {
  id: number;
  role: AgentRole;
  phase: AgentLoopPhase;
  tool?: AgentToolNodeKind | null;
  title: string;
  detail: string;
  ok: boolean;
  tokensUsed?: number;
  durationMs?: number;
  verdict?: 'APPROVE' | 'REVISE' | null;
  handoffTo?: AgentRole | null;
  screenshotUrl?: string | null;
  timestamp: number;
}

export interface AgentSceneState {
  visible: boolean;
  multiAgent: boolean;
  activeRole: AgentRole;
  phase: AgentLoopPhase;
  activeTool: AgentToolNodeKind | null;
  toolDirection: 'out' | 'exec' | 'return' | 'idle';
  toolStatusOk: boolean;
  handoffFrom: AgentRole | null;
  handoffTo: AgentRole | null;
  handoffLabel: string;
  handoffStamp: number;
  visionPulseStamp: number;
  agents: Record<AgentRole, AgentCapsuleState>;
}

export type SandboxRuntime = 'python' | 'web' | 'node' | 'rust';

export interface SandboxFileInfo {
  path: string;
  size: number;
  is_binary: boolean;
  content?: string;
}

export interface SandboxArtifact {
  path: string;
  size: number;
  kind: 'image' | 'html' | 'svg' | 'text' | 'other';
  url: string;
}

export interface SandboxCapabilities {
  python: boolean;
  node: boolean;
  rust: boolean;
  seatbelt: boolean;
  threejs_local: boolean;
}

export interface SandboxSessionResponse {
  session_id: string;
  files: SandboxFileInfo[];
  capabilities: SandboxCapabilities;
}

export interface SandboxRunStreamEvent {
  type: 'start' | 'stdout' | 'stderr' | 'done' | 'error';
  text?: string;
  runtime?: SandboxRuntime;
  entry?: string;
  exit_code?: number;
  duration_ms?: number;
  timed_out?: boolean;
  artifacts?: SandboxArtifact[];
  message?: string;
}
