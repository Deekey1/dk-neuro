import knowledgeRaw from '../data/knowledgeFallback.json';
import { isEn, tr } from '../i18n/i18n';
import { KNOWLEDGE_EN } from '../i18n/knowledgeEn';
import type {
  CandidateToken,
  ComponentKnowledgeItem,
  DKNeuroConfig,
  FaultConfig,
  FaultKnowledgeItem,
  FaultMode,
  LayerTrace,
  LogitLensPred,
  MicroStage,
  ModelInfoResponse,
  SandboxFileInfo,
  SandboxRunStreamEvent,
  SandboxRuntime,
  SandboxSessionResponse,
  SamplingInfo,
  TensorStats,
  TokenMeta,
  TokenStepTrace,
  TokenizationTrace,
  VisionInitInfo,
  VisionPatchInfo,
  VisionStepTrace,
  VisionTokenSummary,
} from '../types';

const FALLBACK_KNOWLEDGE = knowledgeRaw as unknown as {
  components: Record<string, ComponentKnowledgeItem>;
  faults: Record<FaultMode, FaultKnowledgeItem>;
  suggested_prompts: Array<{ lang: string; category: string; prompt: string }>;
};

export function getFallbackKnowledge() {
  return isEn() ? KNOWLEDGE_EN : FALLBACK_KNOWLEDGE;
}

function hashStr(s: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function pseudoRand(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  const mx = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-30, Math.min(30, v - mx))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function makeStats(shape: number[], seed: number, scale = 1.0): TensorStats {
  const std = (0.38 + pseudoRand(seed + 1) * 0.42) * scale;
  const mean = (pseudoRand(seed + 2) - 0.5) * 0.14 * scale;
  const norm = Math.sqrt(Math.max(1, shape[shape.length - 1] || 64)) * std;
  return {
    shape,
    min: Number((mean - 2.6 * std).toFixed(3)),
    max: Number((mean + 2.7 * std).toFixed(3)),
    mean: Number(mean.toFixed(4)),
    std: Number(std.toFixed(4)),
    norm: Number(norm.toFixed(3)),
  };
}

function makeBarcode(seed: number, len = 16): number[] {
  const out: number[] = [];
  for (let i = 0; i < len; i++) {
    out.push(Number(((pseudoRand(seed * 31 + i * 7) - 0.5) * 2.0).toFixed(3)));
  }
  return out;
}

export function clientTokenize(prompt: string, vocabSize = 151936): TokenizationTrace {
  const rawChunks = prompt.match(/\s*[\p{L}\p{N}_]+|\s*[^\s\p{L}\p{N}_]|\s+/gu) || [];
  const subPieces: string[] = [];
  for (const ch of rawChunks) {
    const clean = ch.replace(/\n/g, '↵');
    if (clean.length <= 6) {
      subPieces.push(clean);
    } else {
      for (let i = 0; i < clean.length; i += 4) {
        subPieces.push(clean.slice(i, i + 4));
      }
    }
  }
  const tokens: TokenMeta[] = [
    { pos: 0, id: 1, raw: '<bos>', display: '<bos>', text: '', kind: 'special', role: 'prompt', rope_fast: 0, rope_mid: 0, rope_slow: 0 },
  ];
  const tokenIds: number[] = [1];
  const mergeTraces: TokenizationTrace['merge_traces'] = [];

  subPieces.slice(0, 64).forEach((piece, idx) => {
    const pos = idx + 1;
    const disp = piece.startsWith(' ') ? `▁${piece.slice(1)}` : piece;
    const id = 100 + (hashStr(piece) % Math.max(1000, vocabSize - 200));
    tokenIds.push(id);
    tokens.push({
      pos,
      id,
      raw: piece,
      display: disp || '▁',
      text: piece,
      kind: /^\s*\d+$/.test(piece) ? 'num' : /^\s*[^\p{L}\p{N}_]+$/u.test(piece) ? 'punct' : 'word',
      role: 'prompt',
      raw_pos: pos,
      rope_fast: Number((pos * 0.48).toFixed(3)),
      rope_mid: Number((pos * 0.12).toFixed(3)),
      rope_slow: Number((pos * 0.018).toFixed(3)),
    });
    if (mergeTraces.length < 8 && piece.trim().length > 1) {
      const chars = [...piece.trim()];
      mergeTraces.push({
        chunk: piece,
        steps: [chars, chars.length > 2 ? [chars.slice(0, 2).join(''), ...chars.slice(2)] : [piece.trim()]],
        final: [disp],
      });
    }
  });

  const sepPos = tokens.length;
  tokenIds.push(2);
  tokens.push({
    pos: sepPos,
    id: 2,
    raw: '<sep>',
    display: '<sep>',
    text: '',
    kind: 'special',
    role: 'prompt',
    rope_fast: Number((sepPos * 0.48).toFixed(3)),
    rope_mid: Number((sepPos * 0.12).toFixed(3)),
    rope_slow: Number((sepPos * 0.018).toFixed(3)),
  });

  return {
    prompt,
    token_ids: tokenIds,
    tokens,
    merge_traces: mergeTraces,
    vocab_size: vocabSize,
  };
}

export function buildTokenStepTrace(opts: {
  stepIndex: number;
  promptTokens: TokenMeta[];
  generatedTokens: string[];
  chosenText: string;
  chosenId: number;
  realCandidates?: Array<{ display: string; token_id: number; logit: number; prob: number }>;
  partialAnswer: string;
  config: DKNeuroConfig;
  temperature: number;
  topK: number;
  topP: number;
  minP: number;
  repPenalty: number;
  historyCount: number;
  historyTokensEst: number;
  ragText?: string | null;
  visionInfo?: VisionInitInfo | null;
  fault?: FaultConfig;
}): TokenStepTrace {
  const {
    stepIndex,
    promptTokens,
    generatedTokens,
    chosenText,
    chosenId,
    realCandidates,
    partialAnswer,
    config,
    temperature,
    topK,
    topP,
    minP,
    repPenalty,
    historyCount,
    historyTokensEst,
    ragText,
    visionInfo,
    fault,
  } = opts;

  const nLayers = Math.max(1, Math.min(8, config.n_layers || 6));
  const nHeads = Math.max(1, Math.min(8, config.n_heads || 6));
  const nExperts = Math.max(2, Math.min(8, config.n_experts || 4));
  const topKExp = Math.max(1, Math.min(nExperts, config.top_k_experts || 2));
  const rawExperts = config.n_raw_experts || 64;
  const seedBase = hashStr(`${chosenText}:${stepIndex}:${chosenId}`);

  const maxCtxDisplay = 26;
  const genMetas: TokenMeta[] = generatedTokens.map((gt, gi) => {
    const pos = promptTokens.length + gi;
    const disp = gt.replace(/\n/g, '↵').replace(/^ /, '▁') || '▁';
    return {
      pos,
      id: 100 + (hashStr(gt) % Math.max(1000, config.vocab_size - 200)),
      raw: gt,
      display: disp,
      text: gt,
      role: 'generated',
      raw_pos: pos,
      rope_fast: Number((pos * 0.48).toFixed(3)),
      rope_mid: Number((pos * 0.12).toFixed(3)),
      rope_slow: Number((pos * 0.018).toFixed(3)),
    };
  });
  const combined = [...promptTokens, ...genMetas];
  const seqTokens = combined.length > maxCtxDisplay
    ? [combined[0], ...combined.slice(-(maxCtxDisplay - 1))].map((t, i) => ({ ...t, pos: i }))
    : combined;
  const seqLen = Math.max(1, seqTokens.length);
  const sepPos = seqTokens.find((t) => t.display === '<sep>')?.pos ?? null;

  const chosenDisp = chosenText.replace(/\n/g, '↵').replace(/^ /, '▁') || '▁';
  const fallbackAlts = isEn()
    ? ['▁the', '▁is', '▁of', '▁for', '▁in', ',', '.', '▁—', '▁code', '▁model', '▁data', '▁and']
    : ['▁и', '▁в', '▁это', '▁для', '▁на', ',', '.', '▁—', '▁код', '▁модель', '▁данные', '▁с'];

  const rawCandSource =
    realCandidates && realCandidates.length > 0
      ? realCandidates
      : [
          {
            display: chosenDisp,
            token_id: chosenId,
            logit: 9.2 + pseudoRand(seedBase + 3) * 3.4,
            prob: 0,
          },
          ...fallbackAlts.slice(0, 7).map((alt, i) => ({
            display: alt === chosenDisp ? `${alt}_` : alt,
            token_id: 200 + ((seedBase + i * 97) % 12000),
            logit: 6.4 - i * 0.72 + (pseudoRand(seedBase + 10 + i) - 0.5) * 0.9,
            prob: 0,
          })),
        ];

  const baseRawProbs = softmax(rawCandSource.map((c) => c.logit));
  const scaledProbs = softmax(rawCandSource.map((c) => c.logit / Math.max(0.05, temperature)));
  let cumP = 0;
  const maxP = Math.max(...scaledProbs, 0.001);
  const minPThresh = minP * maxP;

  const candidates: CandidateToken[] = rawCandSource.map((c, idx) => {
    const rawProb = c.prob > 0 ? c.prob : baseRawProbs[idx];
    const preP = scaledProbs[idx];
    let filteredBy: CandidateToken['filtered_by'] = null;
    if (idx >= topK) filteredBy = 'top_k';
    else if (preP < minPThresh && idx > 0) filteredBy = 'min_p';
    else if (cumP >= topP && idx > 0) filteredBy = 'top_p';
    cumP += preP;
    return {
      token_id: c.token_id,
      display: c.display,
      logit: Number(c.logit.toFixed(3)),
      raw_prob: Number(rawProb.toFixed(4)),
      pre_prob: Number(preP.toFixed(4)),
      prob: filteredBy ? 0 : Number(preP.toFixed(4)),
      filtered_by: filteredBy,
      rep_penalized: false,
      is_chosen: idx === 0,
      is_greedy: idx === 0,
    };
  });
  const keptSum = candidates.reduce((a, b) => a + b.prob, 0) || 1;
  candidates.forEach((c) => {
    if (c.prob > 0) c.prob = Number((c.prob / keptSum).toFixed(4));
  });
  const entropy = -candidates.reduce((acc, c) => (c.raw_prob > 1e-6 ? acc + c.raw_prob * Math.log(c.raw_prob) : acc), 0);

  const sampling: SamplingInfo = {
    temperature,
    top_k: topK,
    top_p: topP,
    min_p: minP,
    repetition_penalty: repPenalty,
    min_p_threshold: Number(minPThresh.toFixed(4)),
    top_p_cutoff_prob: topP,
    kept_count: candidates.filter((c) => !c.filtered_by).length,
    entropy: Number(entropy.toFixed(3)),
    chosen_token_id: chosenId,
    chosen_display: chosenDisp,
    chosen_text: chosenText,
    chosen_prob: candidates[0]?.prob ?? 0.85,
    chosen_raw_prob: candidates[0]?.raw_prob ?? 0.82,
    greedy_token_id: candidates[0]?.token_id ?? chosenId,
    greedy_display: candidates[0]?.display ?? chosenDisp,
    greedy_raw_prob: candidates[0]?.raw_prob ?? 0.82,
    deviated_from_greedy: false,
    candidates,
    fault: fault && fault.mode !== 'none' ? { mode: fault.mode, intensity: fault.intensity } : null,
  };

  const makeSeqXRay = (prog: number, sSeed: number) =>
    seqTokens.map((tok, ti) => {
      const isLast = ti === seqLen - 1;
      const nextDisp = isLast ? chosenDisp : (seqTokens[ti + 1]?.display || chosenDisp);
      const earlyAlts = isEn()
        ? ['▁the', '▁in', '▁of', '▁to', '▁—', '▁for', '▁and', '▁tok']
        : ['▁и', '▁в', '▁на', '▁это', '▁—', '▁для', '▁с', '▁ток'];
      const disp =
        prog >= 0.45 || pseudoRand(sSeed + ti * 17) < prog + 0.2
          ? nextDisp
          : earlyAlts[(sSeed + ti) % earlyAlts.length];
      const baseP = isLast ? (candidates[0]?.raw_prob ?? 0.86) : (0.55 + pseudoRand(sSeed + ti * 23) * 0.38);
      const prob = Math.max(0.06, Math.min(0.98, 0.09 + prog * baseP * 0.88 + (pseudoRand(sSeed + ti * 7) - 0.5) * 0.08));
      return {
        pos: tok.pos,
        pred_id: isLast ? chosenId : (seqTokens[ti + 1]?.id || tok.id),
        pred_display: disp,
        pred_prob: Number(prob.toFixed(3)),
        barcode: makeBarcode(sSeed + ti * 31, 8),
        norm: Number((1.2 + prog * 2.4 + pseudoRand(sSeed + ti * 5) * 0.6).toFixed(2)),
      };
    });

  const layers: LayerTrace[] = [];
  const microStages: MicroStage[] = [
    {
      stage_id: 'embed',
      kind: 'embed',
      layer_idx: -1,
      title: 'Embedding + RoPE',
      tensor_stats: makeStats([seqLen, config.d_model || 2048], seedBase + 5, 0.85),
      active_barcode: makeBarcode(seedBase + 5),
      logit_lens: {
        active_top: candidates.slice(0, 3).map((c) => ({ token_id: c.token_id, display: c.display, prob: Number((c.raw_prob * 0.25).toFixed(3)) })),
        seq_tokens: makeSeqXRay(0.08, seedBase + 101),
      },
      fault: null,
    },
  ];

  const layerSinkShares: number[] = [];
  const nKvHeads = Math.max(1, Math.min(nHeads, config.n_kv_heads || 2));

  for (let l = 0; l < nLayers; l++) {
    const lSeed = seedBase + l * 193;
    const isFaultLayer = Boolean(fault && fault.mode !== 'none' && fault.target_layer === l);
    const headsWeights: number[][] = [];
    const meanWeights = new Array<number>(seqLen).fill(0);

    for (let h = 0; h < nHeads; h++) {
      const rawScores: number[] = [];
      for (let j = 0; j < seqLen; j++) {
        const bosBoost = j === 0 ? 1.45 + l * 0.15 : 0;
        const recency = (j / seqLen) * (1.2 + (h % 3) * 0.4);
        const semantic = pseudoRand(lSeed + h * 41 + j * 13) * 1.9;
        const blindDrop = isFaultLayer && fault?.mode === 'attention_blindness' && j > 0 ? -4.0 * fault.intensity : 0;
        rawScores.push(bosBoost + recency + semantic + blindDrop);
      }
      const sm = softmax(rawScores);
      headsWeights.push(sm.map((v) => Number(v.toFixed(4))));
      for (let j = 0; j < seqLen; j++) meanWeights[j] += sm[j] / nHeads;
    }
    const meanRounded = meanWeights.map((v) => Number(v.toFixed(4)));
    const bosSink = meanRounded[0] ?? 0.22;
    layerSinkShares.push(bosSink);

    const rLogits = Array.from({ length: nExperts }, (_, e) => {
      const base = (pseudoRand(lSeed + 500 + e * 17) - 0.35) * 4.2;
      if (isFaultLayer && fault?.mode === 'expert_ablation' && fault.disabled_expert === e) return -18;
      return Number(base.toFixed(3));
    });
    const rProbs = softmax(rLogits).map((v) => Number(v.toFixed(4)));
    const ranked = rProbs.map((p, idx) => ({ idx, p })).sort((a, b) => b.p - a.p);
    const selected = ranked.slice(0, topKExp).map((x) => x.idx);
    const selSum = ranked.slice(0, topKExp).reduce((a, b) => a + b.p, 0) || 1;
    const selWeights = ranked.slice(0, topKExp).map((x) => Number((x.p / selSum).toFixed(4)));
    const realExpIds = Array.from({ length: nExperts }, (_, e) => (l * 13 + e * 11 + (seedBase % 17)) % rawExperts);

    const progress = (l + 1) / nLayers;
    const lensTop: LogitLensPred[] = candidates.slice(0, 4).map((c, ci) => {
      const p = ci === 0
        ? Math.min(0.98, 0.14 + progress * (c.raw_prob * 0.85))
        : Math.max(0.01, (1 - progress * 0.55) * (0.28 / (ci + 1)));
      return { token_id: c.token_id, display: c.display, prob: Number(p.toFixed(3)) };
    });

    const attnNorm = Number((1.1 + pseudoRand(lSeed + 88) * 1.4).toFixed(3));
    const moeNorm = Number((1.3 + pseudoRand(lSeed + 99) * 1.9).toFixed(3));
    const totNorm = attnNorm + moeNorm;
    const refusalCos =
      fault?.mode === 'false_refusal' && l >= Math.floor(nLayers / 2)
        ? Number((0.42 + 0.35 * fault.intensity).toFixed(3))
        : Number(((pseudoRand(lSeed + 311) - 0.55) * 0.24).toFixed(3));

    const attnTrace: LayerTrace['attention'] = {
      q_stats: makeStats([seqLen, config.d_model || 2048], lSeed + 1),
      k_stats: makeStats([seqLen, (config.d_model || 2048) / 4], lSeed + 2),
      v_stats: makeStats([seqLen, (config.d_model || 2048) / 4], lSeed + 3),
      out_stats: makeStats([seqLen, config.d_model || 2048], lSeed + 4),
      last_token_heads: headsWeights,
      last_token_mean: meanRounded,
      matrix_mean: [meanRounded],
      sink_share: bosSink,
      bos_sink_share: bosSink,
      gqa: {
        n_q_heads: nHeads,
        n_kv_heads: nKvHeads,
        q_per_kv: Math.max(1, Math.round(nHeads / nKvHeads)),
        q_rms_pre: Number((1.15 + pseudoRand(lSeed + 61) * 0.4).toFixed(3)),
        q_rms_post: 1.0,
        k_rms_pre: Number((1.08 + pseudoRand(lSeed + 62) * 0.4).toFixed(3)),
        k_rms_post: 1.0,
        kv_group_weights: Array.from({ length: nKvHeads }, (_, g) => Number((0.35 + pseudoRand(lSeed + 70 + g) * 0.5).toFixed(3))),
        kv_focus_pos: Array.from({ length: nKvHeads }, (_, g) => Math.min(seqLen - 1, Math.floor(pseudoRand(lSeed + 75 + g) * seqLen))),
      },
      fault: isFaultLayer ? { mode: fault?.mode } : null,
    };

    const moeTrace: LayerTrace['moe'] = {
      router_logits: rLogits,
      router_probs: rProbs,
      real_expert_ids: realExpIds,
      selected_experts: selected,
      selected_weights: selWeights,
      expert_output_norms: Array.from({ length: nExperts }, (_, e) =>
        selected.includes(e) ? Number((1.4 + pseudoRand(lSeed + 600 + e) * 1.6).toFixed(3)) : 0.12,
      ),
      seq_selected_experts: [selected],
      utilization_batch: rProbs,
      aux_loss: Number((0.012 + pseudoRand(lSeed + 610) * 0.02).toFixed(4)),
      out_stats: makeStats([seqLen, config.d_model || 2048], lSeed + 620),
      top8_expert_ids: Array.from({ length: 8 }, (_, i) => (l * 17 + i * 9 + (seedBase % 29)) % rawExperts),
      top8_probs: softmax(Array.from({ length: 8 }, (_, i) => 2.5 - i * 0.35)).map((v) => Number(v.toFixed(4))),
      unique_experts_used: Math.min(rawExperts, 12 + stepIndex * 2),
      n_total_experts: rawExperts,
      swiglu: {
        expert_id: realExpIds[selected[0] ?? 0] ?? 0,
        d_ff: config.d_ff || 1536,
        active_neurons: Math.round((config.d_ff || 1536) * 0.31),
        strong_neurons: Math.round((config.d_ff || 1536) * 0.08),
        gate_open_pct: Number((26 + pseudoRand(lSeed + 700) * 18).toFixed(1)),
        strong_pct: Number((6 + pseudoRand(lSeed + 701) * 7).toFixed(1)),
        gate_norm: Number((1.6 + pseudoRand(lSeed + 702) * 0.8).toFixed(2)),
        up_norm: Number((1.4 + pseudoRand(lSeed + 703) * 0.7).toFixed(2)),
        act_norm: Number((1.9 + pseudoRand(lSeed + 704) * 0.9).toFixed(2)),
        barcode: makeBarcode(lSeed + 705, 16),
      },
      fault: isFaultLayer && fault?.mode === 'expert_ablation' ? { disabled_expert: fault.disabled_expert } : null,
    };

    layers.push({
      layer_idx: l,
      real_layer_num: Math.max(1, Math.round(((l + 1) / nLayers) * (config.n_raw_layers || nLayers))),
      attention: attnTrace,
      moe: moeTrace,
      attribution: {
        attn_norm: attnNorm,
        moe_norm: moeNorm,
        attn_share: Number((attnNorm / totNorm).toFixed(3)),
        moe_share: Number((moeNorm / totNorm).toFixed(3)),
        attn_logit: Number(((candidates[0]?.logit ?? 5) * (attnNorm / totNorm) * 0.25).toFixed(3)),
        moe_logit: Number(((candidates[0]?.logit ?? 5) * (moeNorm / totNorm) * 0.25).toFixed(3)),
        chosen_display: chosenDisp,
      },
      post_attn_lens: lensTop,
      post_moe_lens: lensTop,
      refusal_cosine: refusalCos,
      residual_fault: isFaultLayer ? { mode: fault?.mode } : null,
    });

    microStages.push({
      stage_id: `l${l}_attn`,
      kind: 'attention',
      layer_idx: l,
      title: `L${l + 1} Self-Attention`,
      tensor_stats: attnTrace.out_stats,
      active_barcode: makeBarcode(lSeed + 22),
      logit_lens: { active_top: lensTop.slice(0, 3), seq_tokens: makeSeqXRay(progress * 0.88, lSeed + 202) },
      attention: attnTrace,
      fault: attnTrace.fault,
    });
    microStages.push({
      stage_id: `l${l}_moe`,
      kind: 'moe',
      layer_idx: l,
      title: `L${l + 1} ${config.is_moe ? 'MoE' : 'SwiGLU FFN'}`,
      tensor_stats: moeTrace.out_stats,
      active_barcode: makeBarcode(lSeed + 33),
      logit_lens: { active_top: lensTop.slice(0, 3), seq_tokens: makeSeqXRay(progress, lSeed + 303) },
      moe: moeTrace,
      refusal_cosine: refusalCos,
      fault: moeTrace.fault,
    });
  }

  microStages.push({
    stage_id: 'sample',
    kind: 'sample',
    layer_idx: nLayers - 1,
    title: 'LM Head & Sampling',
    tensor_stats: makeStats([config.vocab_size], seedBase + 999),
    active_barcode: makeBarcode(seedBase + 999),
    logit_lens: { active_top: candidates.slice(0, 3).map((c) => ({ token_id: c.token_id, display: c.display, prob: c.prob })), seq_tokens: makeSeqXRay(1.0, seedBase + 909) },
    sampling,
    fault: sampling.fault,
  });

  const curTokens = promptTokens.length + generatedTokens.length + 1;
  const totalCtx = curTokens + historyTokensEst;
  const kvKbPerTok = Math.max(8, Math.round(((config.n_raw_layers || 24) * (config.n_kv_heads || 4) * (config.head_dim || 128) * 4) / 1024));
  const matSize = Math.min(8, seqLen);
  const matSlice = seqTokens.slice(-matSize);
  const causalRows = matSlice.map((_, r) => {
    const raw = matSlice.map((__, c) => (c > r ? 0 : c === 0 ? 1.5 : 0.4 + pseudoRand(seedBase + r * 19 + c * 7)));
    const sum = raw.reduce((a, b) => a + b, 0) || 1;
    return raw.map((v) => Number((v / sum).toFixed(3)));
  });

  let visionStep: VisionStepTrace | null = null;
  if (visionInfo) {
    const pWeights = visionInfo.patches.map((p, idx) =>
      Number((p.saliency * 0.65 + pseudoRand(seedBase + idx * 11) * 0.35).toFixed(3)),
    );
    const vWeights = visionInfo.visual_tokens.map((vt, idx) =>
      Number((vt.saliency * 0.6 + pseudoRand(seedBase + 400 + idx * 13) * 0.4).toFixed(3)),
    );
    const topPIdx = pWeights
      .map((w, i) => ({ w, i }))
      .sort((a, b) => b.w - a.w)
      .slice(0, 6)
      .map((x) => x.i);
    visionStep = {
      active: true,
      mode: visionInfo.vision_mode || 'metadata_only',
      patch_weights: pWeights,
      visual_token_weights: vWeights,
      top_focus_patches: topPIdx,
      active_visual_token_idx: vWeights.indexOf(Math.max(...vWeights)),
      vision_attention_share: Number((0.26 + pseudoRand(seedBase + 777) * 0.22).toFixed(3)),
    };
  }

  return {
    step_index: stepIndex,
    sequence_tokens: seqTokens,
    sep_pos: sepPos,
    layers,
    micro_stages: microStages,
    sampling,
    memory: {
      turns_count: historyCount,
      memory_tokens: historyTokensEst,
      current_tokens: curTokens,
      total_context_tokens: totalCtx,
      kv_kb_per_token: kvKbPerTok,
      kv_cache_mb: Number(((totalCtx * kvKbPerTok) / 1024).toFixed(2)),
      memory_kv_mb: Number(((historyTokensEst * kvKbPerTok) / 1024).toFixed(2)),
      gqa_saving_factor: Math.max(1, Math.round((config.n_raw_heads || 16) / Math.max(1, config.n_kv_heads || 2))),
      total_recall_share: historyCount > 0 ? Number((0.18 + Math.min(0.45, historyCount * 0.08)).toFixed(3)) : 0,
      turns: [],
    },
    rag: ragText?.trim()
      ? {
          active: true,
          tokens: Math.max(4, Math.round(ragText.trim().length / 4)),
          total_tokens: totalCtx,
          preview: ragText.trim().slice(0, 140),
          layer_attention: Array.from({ length: nLayers }, (_, i) => Number((0.18 + (i / nLayers) * 0.28).toFixed(3))),
          mean_attention: 0.31,
          top_attended_tokens: ragText
            .trim()
            .split(/\s+/)
            .slice(0, 5)
            .map((w, i) => ({ display: `▁${w.slice(0, 14)}`, weight: Number((0.28 - i * 0.04).toFixed(3)) })),
        }
      : null,
    vision: visionStep,
    attn_sink: {
      mean_sink_share: Number((layerSinkShares.reduce((a, b) => a + b, 0) / Math.max(1, layerSinkShares.length)).toFixed(3)),
      layer_sink_shares: layerSinkShares,
      layer_bos_sinks: layerSinkShares,
      sys_tokens: 12,
    },
    causal_matrix: {
      size: matSize,
      tokens: matSlice.map((t) => t.display),
      rows: causalRows,
      sink_col: causalRows.map((r) => r[0] ?? 0),
    },
    loop_core: null,
    partial_answer: partialAnswer,
    next_token_id: chosenId,
  };
}

/**
 * Pure browser ViT-style patch analyzer using <canvas> (no backend required!).
 */
export async function analyzeImageInBrowser(
  imageDataUrl: string,
  supportsVision: boolean,
): Promise<VisionInitInfo> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      try {
        const origW = Math.max(1, img.naturalWidth);
        const origH = Math.max(1, img.naturalHeight);
        const cols = 10;
        const rows = Math.max(5, Math.min(12, Math.round((cols * origH) / origW)));

        const prevScale = Math.min(1, 512 / Math.max(origW, origH));
        const pw = Math.max(64, Math.round(origW * prevScale));
        const ph = Math.max(64, Math.round(origH * prevScale));
        const pCv = document.createElement('canvas');
        pCv.width = pw;
        pCv.height = ph;
        const pCtx = pCv.getContext('2d');
        if (!pCtx) throw new Error('Canvas 2D unavailable');
        pCtx.drawImage(img, 0, 0, pw, ph);
        const previewUrl = pCv.toDataURL('image/jpeg', 0.85);

        const gCv = document.createElement('canvas');
        gCv.width = cols * 4;
        gCv.height = rows * 4;
        const gCtx = gCv.getContext('2d')!;
        gCtx.drawImage(img, 0, 0, gCv.width, gCv.height);
        const data = gCtx.getImageData(0, 0, gCv.width, gCv.height).data;

        const patches: VisionPatchInfo[] = [];
        let lumaSum = 0;
        let edgeSum = 0;
        const colorBuckets = new Map<string, number>();

        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            let sr = 0, sg = 0, sb = 0, edgeAcc = 0, cnt = 0;
            const lumas: number[] = [];
            for (let dy = 0; dy < 4; dy++) {
              for (let dx = 0; dx < 4; dx++) {
                const x = c * 4 + dx;
                const y = r * 4 + dy;
                const off = (y * gCv.width + x) * 4;
                const pr = data[off], pg = data[off + 1], pb = data[off + 2];
                sr += pr; sg += pg; sb += pb;
                const lu = (0.299 * pr + 0.587 * pg + 0.114 * pb) / 255;
                lumas.push(lu);
                if (dx > 0) edgeAcc += Math.abs(lu - lumas[lumas.length - 2]);
                cnt++;
              }
            }
            const mr = Math.round(sr / cnt);
            const mg = Math.round(sg / cnt);
            const mb = Math.round(sb / cnt);
            const hex = `#${[mr, mg, mb].map((v) => v.toString(16).padStart(2, '0')).join('')}`;
            const qHex = `#${[mr, mg, mb].map((v) => (Math.round(v / 48) * 48).toString(16).padStart(2, '0')).join('')}`;
            colorBuckets.set(qHex, (colorBuckets.get(qHex) || 0) + 1);

            const luma = lumas.reduce((a, b) => a + b, 0) / cnt;
            const variance = lumas.reduce((a, b) => a + (b - luma) ** 2, 0) / cnt;
            const contrast = Math.min(1, Math.sqrt(variance) * 3.2);
            const edge = Math.min(1, (edgeAcc / cnt) * 3.5);
            const mx = Math.max(mr, mg, mb);
            const mn = Math.min(mr, mg, mb);
            const sat = mx === 0 ? 0 : (mx - mn) / mx;
            const cx = (c + 0.5) / cols - 0.5;
            const cy = (r + 0.5) / rows - 0.5;
            const centerBias = 1 - Math.min(1, Math.hypot(cx, cy) * 1.25);
            const saliency = Math.min(1, 0.35 * edge + 0.28 * contrast + 0.2 * sat + 0.17 * centerBias);

            lumaSum += luma;
            edgeSum += edge;
            patches.push({
              idx: r * cols + c,
              row: r,
              col: c,
              hex,
              rgb: [mr, mg, mb],
              luma: Number(luma.toFixed(3)),
              edge: Number(edge.toFixed(3)),
              contrast: Number(contrast.toFixed(3)),
              saturation: Number(sat.toFixed(3)),
              saliency: Number(saliency.toFixed(3)),
            });
          }
        }

        const topSalient = [...patches]
          .sort((a, b) => b.saliency - a.saliency)
          .slice(0, 12)
          .map((p) => p.idx);

        const visualTokens: VisionTokenSummary[] = [];
        const mRows = Math.ceil(rows / 2);
        const mCols = Math.ceil(cols / 2);
        for (let mr = 0; mr < mRows; mr++) {
          for (let mc = 0; mc < mCols; mc++) {
            const src: number[] = [];
            let rr = 0, gg = 0, bb = 0, sal = 0;
            for (let dr = 0; dr < 2; dr++) {
              for (let dc = 0; dc < 2; dc++) {
                const pr = mr * 2 + dr;
                const pc = mc * 2 + dc;
                if (pr < rows && pc < cols) {
                  const p = patches[pr * cols + pc];
                  src.push(p.idx);
                  rr += p.rgb[0]; gg += p.rgb[1]; bb += p.rgb[2];
                  sal += p.saliency;
                }
              }
            }
            const k = Math.max(1, src.length);
            const rgb: [number, number, number] = [Math.round(rr / k), Math.round(gg / k), Math.round(bb / k)];
            const hex = `#${rgb.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
            const vtIdx = visualTokens.length;
            visualTokens.push({
              idx: vtIdx,
              label: `VT${vtIdx + 1}`,
              hex,
              rgb,
              saliency: Number((sal / k).toFixed(3)),
              source_patches: src,
              center: [Number(((mc + 0.5) / mCols).toFixed(3)), Number(((mr + 0.5) / mRows).toFixed(3))],
            });
          }
        }

        const domColors = [...colorBuckets.entries()]
          .sort((a, b) => b[1] - a[1])
          .slice(0, 5)
          .map((e) => e[0]);

        const rawPCols = Math.max(4, Math.round(origW / 14));
        const rawPRows = Math.max(4, Math.round(origH / 14));
        const mergedCols = Math.max(2, Math.ceil(rawPCols / 2));
        const mergedRows = Math.max(2, Math.ceil(rawPRows / 2));

        resolve({
          image_id: `client_${Date.now()}`,
          orig_width: origW,
          orig_height: origH,
          width: pw,
          height: ph,
          aspect: Number((origW / origH).toFixed(3)),
          patch_size_px: 14,
          spatial_merge: 2,
          raw_patches: [rawPCols, rawPRows],
          merged_grid: [mergedCols, mergedRows],
          vision_tokens_count: Math.min(1280, mergedCols * mergedRows),
          grid_cols: cols,
          grid_rows: rows,
          patches,
          top_salient_indices: topSalient,
          visual_tokens: visualTokens,
          dominant_colors: domColors,
          mean_brightness: Number((lumaSum / Math.max(1, patches.length)).toFixed(3)),
          mean_edge_density: Number((edgeSum / Math.max(1, patches.length)).toFixed(3)),
          preview_data_url: previewUrl,
          supports_vision: supportsVision,
          vision_mode: supportsVision ? 'native_mmproj' : 'metadata_only',
          mmproj_name: supportsVision ? 'API Vision / mmproj' : null,
        });
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error('Не удалось декодировать изображение в браузере'));
    img.src = imageDataUrl;
  });
}

export function buildDemoModelInfo(overrides?: Partial<DKNeuroConfig> & {
  active_profile?: string;
  active_model_id?: string;
  device?: string;
  totalParams?: number;
  activeParams?: number;
}): ModelInfoResponse {
  const cfg: DKNeuroConfig = {
    model_name: overrides?.model_name || 'DK NEURO · Демо (0 МБ)',
    model_id: overrides?.model_id || 'demo-zero-weights',
    unloaded: false,
    is_gguf: overrides?.is_gguf ?? false,
    quant_tag: overrides?.quant_tag || 'DEMO',
    supports_vision: overrides?.supports_vision ?? false,
    mmproj_name: overrides?.mmproj_name ?? null,
    telemetry_mode: overrides?.telemetry_mode || 'demo_synthetic',
    is_looped: false,
    is_moe: overrides?.is_moe ?? true,
    vocab_size: overrides?.vocab_size || 151936,
    block_size: overrides?.block_size || 16384,
    d_model: overrides?.d_model || 2048,
    n_layers: overrides?.n_layers || 6,
    n_raw_layers: overrides?.n_raw_layers || 36,
    n_heads: overrides?.n_heads || 6,
    n_raw_heads: overrides?.n_raw_heads || 32,
    n_kv_heads: overrides?.n_kv_heads || 4,
    head_dim: overrides?.head_dim || 128,
    rope_theta: 10000000,
    n_experts: overrides?.n_experts || 4,
    n_raw_experts: overrides?.n_raw_experts || 128,
    top_k_experts: overrides?.top_k_experts || 2,
    d_ff: overrides?.d_ff || 1536,
    dropout: 0,
    aux_loss_coef: 0.01,
    default_system_prompt: tr(
      'Вы работаете в DK NEURO (веб-версия без весов на сервере). Подключите локальный .gguf, Ollama или DK NEURO Local Bridge через кнопку «🔌 Подключить веса».',
      'Running DK NEURO (zero-weight web edition). Connect a local .gguf, Ollama, or DK NEURO Local Bridge via "🔌 Connect Weights".',
    ),
  };

  const sampleLoss = Array.from({ length: 30 }, (_, i) => {
    const step = (i + 1) * 20;
    const ce = Number((4.8 * Math.exp(-i * 0.085) + 0.58).toFixed(3));
    return { step, ce_loss: ce, aux_loss: 0.018, perplexity: Number(Math.exp(ce).toFixed(2)) };
  });

  const kb = getFallbackKnowledge();
  return {
    model_config: cfg,
    params: {
      total: overrides?.totalParams ?? 30_500_000_000,
      active_per_token: overrides?.activeParams ?? 3_300_000_000,
      experts_total: cfg.n_raw_experts || 128,
      experts_active_per_layer: cfg.top_k_experts || 2,
    },
    device: overrides?.device || 'Browser Demo · 0 MB',
    active_profile: overrides?.active_profile || 'demo',
    active_model_id: overrides?.active_model_id || cfg.model_id,
    switching: false,
    switching_target: null,
    has_ultra_checkpoint: false,
    train_step: 600,
    loss_history: sampleLoss,
    has_base_checkpoint: false,
    dataset_size: 240,
    suggested_prompts: kb.suggested_prompts,
    knowledge: {
      components: kb.components,
      faults: kb.faults,
    },
  };
}

// --- Client-side Virtual Sandbox (HTML/Three.js + JavaScript work 100% without a backend!) ---
const virtualSessions = new Map<string, SandboxFileInfo[]>();

const STARTER_TEMPLATES: Record<SandboxRuntime, { entry: string; content: string }> = {
  web: {
    entry: 'index.html',
    content: `<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <style>
    html, body { margin: 0; height: 100%; overflow: hidden; background: #070b14; color: #cbd5e1; font-family: system-ui, sans-serif; }
    #hud { position: fixed; top: 12px; left: 14px; font-size: 12px; opacity: 0.85; pointer-events: none; }
  </style>
</head>
<body>
  <div id="hud">Three.js Sandbox (работает прямо в браузере!) — вращайте сцену мышью</div>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070b14);
    const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
    camera.position.set(0, 2.2, 5.4);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(innerWidth, innerHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0x94a3b8, 0.9));
    const light = new THREE.DirectionalLight(0x38bdf8, 2.4);
    light.position.set(4, 4, 5);
    scene.add(light);

    const knot = new THREE.Mesh(
      new THREE.TorusKnotGeometry(1.15, 0.34, 160, 28),
      new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.42, roughness: 0.2 })
    );
    scene.add(knot);

    addEventListener('resize', () => {
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(innerWidth, innerHeight);
    });

    console.log('Three.js браузерная песочница запущена · r' + THREE.REVISION);
    function loop(t) {
      requestAnimationFrame(loop);
      knot.rotation.y = t * 0.0006;
      knot.rotation.x = t * 0.00035;
      controls.update();
      renderer.render(scene, camera);
    }
    requestAnimationFrame(loop);
  </script>
</body>
</html>`,
  },
  node: {
    entry: 'index.js',
    content: `// JavaScript-песочница прямо в браузере (поддерживается console.log и assert)
function quickSort(arr) {
  if (arr.length <= 1) return arr;
  const pivot = arr[Math.floor(arr.length / 2)];
  return [
    ...quickSort(arr.filter((x) => x < pivot)),
    ...arr.filter((x) => x === pivot),
    ...quickSort(arr.filter((x) => x > pivot)),
  ];
}

const sample = [42, 7, -3, 19, 7, 0, 108, 12];
const sorted = quickSort(sample);
console.log('Вход:  ', JSON.stringify(sample));
console.log('Выход: ', JSON.stringify(sorted));
assert.strictEqual(JSON.stringify(sorted), JSON.stringify([-3, 0, 7, 7, 12, 19, 42, 108]));
console.log('✓ assert-тест пройден!');
`,
  },
  python: {
    entry: 'main.py',
    content: `# Для запуска Python + numpy + matplotlib подключите DK NEURO Local Bridge
# («🔌 Подключить веса» → «⚡ Локальный GPU» → http://127.0.0.1:8000)
# Или переключите вкладку выше на «HTML / Three.js» / «Node.js» — они работают прямо в браузере!

import math
print("Сумма квадратов 1..10:", sum(i * i for i in range(1, 11)))
`,
  },
  rust: {
    entry: 'main.rs',
    content: `// Нативная компиляция Rust (rustc -O + #[cfg(test)]) требует локальный мост DK NEURO Local Bridge
// («🔌 Подключить веса» → «📦 Дополнения» → установите rustup/rustc и server.py).

fn main() {
    let fib: Vec<u64> = (0..10).scan((0u64, 1u64), |st, _| {
        let cur = st.0;
        *st = (st.1, st.0 + st.1);
        Some(cur)
    }).collect();
    println!("Fibonacci: {:?}", fib);
}
`,
  },
};

export function createVirtualSandboxSession(template: SandboxRuntime): SandboxSessionResponse {
  const id = `browser-sb-${Date.now().toString(36)}`;
  const tpl = STARTER_TEMPLATES[template] || STARTER_TEMPLATES.web;
  const content = isEn()
    ? tpl.content
        .replace('Three.js Sandbox (работает прямо в браузере!) — вращайте сцену мышью', 'Three.js Sandbox (running right in your browser!) — drag to orbit')
        .replace('Three.js браузерная песочница запущена · r', 'Three.js browser sandbox started · r')
        .replace('// JavaScript-песочница прямо в браузере (поддерживается console.log и assert)', '// In-browser JavaScript sandbox (supports console.log & assert)')
        .replace("'Вход:  '", "'Input: '")
        .replace("'Выход: '", "'Output:'")
        .replace('✓ assert-тест пройден!', '✓ assert test passed!')
        .replace('# Для запуска Python + numpy + matplotlib подключите DK NEURO Local Bridge', '# To run Python + numpy + matplotlib, connect DK NEURO Local Bridge')
        .replace('# («🔌 Подключить веса» → «⚡ Локальный GPU» → http://127.0.0.1:8000)', '# ("🔌 Connect Weights" → "⚡ Local GPU" → http://127.0.0.1:8000)')
        .replace('# Или переключите вкладку выше на «HTML / Three.js» / «Node.js» — они работают прямо в браузере!', '# Or switch above to "HTML / Three.js" / "Node.js" — both run right in the browser!')
        .replace('Сумма квадратов 1..10:', 'Sum of squares 1..10:')
        .replace('// Нативная компиляция Rust (rustc -O + #[cfg(test)]) требует локальный мост DK NEURO Local Bridge', '// Native Rust compilation (rustc -O + #[cfg(test)]) requires DK NEURO Local Bridge')
        .replace('// («🔌 Подключить веса» → «📦 Дополнения» → установите rustup/rustc и server.py).', '// ("🔌 Connect Weights" → "📦 Add-ons" → install rustup/rustc & server.py).')
    : tpl.content;
  const files: SandboxFileInfo[] = [
    { path: tpl.entry, size: content.length, is_binary: false, content },
  ];
  virtualSessions.set(id, files);
  return {
    session_id: id,
    files: files.map((f) => ({ ...f })),
    capabilities: {
      python: false,
      node: true,
      rust: false,
      seatbelt: false,
      threejs_local: true,
    },
  };
}

export function listVirtualSandboxFiles(sessionId: string): { files: SandboxFileInfo[] } {
  const files = virtualSessions.get(sessionId) || [];
  return { files: files.map((f) => ({ ...f })) };
}

export function saveVirtualSandboxFile(sessionId: string, path: string, content: string) {
  let files = virtualSessions.get(sessionId);
  if (!files) {
    files = [];
    virtualSessions.set(sessionId, files);
  }
  const ex = files.find((f) => f.path === path);
  if (ex) {
    ex.content = content;
    ex.size = content.length;
  } else {
    files.push({ path, size: content.length, is_binary: false, content });
  }
  return { status: 'saved', path, size: content.length };
}

export function deleteVirtualSandboxFile(sessionId: string, path: string) {
  const files = virtualSessions.get(sessionId);
  if (files) {
    virtualSessions.set(
      sessionId,
      files.filter((f) => f.path !== path),
    );
  }
  return { status: 'deleted' };
}

export async function runVirtualSandbox(
  sessionId: string,
  runtime: SandboxRuntime,
  entry: string,
  onEvent: (evt: SandboxRunStreamEvent) => void,
): Promise<void> {
  const files = virtualSessions.get(sessionId) || [];
  const file = files.find((f) => f.path === entry);
  const code = file?.content ?? '';
  const t0 = performance.now();

  if (runtime === 'node') {
    onEvent({ type: 'start', runtime: 'node', entry });
    try {
      const workerCode = `
        const assert = Object.assign(
          (cond, msg) => { if (!cond) throw new Error(msg || 'Assertion failed'); },
          {
            strictEqual: (a, b, msg) => { if (a !== b) throw new Error(msg || ('Expected ' + JSON.stringify(b) + ', got ' + JSON.stringify(a))); },
            deepStrictEqual: (a, b, msg) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(msg || ('DeepStrictEqual failed: ' + JSON.stringify(a) + ' !== ' + JSON.stringify(b))); },
            ok: (v, msg) => { if (!v) throw new Error(msg || 'Assertion ok() failed'); },
          }
        );
        const require = (mod) => {
          if (mod === 'assert' || mod === 'node:assert') return assert;
          throw new Error('Модуль "' + mod + '" недоступен в браузерном JS Worker. Подключите DK NEURO Local Bridge для полного Node.js.');
        };
        const fmt = (a) => typeof a === 'object' && a !== null ? JSON.stringify(a) : String(a);
        console.log = (...a) => self.postMessage({ type: 'stdout', text: a.map(fmt).join(' ') + '\\n' });
        console.warn = (...a) => self.postMessage({ type: 'stderr', text: '[warn] ' + a.map(fmt).join(' ') + '\\n' });
        console.error = (...a) => self.postMessage({ type: 'stderr', text: a.map(fmt).join(' ') + '\\n' });
        try {
          const cleaned = ${JSON.stringify(code)}
            .replace(/^\\s*import\\s+assert\\s+from\\s+['"](?:node:)?assert['"];?/gm, '');
          const fn = new Function('assert', 'require', cleaned);
          fn(assert, require);
          self.postMessage({ type: 'done', exitCode: 0 });
        } catch (err) {
          self.postMessage({ type: 'stderr', text: String(err && err.stack ? err.stack : err) + '\\n' });
          self.postMessage({ type: 'done', exitCode: 1 });
        }
      `;
      const blob = new Blob([workerCode], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      const exitCode = await new Promise<number>((resolve) => {
        const w = new Worker(url);
        const timer = window.setTimeout(() => {
          w.terminate();
          onEvent({ type: 'stderr', text: '⏱ Превышен таймаут браузерного JS Worker (5 с).\n' });
          resolve(124);
        }, 5000);
        w.onmessage = (ev) => {
          const d = ev.data;
          if (d.type === 'stdout') onEvent({ type: 'stdout', text: d.text });
          else if (d.type === 'stderr') onEvent({ type: 'stderr', text: d.text });
          else if (d.type === 'done') {
            window.clearTimeout(timer);
            w.terminate();
            resolve(d.exitCode);
          }
        };
        w.onerror = (err) => {
          window.clearTimeout(timer);
          w.terminate();
          onEvent({ type: 'stderr', text: `${err.message}\n` });
          resolve(1);
        };
      });
      URL.revokeObjectURL(url);
      onEvent({
        type: 'done',
        exit_code: exitCode,
        duration_ms: Math.round(performance.now() - t0),
        artifacts: [],
      });
    } catch (err) {
      onEvent({ type: 'stderr', text: `${String(err)}\n` });
      onEvent({ type: 'done', exit_code: 1, duration_ms: Math.round(performance.now() - t0), artifacts: [] });
    }
    return;
  }

  // Python / Rust require DK NEURO Local Bridge
  onEvent({ type: 'start', runtime, entry });
  const msg =
    runtime === 'rust'
      ? tr(
          '⚠️ Нативная компиляция Rust (rustc -O + #[cfg(test)]) невозможна в чистом браузере.\nОткройте «🔌 Подключить веса» → «⚡ Локальный GPU» и подключите DK NEURO Local Bridge (http://127.0.0.1:8000) с установленным rustc.\n💡 В браузере без установки работают «HTML / Three.js» и «Node.js» (JS Worker).\n',
          '⚠️ Native Rust compilation (rustc -O + #[cfg(test)]) is not available in pure browser mode.\nOpen "🔌 Connect Weights" → "⚡ Local GPU" and connect DK NEURO Local Bridge (http://127.0.0.1:8000) with rustc installed.\n💡 "HTML / Three.js" and "Node.js" (JS Worker) run natively in the browser with zero setup.\n',
        )
      : tr(
          '⚠️ Выполнение Python 3 (numpy / matplotlib / pillow) требует DK NEURO Local Bridge.\nОткройте «🔌 Подключить веса» → «⚡ Локальный GPU» (http://127.0.0.1:8000).\n💡 Прямо в браузере без бэкенда уже работают «HTML / Three.js» и «Node.js» (JS Worker).\n',
          '⚠️ Running Python 3 (numpy / matplotlib / pillow) requires DK NEURO Local Bridge.\nOpen "🔌 Connect Weights" → "⚡ Local GPU" (http://127.0.0.1:8000).\n💡 "HTML / Three.js" and "Node.js" (JS Worker) already run in-browser without a backend.\n',
        );
  onEvent({ type: 'stderr', text: msg });
  onEvent({ type: 'done', exit_code: 2, duration_ms: Math.round(performance.now() - t0), artifacts: [] });
}
