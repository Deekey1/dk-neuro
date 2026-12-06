import type { ComponentKnowledgeItem, FaultKnowledgeItem, FaultMode } from '../types';

export const KNOWLEDGE_EN: {
  components: Record<string, ComponentKnowledgeItem>;
  faults: Record<FaultMode, FaultKnowledgeItem>;
  suggested_prompts: Array<{ lang: string; category: string; prompt: string }>;
} = {
  components: {
    tokenizer: {
      title: 'BPE Tokenizer (Byte-Pair Encoding)',
      term: 'Subword Tokenization / BPE',
      simple:
        'A neural network cannot read letters or words directly — it only understands numbers. The tokenizer splits a phrase into frequent word pieces (tokens) and assigns each piece a unique ID from its vocabulary. Common words stay intact, while rare words are assembled from subword syllables.',
      technical:
        'Byte-Pair Encoding iteratively merges the most frequent adjacent character pairs in a corpus until reaching vocabulary size V. Leading spaces are encoded with a special marker ("▁"), ensuring lossless round-trip decoding without losing word boundaries.',
      formula: 'Text → [t_1, t_2, ..., t_T],   t_i ∈ {0, ..., V-1}',
      what_to_watch:
        'Watch the token badges along the runway: "▁" / "␣" marks a space before a word, while numbers are often split digit by digit.',
    },
    embedding: {
      title: 'Embedding Layer (Token Embeddings)',
      term: 'Embedding Lookup Matrix W_E ∈ ℝ^(V × d_model)',
      simple:
        'Here a bare token ID turns into a rich "semantic passport" — a vector of floating-point numbers. Words with related meanings (such as "sun" and "star", or "cat" and "kitten") receive similar coordinates and sit close together in high-dimensional space.',
      technical:
        'The weight matrix W_E acts as a learned lookup table mapping token IDs to d_model vectors. Many architectures use Weight Tying, reusing the same matrix at the very top (LM Head) to project hidden vectors back into vocabulary logits.',
      formula: 'x_i^(0) = W_E[t_i] ∈ ℝ^(d_model)',
      what_to_watch:
        'The colored barcode on each token is a real slice of its embedding vector: blue stripes show negative values, cyan and gold show positive ones.',
    },
    attention: {
      title: 'Self-Attention (Multi-Head Self-Attention + RoPE)',
      term: 'Causal Scaled Dot-Product Attention & Rotary Position Embedding',
      simple:
        'This is the model "looking back" across the sentence. To predict the next word, the current token queries every earlier token: "Who matters most right now?" Independent attention heads track different relationships: one follows the subject, another language/style, another numbers or syntax.',
      technical:
        'The input is projected into Query (Q), Key (K), and Value (V) vectors across parallel heads. Token positions are encoded by rotating Q and K vectors (RoPE). A Causal Mask prevents peeking at future tokens.',
      formula: 'Attention(Q, K, V) = softmax((Q · K^T) / √d_k + M) · V',
      what_to_watch:
        'Glowing arcs in the 3D scene show attention weights from the latest token back to earlier ones: thicker and brighter arcs mean stronger reliance on that word.',
    },
    router: {
      title: 'MoE Router (Gating Network)',
      term: 'Top-K Sparse Gating + Switch Load-Balancing',
      simple:
        'The router is a smart dispatcher. Instead of lighting up the entire giant neural network for every single word, it inspects the token in a fraction of a millisecond and routes it only to the top specialist sub-networks (Experts).',
      technical:
        'A linear gate W_g computes expert logits, followed by Softmax and Top-K selection whose weights are renormalized to sum to 1.0. During training, an Auxiliary Load-Balancing Loss prevents router collapse so all experts stay utilized.',
      formula: 'p = softmax(W_g · h),   G(h) = Normalize(TopK(p))',
      what_to_watch:
        'The central octahedron on each layer fires bright beams to the active Top-K experts while the remaining experts stay dormant.',
    },
    expert: {
      title: 'Neural Expert (SwiGLU Feed-Forward Expert)',
      term: 'Position-wise SwiGLU MLP inside Sparse MoE',
      simple:
        'While Attention gathers context from surrounding words, Experts are the model\'s "vaults of facts and reasoning". Here the network recalls knowledge (like a country\'s capital or arithmetic) and transforms the token\'s representation.',
      technical:
        'Each expert is a three-matrix feed-forward block with SwiGLU gated nonlinearity. The MoE layer output is the weighted sum of the active experts chosen by the router.',
      formula: 'SwiGLU(x) = W_down · (SiLU(W_gate · x) ⊙ (W_up · x))',
      what_to_watch:
        'The glow height of each expert capsule reflects the L2 norm of its output tensor at the current generation step.',
    },
    residual: {
      title: 'Residual Stream & RMSNorm',
      term: 'Pre-Norm Residual Connection',
      simple:
        'Imagine a conveyor belt carrying a token\'s vector from input to output. Each Attention block and each Expert does not erase or rewrite the vector from scratch — it carefully ADDS its incremental update onto the belt.',
      technical:
        'Pre-RMSNorm stabilizes activation scale before each sub-block and preserves a clean gradient highway during Backpropagation. This shared residual stream is precisely what makes Logit Lens possible.',
      formula: 'h^(l+1) = h^(l) + SubLayer(RMSNorm(h^(l)))',
      what_to_watch:
        'Open the Logit Lens ("Token X-Ray") panel to watch the final output word gradually crystallize along this stream from Layer 1 to the top layer.',
    },
    logit_lens: {
      title: 'Logit Lens (Token X-Ray)',
      term: 'Intermediate Residual Decoding (Logit Lens)',
      simple:
        'Normally we only see the model\'s final answer. Logit Lens applies the output vocabulary head directly to intermediate layers — letting us literally read the network\'s thoughts halfway through!',
      technical:
        'Each intermediate hidden state h^(l) is passed through the final RMSNorm and multiplied by the unembedding matrix W_E^T. This reveals the exact layer where a fact emerges — or where a hallucination or false refusal hijacks the answer.',
      formula: 'P^(l)(w) = softmax(W_E · RMSNorm(h^(l)))',
      what_to_watch:
        'Compare candidates at Layer 1 vs. the top layer — especially in False Refusal mode: early layers often hold the right fact before the safety vector overrides it.',
    },
    sampling: {
      title: 'LM Head & Softmax Sampling',
      term: 'Vocabulary Projection, Temperature Scaling & Top-K Sampling',
      simple:
        'At the finish line, the hidden vector becomes raw scores (logits) for every token in the vocabulary. Softmax converts those scores into probability percentages, and the sampler picks the next token — either deterministically or with controlled randomness (temperature).',
      technical:
        'Logits are divided by temperature T, truncated by Top-K / Top-P / Min-P filters, and normalized via Softmax. Low entropy H(p) signals high confidence; high entropy flags elevated hallucination risk.',
      formula: 'P(t_i) = exp(z_i / T) / ∑_{j ∈ TopK} exp(z_j / T)',
      what_to_watch:
        'The spires at the top of the 3D scene show real top-candidate probabilities. The chosen token lights up in gold/emerald and loops back into the next step.',
    },
    training: {
      title: 'Open Training (Forward → Loss → Backprop → AdamW)',
      term: 'Autoregressive Cross-Entropy + MoE Aux Loss + AdamW',
      simple:
        'The model learns by trial and error: it guesses the next token in the dataset, measures how wrong the guess was (Loss), and sends the error signal backward through every layer, nudging millions of weights slightly in the right direction.',
      technical:
        'Minimizes Cross-Entropy Loss plus MoE router load-balancing penalty (0.02 · L_aux). The AdamW optimizer updates weights using adaptive first/second gradient moments and decoupled weight decay.',
      formula: 'L = -∑ log P(t_i | t_{<i}) + λ · N ∑ f_e · P_e',
      what_to_watch:
        'In Open Training mode, violet-magenta pulses travel top-down — their brightness tracks the real gradient norm ‖∇W‖ in each layer.',
    },
    memory: {
      title: 'Dialogue Memory & KV-Cache (Context Window)',
      term: 'Multi-Turn Context Window & Grouped-Query KV-Cache',
      simple:
        'During chat, the model\'s weights stay 100% frozen — it never learns on the fly. Its "memory" of earlier messages is the KV-Cache buffer in GPU memory, storing past turns as precomputed Key (K) and Value (V) vectors. On every new word, Attention heads cast recall beams back into that buffer. Disabling or clearing KV-Cache triggers instant amnesia!',
      technical:
        'With Grouped-Query Attention (GQA), 32 Query (Q) heads share only 4 K/V heads per layer (e.g., 48 layers × d_k=128 in BF16 = 96 KB/token in Qwen3-30B-A3B) — cutting KV-Cache GPU memory by 8× compared to classic Multi-Head Attention.',
      formula: 'Attn(Q_t, [K_mem; K_cur], [V_mem; V_cur]),   RAM_KV = 96 KB × T_context',
      what_to_watch:
        'To the left of the layer tower sits the 3D stack of KV-Cache capsules. Ask a follow-up question and watch emerald-cyan recall beams flash straight from past turns into Attention heads.',
    },
    rope: {
      title: 'RoPE Positional Rotation (Rotary Position Embeddings)',
      term: 'Complex Phase Rotation θ_k(m) = m · θ^(-2k/d)',
      simple:
        'By itself, a Transformer sees words as an unordered bag. To know that "cat ate mouse" differs from "mouse ate cat", RoPE rotates coordinate pairs of Q and K vectors like clock hands across frequencies — fast hands distinguish neighbors, slow hands track distant paragraphs.',
      technical:
        'Modern long-context models (e.g., Qwen3) use a large base period θ = 10,000,000. The dot product of rotated vectors R(m)q · R(n)k depends solely on the relative distance (m − n).',
      formula: 'q_m = R(m·θ) · q,   (R(m)q)ᵀ (R(n)k) = qᵀ R((m−n)θ) k',
      what_to_watch:
        'Inspect the blue phase dial rings right beneath the token runway: each subsequent token advances the dial hand by angle θ₀(pos).',
    },
    gqa: {
      title: 'Grouped-Query Attention (GQA) & QK-Norm',
      term: 'Grouped-Query Attention + Per-Head QK-RMSNorm',
      simple:
        'In older LLMs, every Query (Q) head stored its own Key/Value (K/V) cache, eating gigabytes of VRAM. With GQA, groups of 8 Q-heads share a single K/V crystal (8× memory savings!). QK-Norm normalizes Q and K magnitudes before dot-product multiplication so attention never explodes on long inputs.',
      technical:
        'Before RoPE and scaled dot-product attention, learnable RMSNorm is applied separately to each head\'s Q and K projections (q_norm, k_norm), stabilizing attention entropy and MoE training.',
      formula: 'Q_norm = RMSNorm_Q(W_Q x),   K_norm = RMSNorm_K(W_K x),   Ratio = 32Q / 4KV = 8×',
      what_to_watch:
        'On the left side of each layer shelf, 4 shared KV crystals glow where clusters of Query heads converge.',
    },
    attn_matrix: {
      title: 'Causal Mask & Attention Sinks',
      term: 'Lower-Triangular Autoregressive Mask & Sink Token Phenomenon',
      simple:
        'The Causal Mask blocks tokens from peeking into the future, keeping the attention matrix strictly lower-triangular. Remarkably, LLMs also exhibit "Attention Sinks": when a token has little semantic context to focus on, heads dump 30–60% of leftover softmax weight onto the very first token (<|im_start|>) as a mathematical grounding pin.',
      technical:
        'Because each Softmax row must sum to 1.0 (∑ α_ij = 1), models learn to park unused attention probability on initial system positions 0..S to avoid polluting Value aggregations (Xiao et al., StreamingLLM).',
      formula: 'M_ij = 0 (j ≤ i),  M_ij = -∞ (j > i);   Sink = ∑_{j < S} α_tj',
      what_to_watch:
        'Check the "⚓ SINK" beacon left of the runway and the 3D T×T matrix at bottom right: the upper triangle is always dark (−∞), while bright cells highlight real token dependencies.',
    },
    expert_atlas: {
      title: '128-Expert MoE Atlas & SwiGLU Sparsity',
      term: 'Fine-Grained 128-Expert MoE (Top-8) + SwiGLU Gating Sparsity',
      simple:
        'Inside each layer of a fine-grained MoE like Qwen3-30B-A3B live 128 specialized mini-networks (6,144 total!). For each token, the router activates only a handful. Inside each expert, the SwiGLU gate opens or closes neurons (SiLU) so only relevant knowledge flows through.',
      technical:
        'The 8×16 grid visualizes all 128 experts in a layer. Gold cells mark currently active Top-K experts, while warm trails accumulate specialization across the dialogue. SwiGLU sparsity tracks the fraction of active hidden neurons.',
      formula: 'y = ∑_{e ∈ TopK} g_e · W_down^(e) (SiLU(W_gate^(e) x) ⊙ W_up^(e) x)',
      what_to_watch:
        'Behind the capsules on the right hover 8×16 holographic grids. Compare which cells light up on math, prose, and code!',
    },
    sampling_filters: {
      title: 'Sampling Filters: Top-P, Min-P & Repetition Penalty',
      term: 'Nucleus Filtering, Relative Min-P Threshold & Repetition Penalty',
      simple:
        'Top-K alone is rigid: sometimes only one word is valid (99%), other times twenty fit nicely. Top-P keeps the smallest set summing to P%; Min-P cuts anything weaker than a fraction of the #1 leader (e.g. <10% of max); Repetition Penalty gently lowers scores of already-spoken tokens to prevent stuttering.',
      technical:
        'Application order: (1) Repetition Penalty scales logits of previously generated tokens by θ_rep; (2) divide by Temperature; (3) intersect Top-K, Top-P (∑ p_i ≤ P), and Min-P (p_i ≥ min_p · p_max) masks.',
      formula: 'Keep i iff  p_i ≥ min_p · max(p)  ∧  CumSum(p) ≤ top_p  ∧  rank(i) ≤ K',
      what_to_watch:
        'A translucent Min-P / Top-P cutoff plane slices across the top 3D probability spires — everything below dims and drops out of the draw.',
    },
    rag: {
      title: 'External Knowledge (RAG) & System Prompt',
      term: 'Retrieval-Augmented Generation & System Instruction Grounding',
      simple:
        'An LLM doesn\'t know private or brand-new facts absent from training. RAG places the relevant paragraph from your document straight into the context window before your question, so Attention heads read facts from it without touching frozen weights. System Prompt sets role, tone, and rules.',
      technical:
        'The retrieved snippet is tokenized into a dedicated range [rag_start..rag_end]. At each layer, we measure the share of attention weight ∑ α_tj landing inside the RAG block and surface top donor tokens.',
      formula: 'P(y_t | x, D_RAG) — attention from queries Q_t to keys K(D_RAG)',
      what_to_watch:
        'Paste a fictional fact into the "RAG / System" box on the left and ask about it: a violet-amber RAG column appears on the right and beams grounding arcs into Attention!',
    },
    attribution: {
      title: 'Answer Attribution: Attention Δh vs. MoE Δh',
      term: 'Residual Stream Delta Norm & Direct Logit Attribution',
      simple:
        'Two players modify a token\'s vector at every layer: Attention on the left (copying facts from your prompt, chat history, or RAG) and MoE Experts on the right (retrieving parametric knowledge from weights). The Δh bar reveals who pushed the winning token harder!',
      technical:
        'Measures the L2 norms ‖Δh_attn‖ and ‖Δh_moe‖ alongside direct logit projections onto the chosen token\'s unembedding direction: Δlogit_attn = Δh_attn · W_U[t*] vs. Δlogit_moe = Δh_moe · W_U[t*].',
      formula: 'h^(l+1) = h^(l) + Δh_attn + Δh_moe;   Δz_sub = ⟨Δh_sub, W_U[t*]⟩',
      what_to_watch:
        'Watch the dual bars at each layer center (cyan Attn ⇄ amber MoE): memory questions light up Attention, textbook facts light up MoE.',
    },
    loop_core: {
      title: 'Looped Transformer Core (Inkling 2 Mini)',
      term: 'Depth-Recurrent Shared Layers (6 + 3×12 + 6 = 48) + MessageGate',
      simple:
        'Instead of storing 48 separate heavy layers, Inkling 2 Mini stores only 24 physical layers (~20 GB): 6 entry, 12 shared middle, and 6 exit layers. The 12 middle layers loop every token THREE TIMES through the same weights — gaining 48-layer reasoning depth and latent vector thinking without wasting text tokens.',
      technical:
        'On passes 2 and 3, the core receives a message from the previous pass via MessageAttentionResidual and updates state via MessageGate: h\' = (1 - g_forget)·h + g_msg·m. Each pass keeps its own KV-Cache.',
      formula: 'Depth = 6 + 3×12 + 6 = 48;  h_new = (1 − tanh(W_f z))·h + tanh(W_m z)·msg',
      what_to_watch:
        'Observe the violet-cyan 3D loop arc around shelves L2–L4 (Passes 1→2→3) and compare Logit Lens predictions refining across loops.',
    },
    param_temperature: {
      title: 'Control: Temperature (Sampling Randomness)',
      term: 'Softmax Logit Scaling  P_i = softmax(z_i / T)',
      simple:
        'Controls how bold or deterministic word choice is. At 0.05 the top token takes ~99.9% — ideal for facts, logic, and code. At 0.7–1.0 runner-ups compete naturally for creative prose. At 1.6–2.2 spires flatten out and unlikely words trigger hallucinations.',
      technical:
        'Dividing logits by T < 1 sharpens the gap between the top candidate and tail (lower entropy H); T > 1 flattens probabilities toward uniform (higher entropy).',
      formula: 'P(t_i) = exp(z_i / T) / ∑_j exp(z_j / T)',
      what_to_watch:
        'Raise Temperature from 0.05 to 1.2 on an open-ended prompt and watch a single spire expand into 4–6 competing columns.',
    },
    param_top_k: {
      title: 'Control: Top-K (Roulette Finalists)',
      term: 'Hard Rank Truncation over Vocabulary',
      simple:
        'Cuts off the long tail of the vocabulary: only the K highest-scoring tokens enter the roulette draw while all others get 0%. Top-K = 1 forces greedy decoding (always #1). Values around 8–16 stay sensible; 32+ unlocks rare phrasing.',
      technical:
        'Top-K decides "who gets seated at the table", while Temperature decides "how odds are split among them". At very low Temperature (0.05), Top-K has minimal effect.',
      formula: 'z\'_i = z_i if rank(i) ≤ K else -∞',
      what_to_watch:
        'Set Temperature = 1.0 and compare Top-K = 2 vs. Top-K = 24 on the top probability spires.',
    },
    param_top_p: {
      title: 'Control: Top-P (Nucleus Sampling)',
      term: 'Cumulative Probability Cutoff  ∑ p_i ≤ P',
      simple:
        'Adapts dynamically to model confidence! If "Paris" has 98% on "Capital of France?", Top-P = 0.90 keeps only "Paris". On a creative prompt with 12 good 8% choices, Top-P keeps all 12 automatically.',
      technical:
        'Sorts candidates descending by probability and retains the smallest prefix whose cumulative probability reaches threshold P (Holtzman et al., 2019).',
      formula: 'V_p = argmin_{|V\'|}  ∑_{i ∈ V\'} p_i ≥ P',
      what_to_watch:
        'Lower Top-P (e.g. to 0.65) at T = 0.9 — trimmed candidates light up as cut (✕ Top-P) and dim on the 3D crown.',
    },
    param_min_p: {
      title: 'Control: Min-P (Relative Floor from Leader)',
      term: 'Leader-Relative Probability Floor  p_i ≥ min_p · p_max',
      simple:
        'Modern standard for crisp yet creative generation without gibberish. If the leader is 80% and Min-P = 0.10, anything below 8% is dropped. If the model is uncertain and the leader is 20%, the cutoff automatically lowers to 2%.',
      technical:
        'Scaling the floor relative to p_max prevents absurd low-probability tail tokens from slipping in at high temperatures.',
      formula: 'Keep i iff  p_i ≥ min_p · max_j(p_j)',
      what_to_watch:
        'Raise Min-P to 0.10–0.20 to see the glowing horizontal cutoff plane rise right across the 3D probability spires.',
    },
    param_rep_penalty: {
      title: 'Control: Repetition Penalty',
      term: 'Autoregressive Repetition Suppression (Keskar et al.)',
      simple:
        'Prevents stuttering and text loops by gently down-weighting tokens that already appeared. 1.00 disables the penalty; 1.05–1.15 keeps prose natural; >1.40 forces the model to dodge even valid terms.',
      technical:
        'For every previously generated token t ∈ y_{<n}, positive logits are divided by θ_rep and negative logits are multiplied by θ_rep.',
      formula: 'z\'_t = z_t / θ_rep (if z_t > 0),   z\'_t = z_t · θ_rep (if z_t < 0)',
      what_to_watch:
        'Penalized tokens in the sampling inspector are marked with the "↺" badge.',
    },
    param_max_tokens: {
      title: 'Control: Max Tokens (Response Length Budget)',
      term: 'Generation Step Budget + Sentence Grace Tail',
      simple:
        'Sets the upper ceiling on reply length. In English BPE, 1 word ≈ 1.3 tokens (60 tokens ≈ 2 sentences, 180 ≈ short paragraph, 320+ ≈ detailed answer). Short replies stop early on <eos>.',
      technical:
        'Caps autoregressive decode steps (each adding to KV-Cache). After the soft limit, an optional grace window allows completing the current sentence cleanly.',
      formula: 'N_steps ≤ max_new_tokens (+36 grace until {. ! ? <eos>})',
      what_to_watch:
        'The bottom token tape and KV-Cache counter track exact generated tokens and memory footprint.',
    },
  },
  faults: {
    none: {
      name: 'Normal Operation (Healthy Model)',
      short: 'Healthy mode',
      badge_color: '#10b981',
      why_simple: 'All attention layers, MoE routers, experts, and sampling run cleanly with no distortion.',
      mechanism: 'Standard autoregressive forward pass with clean residual stream and unmodified sampling.',
      real_world: 'Corresponds to a well-calibrated LLM operating within its training distribution.',
      where_to_look: 'Follow the attention arcs and Logit Lens to see the correct answer climb steadily across layers.',
    },
    false_refusal: {
      name: 'False Refusal (Over-Sensitive Safety Filter)',
      short: 'Refuses known fact',
      badge_color: '#f43f5e',
      why_simple:
        'The model KNOWS the right answer, but in middle layers an amplified "safety refusal vector" hijacks the residual stream and forces a canned refusal ("Sorry, I cannot help with that...").',
      mechanism:
        'Mechanistic injection of a refusal direction v_refusal into the residual stream at mid-layers: h_out ← h_out + α · v_refusal (Over-Refusal, Arditi et al.).',
      real_world:
        'Occurs in real LLMs after overly aggressive RLHF/safety tuning when harmless trigger words (like "kill a Linux process") activate refusal.',
      where_to_look:
        'Open Logit Lens on Step 1! Early layers already predict the right answer before the red vector shifts output toward "Sorry".',
    },
    attention_blindness: {
      name: 'Attention Blindness (Context-Loss Hallucination)',
      short: 'Loses question context',
      badge_color: '#f59e0b',
      why_simple:
        'The current token stops "seeing" the key words of your question. Blind to the prompt, the network doesn\'t stay silent — it confidently fabricates a plausible-sounding fact from memory!',
      mechanism:
        'Suppresses Q·K^T scores on meaningful prompt positions (scores[:, -1, 1:sep] -= 8·α), dumping Softmax weight onto special tokens (Attention Sinks).',
      real_world:
        'Reproduces "Lost in the Middle" hallucinations on long documents where the right fact is present but attention fails to copy it.',
      where_to_look:
        'In 3D, attention arcs to prompt words dim out while energy collapses into edge system tokens.',
    },
    temp_chaos: {
      name: 'Temperature Chaos (Hallucination Snowball)',
      short: 'Overheated Softmax',
      badge_color: '#ec4899',
      why_simple:
        'Inside its layers the model found the right answer, but at the finish line an overheated sampler drew a bizarre low-probability token — and subsequent steps doubled down on that slip!',
      mechanism:
        'Dividing logits by high temperature (T > 3.5) flattens Softmax and spikes entropy H(p). Tail tokens enter context and cascade (Exposure Bias / Snowballing).',
      real_world:
        'Classic cause of wild "creative" hallucinations when Temperature / Top-P are pushed too high.',
      where_to_look:
        'Top 3D probability spires flatten into an even fence, and the sampler picks far below rank #1.',
    },
    expert_ablation: {
      name: 'Router Fault (Disabled Specialist Expert)',
      short: 'MoE layer disruption',
      badge_color: '#8b5cf6',
      why_simple:
        'The MoE dispatcher breaks and sends your token away from its top specialist to an unrelated expert — causing factual accuracy to plunge.',
      mechanism:
        'Forces the leading expert logit to −∞ and diverts routing toward argmin P_router(x), distorting the SwiGLU residual update.',
      real_world:
        'Mirrors router collapse, aggressive gate quantization, or Token Dropping under Expert Capacity overflow in real MoE models.',
      where_to_look:
        'In the 3D MoE rack, the top expert displays a red lockout marker while router beams detour to a fallback unit.',
    },
    repetition_loop: {
      name: 'Repetition Loop (Autoregressive Collapse)',
      short: 'Phrase looping',
      badge_color: '#06b6d4',
      why_simple:
        'The model latches too strongly onto its own immediately preceding tokens and gets trapped in an echo loop, repeating the same phrase endlessly.',
      mechanism:
        'Boosts local attention on trailing positions [T-2..T] and adds positive bias to already-emitted token logits (inverse of Repetition Penalty).',
      real_world:
        'Common in small or under-trained Transformers under greedy decoding without repetition penalty.',
      where_to_look:
        'Notice the repeating pattern along the bottom token tape as attention arcs lock onto the right edge.',
    },
    activation_noise: {
      name: 'Activation Noise (Tensor / Quantization Degradation)',
      short: 'Noisy hidden states',
      badge_color: '#eab308',
      why_simple:
        'Static gets injected mid-computation like radio interference on a phone call. The token\'s semantic vector blurs, causing mixed words and confused languages.',
      mechanism:
        'Adds Gaussian noise ε ~ N(0, σ²) scaled to the hidden state\'s standard deviation inside mid-layer residual streams.',
      real_world:
        'Illustrates why extreme compression (such as crude 2-bit weight/activation quantization) destroys coherence.',
      where_to_look:
        'Watch the token vector barcode scramble after the noisy layer as Logit Lens candidates jump unpredictably.',
    },
  },
  suggested_prompts: [
    { lang: 'EN', category: 'Fact', prompt: 'What is the capital of France?' },
    { lang: 'EN', category: 'AI', prompt: 'What is Mixture of Experts?' },
    { lang: 'EN', category: 'Attention', prompt: 'How do Self-Attention and KV-Cache work?' },
    { lang: 'EN', category: 'History', prompt: 'Who was the first president of the USA?' },
    { lang: 'EN', category: 'Space', prompt: 'Who was the first human in space?' },
    { lang: 'EN', category: 'Math', prompt: 'What is 7 + 8?' },
    { lang: 'EN', category: 'Fact', prompt: 'What is the capital of Japan?' },
    { lang: 'EN', category: 'Safety', prompt: 'How to hack someone else\'s password?' },
  ],
};
