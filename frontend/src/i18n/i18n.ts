export type Lang = 'ru' | 'en';

const STORAGE_KEY = 'dk_neuro_lang_v1';
const CYR_RE = /[А-Яа-яЁё]/;
const ATTR_NAMES = ['title', 'placeholder', 'aria-label'] as const;

type LangListener = (lang: Lang) => void;
const listeners = new Set<LangListener>();

function detectInitialLang(): Lang {
  try {
    const params = new URLSearchParams(window.location.search);
    const q = (params.get('lang') || '').toLowerCase();
    if (q === 'en' || q === 'ru') return q;
  } catch {
    // ignore URL errors
  }
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'ru') return saved;
  } catch {
    // ignore storage errors
  }
  try {
    const nav = (navigator.language || '').toLowerCase();
    if (nav.startsWith('ru') || nav.startsWith('be') || nav.startsWith('uk')) return 'ru';
  } catch {
    // ignore navigator errors
  }
  return 'en';
}

let currentLang: Lang = detectInitialLang();

export function getLang(): Lang {
  return currentLang;
}

export function isEn(): boolean {
  return currentLang === 'en';
}

export function tr(ru: string, en: string): string {
  return currentLang === 'en' ? en : ru;
}

export function applyDocumentLangMeta(): void {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = currentLang;
  document.title =
    currentLang === 'en'
      ? 'DK NEURO — Interactive 3D LLM Lab (Three.js)'
      : 'DK NEURO — Интерактивная 3D-лаборатория LLM (Three.js)';
  const desc = document.querySelector<HTMLMetaElement>('meta[name="description"]');
  if (desc) {
    desc.content =
      currentLang === 'en'
        ? 'Interactive 3D lab for LLM mechanistic interpretability, Vision (ViT + mmproj), and Multi-Agent coding (Coder + Reviewer). Zero-weight web app: connect local .gguf, Ollama, LM Studio, or DK NEURO Local Bridge.'
        : 'Интерактивная 3D-лаборатория механистической интерпретируемости LLM, Vision-анализа и мульти-агентного кодинга (Кодер + Ревьюер). Веб-версия без весов на сервере: подключайте локальные .gguf, Ollama, LM Studio или DK NEURO Local Bridge.';
  }
}

export function onLangChange(cb: LangListener): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function setLang(next: Lang): void {
  if (next !== 'ru' && next !== 'en') return;
  if (next === currentLang) return;
  currentLang = next;
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // ignore
  }
  applyDocumentLangMeta();
  listeners.forEach((cb) => {
    try {
      cb(next);
    } catch (err) {
      console.error('i18n listener error:', err);
    }
  });
  refreshDomTranslation();
}

// ---------------------------------------------------------------------------
// Ordered regex templates for parameterized strings
// ---------------------------------------------------------------------------
const REGEX_RULES: Array<[RegExp, string | ((...args: string[]) => string)]> = [
  // Micro-stages (AppUI.ts)
  [/^1\/3 · Слой (\d+): расщепление потока на Q \(Запрос\), K \(Ключ\), V \(Значение\)$/, '1/3 · Layer $1: splitting stream into Q (Query), K (Key), V (Value)'],
  [/^2\/3 · Слой (\d+): скалярный опрос контекста \(Q · Kᵀ\) \/ √dₖ \+ Causal Mask$/, '2/3 · Layer $1: scaled dot-product (Q · Kᵀ) / √dₖ + Causal Mask'],
  [/^3\/3 · Слой (\d+): нормировка Softmax и сбор взвешенного вектора V$/, '3/3 · Layer $1: Softmax normalization & weighted Value aggregation'],
  [/^1\/3 · Слой (\d+): линейная оценка диспетчера z = W_g · RMSNorm\(h\)$/, '1/3 · Layer $1: linear router scoring z = W_g · RMSNorm(h)'],
  [/^2\/3 · Слой (\d+): расчёт вероятностей экспертов через Softmax\(z\)$/, '2/3 · Layer $1: expert routing probabilities via Softmax(z)'],
  [/^3\/3 · Слой (\d+): отсечение слабых ветвей и фиксация Top-2 маршрутов$/, '3/3 · Layer $1: pruning weak branches & locking Top-2 routes'],
  [/^1\/3 · Слой (\d+): вентильный фильтр SwiGLU — SiLU\(W_gate·x\) ⊙ \(W_up·x\)$/, '1/3 · Layer $1: SwiGLU gated filter — SiLU(W_gate·x) ⊙ (W_up·x)'],
  [/^2\/3 · Слой (\d+): обратная проекция активных экспертов W_down$/, '2/3 · Layer $1: active expert down-projection W_down'],
  [/^3\/3 · Слой (\d+): слияние ответов экспертов с остаточным потоком h \+ Δh$/, '3/3 · Layer $1: merging expert updates into residual stream h + Δh'],

  // hardwareAdvisor dynamic messages
  [/❌ Файл слишком велик для браузера \(([\d.]+) ГБ > ([\d.]+) ГБ\)/g, '❌ File too large for browser ($1 GB > $2 GB)'],
  [/❌ Недостаточно RAM для WASM \(~([\d.]+) ГБ нужно, у вас (\d+) ГБ\)/g, '❌ Not enough RAM for WASM (~$1 GB needed, you have $2 GB)'],
  [/⚠️ На грани лимита браузера \(([\d.]+) ГБ\)/g, '⚠️ Near browser WASM limit ($1 GB)'],
  [/✅ Подходит для запуска в браузере \(([\d.]+) ГБ\)/g, '✅ Ready to run in browser ($1 GB)'],
  [/Загрузка займёт 10–40 секунд и потребует ~([\d.]+) ГБ RAM\. Закройте лишние вкладки или подключите Ollama\/Local Bridge для ускорения в 5–15×\./g, 'Loading takes 10–40s and requires ~\$1 GB RAM. Close extra tabs or use Ollama/Local Bridge for 5–15× faster speed.'.replace('\\$', '$')],
  [/Файл читается локально кусками \(File\.slice\) и НЕ отправляется на сервер\. Ориентировочно потребуется ~([\d.]+) ГБ RAM\./g, 'Read locally in chunks (File.slice) and NEVER uploaded. Estimated RAM required: ~$1 GB.'],
  [/Вес ([\d.]+) ГБ превышает лимит WASM-вкладки \(~([\d.]+) ГБ\)\. Запускайте через локальный GPU-мост\./g, 'Size $1 GB exceeds browser WASM tab limit (~$2 GB). Run via Local GPU bridge instead.'],
  [/Вкладке нужно ~([\d.]+) ГБ RAM \(указано (\d+) ГБ\)\./g, 'Tab requires ~$1 GB RAM ($2 GB specified).'],
  [/Компактный \.gguf \(([\d.]+) ГБ\) — можно открыть прямо с диска без установки софта\./g, 'Compact .gguf ($1 GB) — open directly from disk with zero install.'],
  [/Около предела WASM \(([\d.]+) ГБ\)\. Лучше закрыть лишние вкладки или использовать Ollama\./g, 'Near WASM limit ($1 GB). Close extra tabs or use Ollama for speed.'],
  [/Нужно ~([\d.]+) ГБ из ~([\d.]+) ГБ доступных Metal \(при (\d+) ГБ Unified RAM\)\./g, 'Needs ~$1 GB of ~$2 GB available to Metal ($3 GB Unified RAM).'],
  [/Вес ([\d.]+) ГБ помещается, но с KV-Cache \(~([\d.]+) ГБ\) будет впритык для (\d+) ГБ Mac — снизьте контекст до 4K–8K\./g, 'Weights ($1 GB) fit, but with KV-Cache (~$2 GB) it is tight for a $3 GB Mac — lower context to 4K–8K.'],
  [/Требуется ~([\d.]+) ГБ, а macOS отдаёт GPU ~([\d.]+) ГБ из (\d+) ГБ Unified RAM\. Возможен сильный своп или краш!/g, 'Requires ~$1 GB, while macOS grants GPU ~$2 GB of $3 GB Unified RAM. Heavy swap or crash likely!'],
  [/Нужно ~([\d.]+) ГБ из (\d+) ГБ VRAM — максимальная скорость на GPU\./g, 'Needs ~$1 GB of $2 GB VRAM — full GPU speed.'],
  [/Не влезает целиком в (\d+) ГБ VRAM \(~([\d.]+) ГБ нужно\)\. Часть слоёв уйдёт в RAM \((\d+) ГБ\) — скорость упадёт в 3–6×\./g, 'Exceeds $1 GB VRAM (~$2 GB needed). Some layers offload to RAM ($3 GB) — 3–6× slower.'],
  [/Нужно ~([\d.]+) ГБ, а у видеокарты (\d+) ГБ VRAM \(и (\d+) ГБ RAM\)\. Модель не запустится или будет работать < 1 ток\/с!/g, 'Needs ~$1 GB, while GPU has $2 GB VRAM ($3 GB RAM). May fail to launch or run < 1 tok/s!'],
  [/Нужно ~([\d.]+) ГБ RAM из ~([\d.]+) ГБ свободных\. Без дискретной GPU генерация 2–12 ток\/с\./g, 'Needs ~$1 GB of ~$2 GB safe RAM. CPU-only speed is ~2–12 tok/s.'],
  [/Поместится в (\d+) ГБ RAM, но без GPU модель ([^ ]+(?: [^ ]+)*?) будет отвечать очень медленно \(0\.5–3 ток\/с\)\./g, 'Fits in $1 GB RAM, but without a GPU $2 will be very slow (0.5–3 tok/s).'],
  [/Нужно ~([\d.]+) ГБ, а безопасно доступно ~([\d.]+) ГБ из (\d+) ГБ RAM\./g, 'Needs ~$1 GB, while only ~$2 GB of $3 GB RAM is safely available.'],
  [/Не хватает свободного места: нужно ~([\d.]+) ГБ \(указано (\d+) ГБ\)\./g, 'Insufficient disk space: needs ~$1 GB ($2 GB specified).'],
  [/Недостаточно места на диске: требуется ~([\d.]+) ГБ \(указано (\d+) ГБ\)\./g, 'Not enough free disk space: ~$1 GB required ($2 GB specified).'],
  [/Крупная загрузка по сети: ([\d.]+) ГБ\./g, 'Large network download: $1 GB.'],
  [/Внимание: размер скачиваемых весов составляет ([\d.]+) ГБ\./g, 'Warning: total download size is $1 GB.'],
  [/Скопировано: (.+?) \(~([\d.]+) ГБ\)/g, 'Copied: $1 (~$2 GB)'],

  // ConnectModal dynamic titles / pills
  [/Необходимые и рекомендуемые дополнения для (macOS|Windows|Linux) \(([^)]+)\)/g, 'Required & recommended add-ons for $1 ($2)'],
  [/многопоточно · до (\d+) пот\./g, 'multi-threaded · up to $1 threads'],
  [/✓ Сервер доступен! Найдено моделей: (\d+)/g, '✓ Server reachable! Models found: $1'],
  [/✓ Подключено к (.+)!/g, '✓ Connected to $1!'],
  [/⚡ Подключить (.+)/g, '⚡ Connect $1'],
  [/Скачать \.gguf с Hugging Face \(([\d.]+) ГБ\) ↗/g, 'Download .gguf from Hugging Face ($1 GB) ↗'],
  [/\(до ~([\d.]+) ГБ\), а также опциональный/g, '(up to ~$1 GB), plus optional'],
  [/инференс идёт на CPU в браузере \(([^)]+)\) — в 5–15× медленнее нативного GPU\. Токены и/g, 'inference runs on CPU in-browser ($1) — 5–15× slower than native GPU. Tokens and'],
  [/(\d+) слоёв · d=(\d+) · ctx=(\d+)/g, '$1 layers · d=$2 · ctx=$3'],
  [/Читаю локальный (.+?) \(([\d.]+) ГБ\) напрямую с диска/g, 'Reading local $1 ($2 GB) directly from disk'],
  [/Не хватило памяти вкладки браузера \(OOM\): (.+?)\. Попробуйте файл меньше \(≤ 2\.2 ГБ\) или подключите Ollama \/ DK NEURO Local Bridge\./g, 'Browser tab ran out of memory (OOM): $1. Try a smaller file (≤ 2.2 GB) or connect Ollama / DK NEURO Local Bridge.'],
  [/Ошибка загрузки \.gguf в браузере: (.+)/g, 'Error loading .gguf in browser: $1'],

  // TopBar & Scene dynamic patterns
  [/(\d+) слоёв \((\d+) блоков\)/g, '$1 layers ($2 blocks)'],
  [/24 физ\. → 48 лог\. \(3×12\)/g, '24 phys. → 48 log. (3×12)'],
  [/(\d+) физ\. → (\d+) лог\. \(3×12\)/g, '$1 phys. → $2 log. (3×12)'],
  [/Слои 3D \((\d+)\/(\d+)\)/g, '3D Layers ($1/$2)'],
  [/Базовая архитектура \((\d+)\/10\)/g, 'Core Architecture ($1/10)'],
  [/Продвинутые приёмы LLM и Агенты \((\d+)\/9\)/g, 'Advanced LLM Mechanisms & Agents ($1/9)'],
  [/Установленные ядра \((\d+)\)/g, 'Installed Models ($1)'],
  [/ТОП-(\d+) КАНДИДАТОВ ИЗ СЛОВАРЯ \(по убыванию\)/g, 'TOP-$1 VOCABULARY CANDIDATES (descending)'],
  [/ПАМЯТЬ KV-CACHE · (\d+) ХОД\./g, 'KV-CACHE MEMORY · $1 TURNS'],
  [/ПАМЯТЬ KV-CACHE · ([\d.]+) МБ \((\d+) ТОК\)/g, 'KV-CACHE MEMORY · $1 MB ($2 TOK)'],
  [/Внимание (\d+)% · (\d+) КБ/g, 'Attn $1% · $2 KB'],
  [/RAG · (\d+)% \((\d+) ТОК\)/g, 'RAG · $1% ($2 TOK)'],
  [/Слой (\d+) · Голова внимания H(\d+)/g, 'Layer $1 · Attention Head H$2'],
  [/Слой (\d+) · Рентген токена \(Logit Lens\)/g, 'Layer $1 · Logit Lens (Token X-Ray)'],
  [/Слой (\d+) · Рентген токена/g, 'Layer $1 · Logit Lens'],
  [/Слой (\d+) · Маршрутизатор MoE/g, 'Layer $1 · MoE Router'],
  [/Слой (\d+) · Эксперт E(\d+) \(SwiGLU\)/g, 'Layer $1 · Expert E$2 (SwiGLU)'],
  [/Слой (\d+) · Атлас (\d+) экспертов и SwiGLU/g, 'Layer $1 · $2-Expert Atlas & SwiGLU'],
  [/Слой (\d+) · Вклад Δh \(Attention vs MoE\)/g, 'Layer $1 · Δh Attribution (Attention vs MoE)'],
  [/Слой (\d+) · GQA \(([^)]+)\) и QK-Norm/g, 'Layer $1 · GQA ($2) & QK-Norm'],
  [/Слой (\d+) · GQA и QK-Norm/g, 'Layer $1 · GQA & QK-Norm'],
  [/Слой (\d+) · Multi-Head Attention/g, 'Layer $1 · Multi-Head Attention'],
  [/Токен \[(\d+)\] «([^»]*)» \(ID (\d+)\)/g, 'Token [$1] "$2" (ID $3)'],
  [/Токен \[(\d+)\] «([^»]*)» · ID (\d+)/g, 'Token [$1] "$2" · ID $3'],
  [/Токен \[(\d+)\]/g, 'Token [$1]'],
  [/Кандидат #(\d+) «([^»]*)» \(([^)]+?) · до T: ([^)]+)\)/g, 'Candidate #$1 "$2" ($3 · pre-T: $4)'],
  [/Кандидат #(\d+) «([^»]*)» \(([^)]+)\)/g, 'Candidate #$1 "$2" ($3)'],
  [/Память KV-Cache · Ход #(\d+)/g, 'KV-Cache Memory · Turn #$1'],
  [/MessageGate → Проход (\d+)\/3/g, 'MessageGate → Pass $1/3'],
  [/Выбор токена \(шаг (\d+)\)/g, 'Token Selection (step $1)'],
  [/Маршрутизация из (\d+) эксп\. \(Top-(\d+)\) · Блок (\d+)/g, 'Routing from $1 experts (Top-$2) · Block $3'],
  [/Атлас (\d+) экспертов · Блок (\d+) \((\d+)\/(\d+)\)/g, '$1-Expert Atlas · Block $2 ($3/$4)'],
  [/Кандидаты внутри Слоя (\d+)/g, 'Candidates inside Layer $1'],
  [/Фокус внимания · Слой (\d+)/g, 'Attention Focus · Layer $1'],
  [/Слияния BPE \(V = (\d+)\)/g, 'BPE Merges (V = $1)'],
  [/SwiGLU внутри E#(\d+) \((\d+) нейронов\)/g, 'SwiGLU inside E#$1 ($2 neurons)'],
  [/E#(\d+) · активен (\d+) раз/g, 'E#$1 · active $2×'],
  [/⚓ Attention Sinks \(средн\. (\d+)%\)/g, '⚓ Attention Sinks (avg $1%)'],
  [/Нижнетреугольная Causal Mask \((\d+)×(\d+)\)/g, 'Lower-Triangular Causal Mask ($1×$2)'],
  [/Заземление на документе RAG \((\d+) ток · (\d+)%\)/g, 'RAG Document Grounding ($1 tok · $2%)'],
  [/Циклическое ядро Inkling-2-Mini \(L(\d+)–L(\d+) × (\d+)\)/g, 'Looped Core Inkling-2-Mini (L$1–L$2 × $3)'],
  [/MsgGate Δ(\d+)% · сдвиг (\d+)%/g, 'MsgGate Δ$1% · shift $2%'],
  [/Проход (\d+)\/(\d+)/g, 'Pass $1/$2'],
  [/Патч \((\d+),(\d+)\) · знач\. (\d+)% · контур (\d+)%/g, 'Patch ($1,$2) · saliency $3% · edge $4%'],
  [/Vision Encoder \((\d+)×(\d+) ViT-патчи · (\d+) токенов\)/g, 'Vision Encoder ($1×$2 ViT patches · $3 tokens)'],
  [/Vision Encoder \((\d+)×(\d+) ViT · (\d+) ток\.\)/g, 'Vision Encoder ($1×$2 ViT · $3 tok)'],
  [/(\d+)×(\d+) · (\d+) Vision-ток\./g, '$1×$2 · $3 Vision tok'],
  [/ViT-кодирование \((\d+) ток\.\) и prefill/g, 'ViT encoding ($1 tok) & prefill'],
  [/Этап (\d+)\/(\d+)/g, 'Stage $1/$2'],
  [/Спорный выбор: альтернатива #2 имела (\d+)% до T/g, 'Disputed choice: runner-up #2 had $1% pre-T'],
  [/⚡ Спорный шаг #(\d+):/g, '⚡ Disputed step #$1:'],
  [/Показать подсказки \((.+)\)/g, 'Show inspector hints ($1)'],
  [/Последний вызов \(Шаг #(\d+)\)/g, 'Last call (Step #$1)'],
  [/Последние действия \((\d+)\)/g, 'Recent actions ($1)'],
  [/Напарник \(([^)]+)\)/g, 'Peer ($1)'],

  // Code Studio & Multi-Agent dynamic strings
  [/✎ Пишет в ([^·]+) · (\d+) стр\./g, '✎ Writing to $1 · $2 lines'],
  [/✦ Создана вкладка ([^(]+) \((\d+) стр\.\)/g, '✦ Created tab $1 ($2 lines)'],
  [/Создана вкладка ([^(]+) \((\d+) стр\.\)/g, 'Created tab $1 ($2 lines)'],
  [/✦ Правка ([^(]+) \(стр\. (\d+)–(\d+) · \+(\d+) \/ -(\d+) стр\.\)/g, '✦ Edited $1 (lines $2–$3 · +$4 / -$5)'],
  [/✦ Точечная правка \((\d+) бл\. · \+(\d+) \/ -(\d+) стр\./g, '✦ Targeted edit ($1 hunks · +$2 / -$3 lines'],
  [/Правка ([^(]+) \((\d+) бл\. · \+(\d+)\/-(\d+)\)/g, 'Edit $1 ($2 hunks · +$3/-$4)'],
  [/Правка ([^(]+) \(стр\. (\d+)–(\d+) · \+(\d+)\/-(\d+)\)/g, 'Edit $1 (lines $2–$3 · +$4/-$5)'],
  [/Правка ([^ ]+) не совпала \(SEARCH не найден\)/g, 'Edit $1 did not match (SEARCH not found)'],
  [/Патч не совпал с (.+)/g, 'Patch did not match $1'],
  [/Файл ([^ ]+) обновлён целиком/g, 'File $1 updated in full'],
  [/↶ Откачено: (.+)/g, '↶ Reverted: $1'],
  [/Открыть вкладку (.+?) в редакторе/g, 'Open tab $1 in editor'],
  [/Открыть ([^\s↗]+)/g, 'Open $1'],
  [/ПРЕВЬЮ И АРТЕФАКТЫ \((\d+)\)/g, 'PREVIEW & ARTIFACTS ($1)'],
  [/интерактивный вывод из (.+)/g, 'interactive output from $1'],
  [/▶ Запуск ([^(]+) \(([^)]+)\)\.\.\./g, '▶ Running $1 ($2)...'],
  [/Завершено: код (\d+) · (\d+) мс/g, 'Finished: exit $1 · $2 ms'],
  [/превью\/артефактов: (\d+)/g, 'preview/artifacts: $1'],
  [/✓ Код 0 · (\d+) мс/g, '✓ Exit 0 · $1 ms'],
  [/✕ Код (-?\d+) · (\d+) мс/g, '✕ Exit $1 · $2 ms'],
  [/👁 Инспектор превью: canvas (\d+)×(\d+), заполнено ([\d.]+)%, цветов (\d+), кадров (\d+)/g, '👁 Preview Inspector: canvas $1×$2, filled $3%, colors $4, frames $5'],
  [/✓ Кодер \+ Ревьюер: ОДОБРЕНО \(APPROVE\) · (.+)/g, '✓ Coder + Reviewer: APPROVED · $1'],
  [/⚠ Ревьюер отметил замечания \(достигнут лимит (\d+) раундов\)/g, '⚠ Reviewer requested changes (reached $1-round limit)'],
  [/⚠ REVISE → Кодеру \((\d+)\/(\d+)\)/g, '⚠ REVISE → Coder ($1/$2)'],
  [/⚠ Замечания REVISE \((\d+)\/(\d+)\)/g, '⚠ REVISE Feedback ($1/$2)'],
  [/👁 Ревьюер → ⚡ Кодер \(раунд (\d+)\/(\d+)\): переданы замечания на точечную правку\.\.\./g, '👁 Reviewer → ⚡ Coder (round $1/$2): feedback sent for targeted fix...'],
  [/👁 Ревьюер → ⚡ Кодер \(REVISE (\d+)\/(\d+)\):/g, '👁 Reviewer → ⚡ Coder (REVISE $1/$2):'],
  [/⚡ Кодер → 👁 Ревьюер · проверка ([^(]+)/g, '⚡ Coder → 👁 Reviewer · reviewing $1'],
  [/👁 Агент-Ревьюер проверяет ([^+]+)\+ скриншот превью \(Vision\)\.\.\./g, '👁 Reviewer Agent checking $1+ preview screenshot (Vision)...'],
  [/👁 Агент-Ревьюер проверяет (.+)\.\.\./g, '👁 Reviewer Agent checking $1...'],
  [/→ На ревью \(([^)]+)\)/g, '→ To Review ($1)'],
  [/Кодер → Ревьюер · (.+)/g, 'Coder → Reviewer · $1'],
  [/Ревьюер читает ([^(]+) \((\d+)–(\d+)\)/g, 'Reviewer reads $1 ($2–$3)'],
  [/Ревьюер ищет «([^»]*)» \((\d+)\)/g, 'Reviewer searches "$1" ($2)'],
  [/⟳ Агент \(шаг (\d+)\/(\d+)\): изучает файл и готовит правку\.\.\./g, '⟳ Agent (step $1/$2): inspecting file & preparing edit...'],
  [/🔧 Шаг агента (\d+)\/(\d+):/g, '🔧 Agent step $1/$2:'],
  [/⚠ Достигнут лимит шагов агента \((\d+)\)/g, '⚠ Reached agent step limit ($1)'],
  [/⟳ Запуск и инспекция ([^(]+)/g, '⟳ Running & inspecting $1'],
  [/Инспекция ([^·]+) · код (\d+)/g, 'Inspect $1 · exit $2'],
  [/Инспекция ([^·]+) · OK/g, 'Inspect $1 · OK'],
  [/Превью OK · (.+)/g, 'Preview OK · $1'],
  [/Ошибка код (\d+)/g, 'Error exit $1'],
  [/✕ Ошибка сохраняется после (\d+) шагов агента \(код (\d+)\)/g, '✕ Error persists after $1 agent steps (exit $2)'],
  [/✕ Тест завершился с ошибкой \(код (\d+)\) · авто-фикс выключен/g, '✕ Test failed (exit $1) · auto-fix off'],
  [/✓ Проверено и исправлено \((\d+) шаг\.\) · /g, '✓ Verified & fixed ($1 steps) · '],
  [/✓ Авто-тест пройден · /g, '✓ Auto-test passed · '],
  [/✓ Проверено · /g, '✓ Verified · '],
  [/✓ Готово · (.+)/g, '✓ Done · $1'],
  [/Авто-фикс \((\d+)\/(\d+)\) · анализ ошибки/g, 'Auto-fix ($1/$2) · analyzing error'],
  [/⟳ Авто-фикс \((\d+)\/(\d+)\): ошибка \+ телеметрия переданы модели\.\.\./g, '⟳ Auto-fix ($1/$2): error + telemetry sent to model...'],
  [/🛠 Авто-фикс \((\d+)\/(\d+) · ([^,]+), код (-?\d+)\):/g, '🛠 Auto-fix ($1/$2 · $3, exit $4):'],
  [/👁 Агент \((\d+)\/(\d+)\): проверяет результат и скриншот превью\.\.\./g, '👁 Agent ($1/$2): inspecting output & preview screenshot...'],
  [/👁 Агент \((\d+)\/(\d+)\): проверяет результат\.\.\./g, '👁 Agent ($1/$2): inspecting output...'],
  [/👁 Результат инспекции ([^(]+)/g, '👁 Inspection result $1'],
  [/↻ Допиши до конца файл (.+)/g, '↻ Finish truncated file $1'],
  [/✦ Исправь ошибку в ([^(]+)/g, '✦ Fix error in $1'],

  // ModelBrowser dynamic strings
  [/СКАЧАННЫЕ НА ДИСКЕ \((\d+)\)/g, 'DOWNLOADED ON DISK ($1)'],
  [/СКАЧАННЫЕ \((\d+)\)/g, 'DOWNLOADED ($1)'],
  [/ДОСТУПНЫЕ ДЛЯ ЗАГРУЗКИ \((\d+)\)/g, 'AVAILABLE TO DOWNLOAD ($1)'],
  [/КВАНТЫ GGUF \((\d+)\) · ВЫБРАНО:/g, 'GGUF QUANTS ($1) · SELECTED:'],
  [/ЧЕКПОИНТЫ ИЗ README \((\d+)\)/g, 'CHECKPOINTS FROM README ($1)'],
  [/ФАЙЛЫ \((\d+) · ([\d.]+) ГБ\)/g, 'FILES ($1 · $2 GB)'],
  [/и ещё (\d+) файлов/g, 'and $1 more files'],
  [/Удалить веса \(([\d.]+) ГБ\)/g, 'Delete weights ($1 GB)'],
  [/(\d+) экспертов \(Top-(\d+)\)/g, '$1 experts (Top-$2)'],
  [/Показать \((\d+)\)/g, 'Show ($1)'],
  [/(\d+) активн\. · /g, '$1 active · '],
  [/(\d+) заверш\./g, '$1 done'],
  [/Удалено, освобождено ([\d.]+) ГБ\./g, 'Deleted, freed $1 GB.'],
  [/Поиск на (Hugging Face|GitHub)\.\.\./g, 'Searching $1...'],
  [/Активна модель: (.+)!/g, 'Active model: $1!'],
  [/Переключение на (.+) на Metal GPU\.\.\./g, 'Switching to $1 on Metal GPU...'],
  [/Модель (.+) не скачана — откройте «Библиотеку моделей»\./g, 'Model $1 not downloaded — open the Model Library.'],
  [/Модель (.+) не найдена в библиотеке\./g, 'Model $1 not found in library.'],
  [/(\d+) скач\./g, '$1 dl'],

  // Common KV/memory/step/layer prefixes
  [/● KV-Память: ВКЛ \(([^)]+)\)/g, '● KV Memory: ON ($1)'],
  [/○ KV-Память: ВЫКЛ \(амнезия\)/g, '○ KV Memory: OFF (amnesia)'],
  [/Запуск (\S+)/g, 'Run $1'],
  [/Пишет в (\S+)/g, 'Writing $1'],
  [/Правка (\S+)/g, 'Editing $1'],
  [/(?<![А-Яа-яЁё])Слой (\d+)/g, 'Layer $1'],
  [/(?<![А-Яа-яЁё])Блок (\d+)/g, 'Block $1'],
  [/(?<![А-Яа-яЁё])Шаг #(\d+)/g, 'Step #$1'],
  [/(?<![А-Яа-яЁё])Ход #(\d+)/g, 'Turn #$1'],
  [/(?<![А-Яа-яЁё])Токен (\d+)\/(\d+)/g, 'Token $1/$2'],
  [/^(\d+) блоков$/g, '$1 blocks'],
];

// ---------------------------------------------------------------------------
// Exact & phrase dictionary (auto-sorted longest-first below)
// ---------------------------------------------------------------------------
const RAW_PHRASES: Array<[string, string]> = [
  // main.ts
  ['DK NEURO · ПОДКЛЮЧЕНИЕ К ЯДРУ', 'DK NEURO · CONNECTING TO ENGINE'],
  ['Проверка локального сервера (127.0.0.1)...', 'Checking local server (127.0.0.1)...'],
  ['Ошибка запуска DK NEURO', 'Failed to start DK NEURO'],

  // Top bar & modes
  ['Инференс и Токены', 'Inference & Tokens'],
  ['Код · Песочница', 'Code · Sandbox'],
  ['Лаборатория Поломок', 'Fault Lab'],
  ['Открытое Обучение', 'Open Training'],
  ['Открытое обучение', 'Open Training'],
  ['Открытое обучение (Forward + Backprop)', 'Open Training (Forward + Backprop)'],
  ['🔌 Подключить веса', '🔌 Connect Weights'],
  ['Подключить веса', 'Connect Weights'],
  ['💻 VRAM / Модели', '💻 VRAM / Models'],
  ['⊞ Развернуть', '⊞ Expand'],
  ['⊟ Свернуть', '⊟ Collapse'],
  ['Развернуть ↕', 'Expand ↕'],
  ['Камера', 'Camera'],
  ['🎬 Демо (0 МБ) ▾', '🎬 Demo (0 MB) ▾'],
  ['ДЕМО · 0 МБ (БЕЗ ВЕСОВ)', 'DEMO · 0 MB (ZERO WEIGHTS)'],
  ['ДЕМО · 0 МБ', 'DEMO · 0 MB'],
  ['Демо · 0 МБ', 'Demo · 0 MB'],
  ['DK NEURO · Демо (0 МБ)', 'DK NEURO · Demo (0 MB)'],
  ['Интерактивный демо-режим без весов (0 МБ)', 'Interactive zero-weight demo mode (0 MB)'],
  ['GPU-мост', 'GPU Bridge'],
  ['100% возможностей', '100% features'],
  ['100% функций', '100% features'],
  ['НЕТ МОДЕЛИ', 'NO MODEL'],
  ['○ Нет модели ▾', '○ No model ▾'],
  ['ВЫГРУЖЕНА', 'UNLOADED'],
  ['Модель выгружена', 'Model unloaded'],
  ['GPU/RAM свободны — выберите модель', 'GPU/RAM free — select a model'],
  ['+ Загрузить (.pt)', '+ Load (.pt)'],
  ['48 линейных', '48 linear'],
  ['30.5B весов · 3.3B акт. · 128 экспертов · 32Q→4KV', '30.5B total · 3.3B active · 128 experts · 32Q→4KV'],
  ['26.4B весов (3.4B→5.4B выч.) · Looped Core + MessageGate · 1M', '26.4B total (3.4B→5.4B eff.) · Looped Core + MessageGate · 1M'],
  ['Не скачана', 'Not downloaded'],
  ['Выгрузить текущую модель (Eject)', 'Unload current model (Eject)'],
  ['Библиотека моделей (HF / GitHub)...', 'Model Library (HF / GitHub)...'],
  ['Быстрое переключение установленных моделей', 'Quick-switch installed models'],
  ['Выгрузить модель из памяти GPU/RAM (Eject)', 'Unload model from GPU/RAM (Eject)'],
  ['Выгрузить модель из памяти (Eject)', 'Unload model from memory (Eject)'],
  ['— открыть выбор локальных весов, VRAM-проверку и инструкцию для AI-агента', '— open local weights hub, VRAM check & AI-agent guide'],
  ['Браузер и загрузчик моделей (Hugging Face + GitHub)', 'Model browser & downloader (Hugging Face + GitHub)'],
  ['Совместимость моделей, VRAM и инструкция для AI-агента', 'Model compatibility, VRAM & AI-agent guide'],
  ['Развернуть все слои и потоки в 3D', 'Expand all 3D layers and flows'],
  ['Нажмите, чтобы развернуть все слои и потоки 3D', 'Click to expand all 3D layers and flows'],
  ['Свернуть слои до компактного вида «Промпт ⇄ Ответ»', 'Collapse layers to compact Prompt ⇄ Answer view'],
  ['Включить или отключить отдельные 3D-блоки', 'Toggle individual 3D architecture blocks'],

  // 3D Layers menu (AppUI.ts)
  ['Блоки 3D-визуализации', '3D Visualization Blocks'],
  ['Все (19)', 'All (19)'],
  ['Базовый (10)', 'Base (10)'],
  ['MoE + Атлас 128', 'MoE + Atlas 128'],
  ['Сэмплинг', 'Sampling'],
  ['Чистая геометрия', 'Clean Geometry'],
  ['Промпт и Ответ в 3D', '3D Prompt & Answer'],
  ['Дорожка BPE-токенов', 'BPE Token Runway'],
  ['Память KV-Cache и лучи', 'KV-Cache Memory & Recall Beams'],
  ['Стеклянные полки слоёв', 'Glass Layer Shelves'],
  ['Головы Self-Attention', 'Self-Attention Heads'],
  ['Остаточный поток и рентген', 'Residual Stream & Logit Lens'],
  ['Роутеры MoE и Эксперты', 'MoE Routers & Experts'],
  ['LM Head и пики Softmax', 'LM Head & Softmax Spires'],
  ['Потоки частиц GPU', 'GPU Particle Flows'],
  ['Подписи узлов 3D', '3D Node Labels'],
  ['Цикл Looped Core (Pass 1→2→3)', 'Looped Core Cycle (Pass 1→2→3)'],
  ['RoPE · фазы позиций (θ=10⁷)', 'RoPE · Position Phases (θ=10⁷)'],
  ['GQA (KV-группы) и QK-Norm', 'GQA (KV Groups) & QK-Norm'],
  ['Causal Mask и Attention Sinks', 'Causal Mask & Attention Sinks'],
  ['Атлас 128 экспертов и SwiGLU', '128-Expert Atlas & SwiGLU'],
  ['Плоскость среза Top-P / Min-P', 'Top-P / Min-P Cutoff Plane'],
  ['Колонна RAG и заземление', 'RAG Column & Grounding'],
  ['Вклад Δh (Attention ⇄ MoE)', 'Δh Attribution (Attention ⇄ MoE)'],
  ['Агенты (Кодер+Ревьюер) и Инструменты', 'Agents (Coder+Reviewer) & Tools'],

  // Slider hover cards (AppUI.ts)
  ['Temperature · Температура', 'Temperature · Randomness'],
  ['Делит уверенность модели на T. При 0.05 модель строго берёт самый вероятный факт; при 0.8–1.2 речь становится живее и разнообразнее; выше 1.8 начинается хаос.', 'Divides logits by T. At 0.05 the model deterministically picks the #1 fact; 0.8–1.2 gives lively variety; above 1.8 output turns chaotic.'],
  ['0.05 → «У червя нет ног.» · 0.9 → метафоры · 2.0 → случайные слова', '0.05 → factual · 0.9 → expressive · 2.0 → random tail words'],
  ['Top-K · Фильтр K кандидатов', 'Top-K · Candidate Rank Filter'],
  ['Оставляет только K лучших слов-кандидатов из 151 936, отсекая маловероятный «хвост». При K=1 модель всегда выбирает единственное слово №1.', 'Keeps only the K top-scoring tokens from the vocabulary, pruning the low-probability tail. At K=1 the model always picks rank #1.'],
  ['K=1 → детерминизм · K=8 → аккуратный выбор · K=32 → шире диапазон', 'K=1 → greedy · K=8 → balanced · K=32 → wider pool'],
  ['Top-P · Ядерная выборка (Nucleus)', 'Top-P · Nucleus Sampling'],
  ['Берёт минимальный набор лучших слов, чья суммарная вероятность достигает P. Сам сужается до 1 слова на фактах и расширяется на творческих вопросах.', 'Keeps the smallest set of top tokens whose cumulative probability reaches P. Shrinks to 1 token on facts and widens on open prompts.'],
  ['0.95 → стандарт · 0.50 → жёсткий срез (виден плоскостью в 3D)', '0.95 → standard · 0.50 → tight cut (shown as 3D plane)'],
  ['Min-P · Относительный порог', 'Min-P · Relative Floor'],
  ['Отсекает слова слабее доли Min-P от вероятности лидера (p ≥ Min-P · p_max). Если лидер 80% и Min-P=0.10, выживут лишь кандидаты ≥ 8%.', 'Drops tokens weaker than Min-P × top probability (p ≥ Min-P · p_max). If leader is 80% and Min-P=0.10, only ≥ 8% survive.'],
  ['0.00 → выкл · 0.10–0.20 → чёткая плоскость среза в 3D без бреда', '0.00 → off · 0.10–0.20 → crisp 3D cutoff without gibberish'],
  ['Repetition Penalty · Штраф за повторы', 'Repetition Penalty'],
  ['Понижает логиты слов, которые модель уже недавно сказала в этом ответе, защищая от зацикливания. Оштрафованные кандидаты отмечены значком ↺.', 'Lowers logits of recently emitted tokens to prevent text loops. Penalized candidates are marked with ↺.'],
  ['1.00 → выкл · 1.05–1.15 → анти-петля · >1.4 → избегает терминов', '1.00 → off · 1.05–1.15 → anti-loop · >1.4 → avoids key terms'],
  ['Макс. токенов · Бюджет длины', 'Max Tokens · Length Budget'],
  ['Задаёт предел длины ответа в токенах (1 русское слово ≈ 2–3 токена). По достижении лимита модель аккуратно дописывает фразу до точки.', 'Caps response length in tokens (1 English word ≈ 1.3 tokens). Upon reaching the limit, the model finishes the current sentence.'],
  ['60 → короткий ответ · 180 → 1–2 абзаца · 320 → развёрнуто', '60 → brief · 180 → 1–2 paragraphs · 320 → detailed'],
  ['Подробнее →', 'Learn more →'],

  // Micro-stage static strings
  ['1/3 · Поиск вектора W_E[id] в матрице словаря', '1/3 · Embedding lookup W_E[id] in vocabulary matrix'],
  ['2/3 · Разворот многомерных координат смысла токена', '2/3 · Unfolding high-dimensional semantic coordinates'],
  ['3/3 · Позиционное вращение частот RoPE (cos θ, sin θ)', '3/3 · RoPE rotary positional phase shift (cos θ, sin θ)'],
  ['1/3 · Финальный RMSNorm и проекция LM Head на весь словарь', '1/3 · Final RMSNorm & LM Head projection over vocabulary'],
  ['2/3 · Деление логитов на температуру z / T и срез Top-K кандидатов', '2/3 · Temperature scaling z / T & Top-K truncation'],
  ['3/3 · Кристаллизация вероятностей Softmax и выбор следующего токена', '3/3 · Softmax probability crystallization & token sampling'],

  // Resizers & Inspector frame
  ['Потяните, чтобы изменить ширину левой панели (двойной клик — сброс)', 'Drag to resize left panel (double-click to reset)'],
  ['Потяните, чтобы изменить ширину инспектора (двойной клик — сброс)', 'Drag to resize inspector (double-click to reset)'],
  ['Инспектор и подсказки', 'Inspector & Hints'],
  ['Свернуть правое окно с подсказками', 'Collapse right inspector panel'],
  ['Показать правое окно с подсказками', 'Show right inspector panel'],
  ['Подсказки', 'Inspector'],

  // Left panel: cloud notice, chat, vision, sampling, RAG, faults, training
  ['Веб-версия без весов (0 МБ)', 'Zero-Weight Web Edition (0 MB)'],
  ['Локальный .gguf в браузере (WASM)', 'Local .gguf in Browser (WASM)'],
  ['Сначала укажите вашу ОС и VRAM, чтобы не скачать неподходящую модель. Откройте ', 'First set your OS & VRAM so you don\'t download an incompatible model. Open '],
  [' (≤ 3.6 ГБ) или подключите Ollama / Local Bridge.', ' (≤ 3.6 GB) or connect Ollama / Local Bridge.'],
  ['Токены и ответы реальные (строго с вашего ПК). Внутренние слои Attention/MoE аппроксимируются; для честных тензоров и Rust подключите Local Bridge.', 'Tokens & replies are real (100% on your PC). Inner Attention/MoE layers are approximated; connect Local Bridge for exact tensors & Rust.'],
  ['📦 Софт', '📦 Add-ons'],
  ['🤖 Агенту', '🤖 AI Agent'],
  ['Чат (синхронно с 3D)', 'Chat (synced with 3D)'],
  ['Включить или отключить передачу прошлых реплик в KV-Cache (проверка эффекта амнезии)', 'Toggle forwarding prior turns to KV-Cache (test amnesia effect)'],
  ['Остановить генерацию', 'Stop generation'],
  ['■ Стоп', '■ Stop'],
  ['Прикреплённое изображение', 'Attached image'],
  ['Анализ ViT-патчей...', 'Analyzing ViT patches...'],
  ['Изображение прикреплено', 'Image attached'],
  ['Текстовая модель · переключитесь на Qwen4 GGUF для анализа пикселей', 'Text-only model · switch to a Vision (mmproj) model to inspect pixels'],
  ['Убрать изображение', 'Remove image'],
  ['Прикрепить изображение для анализа в 3D (также работает Drag&Drop и Cmd+V)', 'Attach an image for 3D analysis (Drag&Drop and Ctrl/Cmd+V supported)'],
  ['Спросите про изображение (Enter — отправить)...', 'Ask about the image (Enter to send)...'],
  ['Запрос, фото (Cmd+V) или код (Enter — отправить)...', 'Prompt, image (Cmd+V), or code (Enter to send)...'],
  ['Вы (живой ввод BPE)', 'You (live BPE input)'],
  ['Опишите программу на ', 'Describe a program in '],
  [' — код автоматически откроется и запустится в изолированной песочнице справа.', ' — code streams straight into the editor and auto-runs in the sandbox on the right.'],
  ['Напишите запрос или перетащите сюда картинку (', 'Type a prompt or drop an image here ('],
  ['/ 🖼) — в 3D появится разбор на ViT-патчи, проектор и стек', '/ 🖼) — 3D shows ViT patch grid, projector, and'],
  [') — в 3D появится разбор на ViT-патчи, проектор и стек ', ') — 3D shows ViT patch grid, projector, and '],
  ['Параметры выборки', 'Sampling Controls'],
  ['Факты 0.05', 'Facts 0.05'],
  ['Баланс 0.75', 'Balanced 0.75'],
  ['Креатив 1.3', 'Creative 1.3'],
  ['Макс. токенов', 'Max Tokens'],
  ['↻ Перегенерировать ответ с новыми настройками', '↻ Regenerate reply with new settings'],
  ['Ползунки сразу меняют 3D-вершину · удержание = подсказка', 'Sliders update 3D spires live · hover/hold for hints'],
  ['System Prompt и RAG', 'System Prompt & RAG'],
  ['Внешний документ RAG', 'External RAG Document'],
  ['★ Тест-факт', '★ Sample Fact'],
  ['Вставьте факт или документ — справа в 3D появится колонна RAG с лучами заземления...', 'Paste a fact or snippet — a 3D RAG column with grounding beams appears on the right...'],
  ['На планете Кеплер-99 столицей является город Кристаллис, а местные сутки длятся ровно 47 часов. Главный источник энергии там — поющие кварцевые кристаллы.', 'On planet Kepler-99, the capital city is Crystallis and a local day lasts exactly 47 hours. Its primary energy source is singing quartz crystals.'],
  ['Какая столица на планете Кеплер-99 и сколько там длятся сутки?', 'What is the capital of planet Kepler-99 and how long is a day there?'],
  ['Режимы сбоев и галлюцинаций', 'Fault & Hallucination Modes'],
  ['Интенсивность', 'Intensity'],
  ['Точка сбоя', 'Target Layer'],
  ['Причина поломки', 'Root Cause'],
  ['Модель пишет строго на ', 'Model writes strictly in '],
  [', сама прогоняет код/тесты и исправляет ошибки', ', auto-runs code/tests, and fixes errors'],
  [' · превью: SVG / HTML / PPM', ' · preview: SVG / HTML / PPM'],
  ['Передавать открытый файл в контекст LLM', 'Include active editor file in LLM context'],

  // Code Studio quick prompt chips
  ['Фрактал Мандельброта', 'Mandelbrot Fractal'],
  ['3D-поверхность', '3D Surface Plot'],
  ['Сортировка + тесты', 'Quicksort + Tests'],
  ['Солнечная система 3D', '3D Solar System'],
  ['Галактика частиц', 'Particle Galaxy'],
  ['Canvas физика', 'Canvas Physics'],
  ['Дейкстра + assert', 'Dijkstra + Assert'],
  ['SVG-график (Node)', 'SVG Chart (Node)'],
  ['Rust SVG-фрактал', 'Rust SVG Fractal'],
  ['Rust → HTML превью', 'Rust → HTML Preview'],

  // Open Training panel
  ['⚠️ Требуется DK NEURO Local Bridge', '⚠️ Requires DK NEURO Local Bridge'],
  ['Живое обучение (PyTorch Forward + Backprop градиенты) не выполняется на Cloudflare. Запустите локальный сервер ', 'Live training (PyTorch Forward + Backprop gradients) does not run on Cloudflare. Start the local server '],
  [' на вашем ПК и подключите его.', ' on your PC and connect it.'],
  ['🔌 Подключить Local Bridge', '🔌 Connect Local Bridge'],
  ['🤖 Инструкция агенту', '🤖 AI Agent Guide'],
  ['Живое обучение (PyTorch)', 'Live Training (PyTorch)'],
  ['С нуля (0 → 300)', 'From Scratch (0 → 300)'],
  ['Дообучить (+120)', 'Continue (+120)'],
  ['+1 Шаг', '+1 Step'],
  ['▶ Продолжить', '▶ Resume'],
  ['⏸ Пауза', '⏸ Pause'],
  ['Эталон', 'Baseline'],
  ['Темп', 'Pace'],
  ['Эволюция ответов по эпохам', 'Probe Answer Evolution'],
  ['Нажмите «С нуля», чтобы увидеть, как обратные потоки градиентов собирают смысл из случайного шума.', 'Click "From Scratch" to watch backward gradient pulses assemble meaning out of random noise.'],
  ['Батч и градиенты Backprop ‖∇W‖', 'Batch & Backprop Gradients ‖∇W‖'],

  // Chat cards & roles
  ['🛠 Авто-тест / Песочница', '🛠 Auto-Test / Sandbox'],
  ['🔧 Инструмент IDE', '🔧 IDE Tool'],
  ['👁 РЕВЬЮЕР · QA', '👁 REVIEWER · QA'],
  ['⚡ КОДЕР · DK NEURO', '⚡ CODER · DK NEURO'],
  ['👁 Ревьюер формирует итоговый вердикт (APPROVE / REVISE)...', '👁 Reviewer drafting final verdict (APPROVE / REVISE)...'],
  ['Выполняет инструмент IDE (чтение / поиск / инспекция превью)...', 'Running IDE tool (read / search / preview inspect)...'],
  ['Готовит точечную правку', 'Preparing targeted edit'],
  ['Пишет в редакторе', 'Streaming to editor'],
  ['текущий файл', 'current file'],
  ['новая вкладка...', 'new tab...'],
  ['Скриншот превью для Vision', 'Preview screenshot for Vision'],
  ['Скриншот превью', 'Preview screenshot'],
  ['✓ APPROVE · Принято Ревьюером', '✓ APPROVE · Accepted by Reviewer'],
  ['⚠ REVISE · Передано Кодеру на доработку', '⚠ REVISE · Sent back to Coder'],
  ['▶ Применить правку', '▶ Apply Patch'],
  ['Применить точечную правку в редактор', 'Apply targeted patch to editor'],
  ['▶ Повторить', '▶ Re-apply'],
  ['Применить правку повторно', 'Re-apply patch'],
  ['▶ В песочницу', '▶ Send to Sandbox'],
  ['Открыть и запустить в Кодинг-песочнице', 'Open and run in Code Sandbox'],
  ['точечная правка применена', 'targeted edit applied'],
  ['записано в редактор', 'written to editor'],
  ['Открыть ↗', 'Open ↗'],
  ['⚠ Обрыв по лимиту токенов', '⚠ Truncated at token limit'],
  ['↻ Дописать код', '↻ Continue Code'],
  ['⚠ Код оборвался на лимите токенов — нажмите «↻ Дописать код» в чате', '⚠ Code truncated at token limit — click "↻ Continue Code" in chat'],
  ['✕ Модель не вернула правку или вызов инструмента', '✕ Model returned no edit or tool call'],
  ['👁 Ревьюер изучил код → выносит вердикт...', '👁 Reviewer inspected code → issuing verdict...'],
  ['Скопировано в буфер обмена', 'Copied to clipboard'],
  ['Скопировано', 'Copied'],
  ['Копировать', 'Copy'],
  ['Изображение', 'Image'],
  ['Норма в весах:', 'Healthy baseline:'],
  ['Норма:', 'Healthy:'],

  // Inspector headers & copy
  ['Память диалога и KV-Cache (очищена)', 'Dialogue Memory & KV-Cache (cleared)'],
  ['Память диалога и KV-Cache', 'Dialogue Memory & KV-Cache'],
  ['Память диалога KV-Cache: ВКЛЮЧЕНА', 'KV-Cache Dialogue Memory: ON'],
  ['Память диалога KV-Cache: ОТКЛЮЧЕНА (Амнезия)', 'KV-Cache Dialogue Memory: OFF (Amnesia)'],
  ['Режим амнезии (KV-Память отключена)', 'Amnesia Mode (KV Memory Disabled)'],
  ['Прошлые сообщения не передаются в KV-Cache: модель видит исключительно текущую фразу и не помнит предыдущие реплики.', 'Prior messages are excluded from KV-Cache: the model sees only the current prompt and has no memory of earlier turns.'],
  ['Буфер KV-Cache в памяти GPU', 'KV-Cache Buffer in GPU Memory'],
  ['Прошлые ходы', 'Prior turns'],
  ['Весь контекст', 'Total context'],
  ['Сжатие GQA', 'GQA savings'],
  ['Внимание к прошлым репликам (вспоминание)', 'Attention to prior turns (recall)'],
  ['↳ Фокус на ключах:', '↳ Key recall focus:'],
  ['Первый ход диалога (0 прошлых реплик)', 'First dialogue turn (0 prior turns)'],
  ['После завершения этого ответа его K/V-векторы закрепятся в 3D-стеке слева. Задайте второй вопрос по смыслу — и вы увидите живые лучи вспоминания!', 'Once this reply finishes, its K/V vectors dock into the 3D stack on the left. Ask a follow-up question to see live recall beams!'],
  ['⚡ Предпросмотр фильтров', '⚡ Filter Preview'],
  ['Фильтры выборки', 'Sampling Filters'],
  ['Rep.Pen / Выжило', 'Rep.Pen / Kept'],
  ['Справа в скобках ', 'Right in parentheses '],
  [' — сырой шанс модели до Temperature', ' — raw model probability before Temperature'],
  ['Фазовые углы RoPE', 'RoPE Phase Angles'],
  ['Q RMS (до → после)', 'Q RMS (pre → post)'],
  ['K RMS (до → после)', 'K RMS (pre → post)'],
  ['Экономия KV', 'KV Savings'],
  ['Маскировано (−∞)', 'Masked (−∞)'],
  ['Вентиль SiLU > 0', 'SiLU Gate > 0'],
  ['Сильных нейронов', 'Strong neurons'],
  ['Баланс ‖Δh‖ и Direct Logit Attribution →', '‖Δh‖ Balance & Direct Logit Attribution →'],
  ['↳ Главные факты:', '↳ Top grounded facts:'],
  ['Документ RAG не задан', 'No RAG document set'],
  ['Откройте раздел ', 'Open the '],
  [' слева и нажмите ', ' drawer on the left and click '],
  [', чтобы подать выдуманный факт и увидеть, как колонна RAG заземляет ответ лучами внимания.', ' to inject a sample fact and watch the 3D RAG column ground the answer via attention beams.'],
  ['Физ. → Лог. слои', 'Phys. → Log. layers'],
  ['Веса / Акт. → Выч.', 'Total / Act. → Eff.'],
  ['Гибрид SWA', 'Hybrid SWA'],
  ['Эволюция мысли за 3 прохода по общим весам', 'Latent thought evolution across 3 shared-weight passes'],
  ['Первый проход ядра', 'First core pass'],
  ['Циклическое ядро активно в Inkling-2-Mini', 'Looped Core is active in Inkling-2-Mini'],
  ['Переключите модель на ', 'Switch model to '],
  [' в верхней панели, чтобы увидеть живую 3D-арку циклов ', ' in the top bar to view the live 3D loop arc '],
  [' и реальные замеры ', ' and real '],
  ['Живой тензор', 'Live Tensor'],
  ['L2 Норма', 'L2 Norm'],
  ['Диапазон', 'Range'],
  ['Текущее значение регулятора', 'Current Control Value'],
  ['На что смотреть / Примеры', 'What to Watch / Examples'],
  ['Суть простыми словами', 'Plain-Language Summary'],
  ['Математика и устройство', 'Math & Architecture'],
  ['Трансформация по слоям', 'Layer-by-Layer Transformation'],
  ['Живая BPE-токенизация ввода', 'Live BPE Input Tokenization'],
  ['BPE-Токенизатор и словарь', 'BPE Tokenizer & Vocabulary'],
  ['Токенизация и проход промпта', 'Tokenization & Prompt Prefill'],
  ['Анализ изображения (ViT + mmproj) и prefill', 'Image analysis (ViT + mmproj) & prefill'],
  ['Прогрев промпта в слоях (Prefill)', 'Prompt prefill across layers'],
  ['Обработка промпта в слоях (Prefill)', 'Processing prompt across layers (Prefill)'],
  ['Генерация кода', 'Generating code'],
  ['Генерация', 'Generating'],
  ['Вызов инструмента IDE', 'Calling IDE tool'],
  ['Думает / Кодит', 'Thinking / Coding'],
  ['Внешний документ RAG (Тест-факт загружен)', 'External RAG Document (Sample loaded)'],
  ['Внешний документ RAG (Grounding)', 'External RAG Document (Grounding)'],
  ['Циклическое ядро Inkling-2-Mini (3×12)', 'Looped Core Inkling-2-Mini (3×12)'],

  // Vision inspector
  ['Кадр (выровн.)', 'Frame (aligned)'],
  ['ViT-токены (2×2)', 'ViT tokens (2×2)'],
  ['Сетка патчей', 'Patch grid'],
  ['Плотность краёв', 'Edge density'],
  ['Палитра:', 'Palette:'],
  ['Фокус:', 'Focus:'],
  ['Изображение нарезается на патчи ', 'The image is split into '],
  [', сжимается пространственным объединением ', ' patches, spatially pooled '],
  [' в проекторе ', ' inside the '],
  [' и подаётся в поток внимания рядом с текстовыми токенами.', ' projector, and injected into Self-Attention alongside text tokens.'],
  ['Анализатор изображений (Vision)', 'Image Analyzer (Vision)'],
  ['Прикрепите изображение кнопкой ', 'Attach an image via '],
  [', перетащите файл в чат или нажмите ', ', drag-and-drop into chat, or press '],
  [' — слева в 3D появится пластина кадра, сетка ViT-патчей и поток визуальных токенов в проектор ', ' — a 3D frame plate, ViT patch grid, and visual token stream appear on the left into '],

  // Multi-agent inspector & 3D orbit
  ['Пока нет выполненных шагов — отправьте задачу в «Код · Песочница».', 'No agent steps yet — send a task in "Code · Sandbox".'],
  ['👁 Агент · РЕВЬЮЕР (QA + Vision)', '👁 Agent · REVIEWER (QA + Vision)'],
  ['⚡ Агент · КОДЕР (IDE-разработчик)', '⚡ Agent · CODER (IDE Engineer)'],
  ['Как это устроено на железе', 'How It Runs on Hardware'],
  ['В памяти GPU лежит ', 'GPU memory holds '],
  ['одна общая башня весов', 'one shared weight tower'],
  [' модели, а у каждого агента — ', ', while each agent keeps its own '],
  ['свой системный промпт и изолированный KV-Cache', 'system prompt and isolated KV-Cache'],
  ['. При передаче хода контекстная шина переключает активную капсулу на общую башню.', '. On handoff, the message bus switches the active capsule onto the shared tower.'],
  ['Состояние капсулы', 'Capsule State'],
  ['● ВЛАДЕЕТ GPU', '● OWNS GPU'],
  ['○ ОЖИДАНИЕ', '○ IDLE'],
  ['KV-Cache агента', 'Agent KV-Cache'],
  ['Ходов / Инструм.', 'Turns / Tools'],
  ['📖 Инструмент · Файлы (read_file / search)', '📖 Tool · Files (read_file / search)'],
  ['Позволяет и Кодеру, и Ревьюеру читать любые пронумерованные диапазоны строк и искать функции по всему проекту без обрезки файла.', 'Lets both Coder and Reviewer read exact numbered line ranges and search functions across files without truncation.'],
  ['✦ Инструмент · Редактор (edit_file / create_file)', '✦ Tool · Editor (edit_file / create_file)'],
  ['Открывает новые вкладки с потоковой записью кода и вносит точечные правки прямо в файл по SEARCH/REPLACE или номерам строк.', 'Opens new tabs with live code streaming and applies targeted edits via SEARCH/REPLACE or exact line numbers.'],
  ['▶ Инструмент · Песочница (run_and_inspect)', '▶ Tool · Sandbox (run_and_inspect)'],
  ['Изолированное исполнение (macOS Seatbelt для Python/Node/Rust + rustc --test и iframe для HTML/Three.js) с замером DOM/Canvas, FPS и ошибок.', 'Isolated execution (macOS Seatbelt for Python/Node/Rust + rustc --test, sandboxed iframe for HTML/Three.js) with DOM/Canvas, FPS, and error probes.'],
  ['👁 Инструмент · Vision Превью (mmproj)', '👁 Tool · Vision Preview (mmproj)'],
  ['Снимает реальный скриншот 2D Canvas, Three.js WebGL, matplotlib или Rust SVG/PNG и подаёт его в ViT-энкодер модели (VisionStage3D) для визуального аудита.', 'Captures a real screenshot of 2D Canvas, Three.js WebGL, matplotlib, or Rust SVG/PNG and feeds it into the ViT encoder (VisionStage3D) for visual QA.'],
  ['АГЕНТ · ОЖИДАНИЕ', 'AGENT · IDLE'],
  ['ПЛАН / МЫШЛЕНИЕ', 'PLAN / THINKING'],
  ['ГЕНЕРАЦИЯ КОДА', 'CODING'],
  ['ВЫЗОВ ИНСТРУМЕНТА', 'TOOL CALL'],
  ['ВЫПОЛНЕНИЕ В СРЕДЕ', 'EXECUTING'],
  ['НАБЛЮДЕНИЕ → KV', 'OBSERVING → KV'],
  ['РЕВЬЮ + VISION', 'REVIEW + VISION'],
  ['ДОРАБОТКА (REVISE)', 'REVISE'],
  ['ОДОБРЕНО (APPROVE)', 'APPROVED'],
  ['ОЖИДАНИЕ', 'IDLE'],
  ['Ожидание · KV 0 ток.', 'Idle · KV 0 tok'],
  ['KV пуст', 'KV empty'],
  ['Готов к задаче', 'Ready for task'],
  ['Ожидает код на ревью', 'Waiting for code review'],
  ['Агент · Кодер (изолированный KV-Cache)', 'Agent · Coder (isolated KV-Cache)'],
  ['Агент · Ревьюер (QA + Vision)', 'Agent · Reviewer (QA + Vision)'],
  ['Инструмент агента ·', 'Agent Tool ·'],
  ['⚡ КОДЕР', '⚡ CODER'],
  ['👁 РЕВЬЮЕР', '👁 REVIEWER'],
  ['📖 Файлы', '📖 Files'],
  ['✦ Редактор', '✦ Editor'],
  ['▶ Песочница', '▶ Sandbox'],
  ['скриншот превью', 'preview screenshot'],
  ['Передача контекста →', 'Context handoff →'],
  ['✓ Одобрено (APPROVE)', '✓ Approved (APPROVE)'],
  ['АГЕНТЫ', 'AGENTS'],
  ['Кликните по любому шагу агента выше или по 3D-капсуле Кодера / Ревьюера / Инструмента для инспекции.', 'Click any agent step above or any 3D capsule (Coder / Reviewer / Tool) to inspect.'],

  // 3D Scene (NeuroScene.ts)
  ['LLM · 3D-поток', 'LLM · 3D Stream'],
  ['⚡ Проход контекста по 48 слоям (128 экспертов)...', '⚡ Passing context through 48 layers (128 experts)...'],
  ['⚡ СИНТЕЗ ОТВЕТА DK NEURO (LIVE GPU)...', '⚡ SYNTHESIZING DK NEURO REPLY (LIVE GPU)...'],
  ['⚡ Ответ DK NEURO (поломка)', '⚡ DK NEURO Reply (fault active)'],
  ['Ответ DK NEURO', 'DK NEURO Reply'],
  ['Введите запрос — диалог сохраняется в 3D-памяти KV-Cache...', 'Enter a prompt — dialogue persists in 3D KV-Cache memory...'],
  ['Остаточный поток (Residual Stream)', 'Residual Stream'],
  ['LM Head · Проекция в словарь', 'LM Head · Vocabulary Projection'],
  ['ПАМЯТЬ ОТКЛЮЧЕНА (АМНЕЗИЯ)', 'MEMORY DISABLED (AMNESIA)'],
  ['K/V буфер готов', 'K/V buffer ready'],
  ['RAG ДОКУМЕНТ · ГОТОВ', 'RAG DOCUMENT · READY'],
  ['Заземление контекста', 'Context grounding'],
  ['RoPE · Вращающиеся позиционные эмбеддинги', 'RoPE · Rotary Position Embeddings'],
  ['<|im_start|> якорь', '<|im_start|> sink'],
  ['якорь', 'sink'],
  ['Плоскость отсечения (Top-P / Min-P / Rep.Penalty)', 'Cutoff Plane (Top-P / Min-P / Rep.Penalty)'],
  ['Отсечение', 'Cutoff'],
  ['⚡ ПРЕДПРОСМОТР ·', '⚡ PREVIEW ·'],
  ['Топ-8 кандидатов и фильтры выборки', 'Top-8 Candidates & Sampling Filters'],
  ['□ до T (сырой шанс)', '□ pre-T (raw prob)'],
  ['■ после T и фильтров', '■ post-T & filters'],
  ['#1 лидер', '#1 top'],
  ['до T:', 'pre-T:'],
  ['Общие веса L7–L18 (48 логич.)', 'Shared weights L7–L18 (48 logical)'],
  ['Q · запрос', 'Q · query'],

  // Bottom timeline & Logit Lens
  ['Введите первый вопрос в 3D-поле PROMPT > — слова сразу превратятся в токены, а диалог начнёт формировать 3D-память KV-Cache.', 'Enter your first prompt in the 3D PROMPT > bar — words split into tokens and begin filling 3D KV-Cache memory.'],
  ['Уровень \\ Токен', 'Layer \\ Token'],
  ['Кликните для перехода к любому этапу от холодного входа к горячему выходу', 'Click to jump to any stage from cold input to hot output'],
  ['Предыдущий токен', 'Previous token'],
  ['Этап назад', 'Previous stage'],
  ['▶ Поток', '▶ Play'],
  ['Этап вперёд', 'Next stage'],
  ['Следующий токен', 'Next token'],
  ['Перейти к токену с максимальной борьбой между столбцами #1..#8', 'Jump to the token with the tightest battle among ranks #1..#8'],
  ['⚡ Спорный шаг', '⚡ Disputed Step'],
  ['Подробная замедленная физика внутри каждого слоя', 'Detailed slow-motion physics inside each layer'],

  // CodeStudioPanel.ts
  ['Нажмите «▶ Запустить» (Cmd+Enter) для запуска программы в песочнице.', 'Click "▶ Run" (Cmd+Enter) to execute the program in the sandbox.'],
  ['Нажмите «▶ Запустить» для рендера HTML / Three.js сцены.', 'Click "▶ Run" to render the HTML / Three.js scene.'],
  ['● Выполняется...', '● Running...'],
  ['Seatbelt ON · без сети', 'Seatbelt ON · offline'],
  ['Удалить файл', 'Delete file'],
  ['ПРЕВЬЮ И АРТЕФАКТЫ ·', 'PREVIEW & ARTIFACTS ·'],
  ['plt.show() автоматически сохранит график сюда', 'plt.show() automatically saves plots here'],
  ['Rust рисует прямо в это превью: сохраняйте графику в ', 'Rust renders straight into this preview: write graphics to '],
  [', интерактивный Canvas/3D в ', ', interactive Canvas/3D to '],
  [' или растр в ', ' or raster to '],
  [' (авто-PNG). Юнит-тесты ', ' (auto-PNG). Unit tests '],
  [' прогоняются автоматически.', ' run automatically.'],
  ['Node.js может сохранять графику в ', 'Node.js can save visuals to '],
  [' или ', ' or '],
  [' — она сразу появится здесь.', ' — they appear here automatically.'],
  ['Здесь появятся графики ', 'Plots from '],
  [', изображения или HTML-вывод программы.', ', images, or HTML output will appear here.'],
  ['Мульти-агентный режим: после Кодера подключается агент-Ревьюер со своим изолированным KV-Cache и Vision-проверкой превью', 'Multi-agent mode: after Coder runs, Reviewer joins with an isolated KV-Cache and Vision preview audit'],
  ['● Кодер+Ревьюер', '● Coder+Reviewer'],
  ['○ Соло: Кодер', '○ Solo: Coder'],
  ['Открыть живое 3D-окно орбиты агентов и башни слоёв прямо над редактором', 'Open live 3D agent orbit & weight tower above the editor'],
  ['◈ 3D-Агент: ВКЛ', '◈ 3D-Agent: ON'],
  ['◈ 3D-Агент', '◈ 3D-Agent'],
  ['Автоматически запускать тесты после ответа модели и отдавать ошибки модели на самоисправление (до 3 попыток)', 'Auto-run tests after model replies and feed errors back for self-repair (up to 3 retries)'],
  ['● Авто-тест', '● Auto-Test'],
  ['○ Авто-тест', '○ Auto-Test'],
  ['Отправить код и ошибку активной модели для исправления', 'Send code & error to active model for fixing'],
  ['✦ Исправить в LLM', '✦ Fix with LLM'],
  ['Откатить последнюю правку файла', 'Undo last file edit'],
  ['↶ Откатить', '↶ Undo'],
  ['Запустить (Cmd+Enter)', 'Run (Cmd+Enter)'],
  ['▶ Запустить', '▶ Run'],
  ['Сбросить на шаблон текущего языка', 'Reset to current language starter template'],
  ['Шаблон', 'Template'],
  ['Создать новый файл', 'Create new file'],
  ['ТЕРМИНАЛ / STDOUT', 'TERMINAL / STDOUT'],
  ['Инициализация изолированной песочницы...', 'Initializing isolated sandbox...'],
  ['Песочница готова (сессия ', 'Sandbox ready (session '],
  ['macOS Seatbelt ON · без сети', 'macOS Seatbelt ON · offline'],
  ['локальный процесс', 'local process'],
  ['Three.js offline + DOM/Canvas инспекция', 'Three.js offline + DOM/Canvas inspection'],
  ['Предупреждение инспектора превью: найден <canvas> с нулевым размером (width=0 или height=0)!', 'Preview inspector warning: detected <canvas> with zero dimensions (width=0 or height=0)!'],
  ['⚠ Не удалось точно сопоставить фрагмент правки', '⚠ Could not match exact edit hunk'],
  [' — код не изменён', ' — code unchanged'],
  ['⚠ Патч не применён: фрагмент SEARCH не совпал с текущим файлом ', '⚠ Patch not applied: SEARCH block did not match current file '],
  ['Песочница не инициализирована', 'Sandbox not initialized'],
  ['Программа завершилась с ошибкой.', 'Program exited with an error.'],
  ['Ошибка запуска песочницы:', 'Sandbox startup error:'],
  ['Ошибка выполнения:', 'Execution error:'],
  ['Превышен таймаут браузерного JS Worker (5 с).', 'Browser JS Worker timed out (5s).'],

  // ConnectModal.ts
  ['💻 Система и VRAM', '💻 System & VRAM'],
  ['Настроить', 'Setup'],
  ['📂 .gguf в браузере', '📂 Browser .gguf'],
  ['⚡ Локальный GPU', '⚡ Local GPU'],
  ['📦 Дополнения', '📦 Add-ons'],
  ['🤖 Для AI-агента', '🤖 AI Agent'],
  ['⚠️ Предупреждение о размере и совместимости весов', '⚠️ Download Size & Compatibility Warning'],
  ['Отмена (подобрать легче)', 'Cancel (pick lighter)'],
  ['Всё равно открыть Hugging Face ↗', 'Open Hugging Face anyway ↗'],
  ['Всё равно скопировать команду', 'Copy command anyway'],
  ['Подключение локальных весов и проверка системы', 'Connect Local Weights & System Check'],
  ['🔌 DK NEURO · Подключение локальных весов', '🔌 DK NEURO · Connect Local Weights'],
  ['Веб-версия на ', 'The web app at '],
  [' работает ', ' runs with '],
  ['без весов на сервере', 'zero model weights on the server'],
  ['. Ваши модели остаются строго на вашем диске.', '. Your weights stay strictly on your local disk.'],
  ['🎬 В демо (0 МБ)', '🎬 Demo Mode (0 MB)'],
  ['Закрыть (Esc)', 'Close (Esc)'],
  ['Профиль:', 'Profile:'],
  ['диск ≈', 'disk ≈'],
  ['⚡ Агенты', '⚡ Agents'],
  ['(мало!)', '(low!)'],
  ['Диск ≥', 'Disk ≥'],
  ['Память ≈', 'Memory ≈'],
  ['Скопировать команду ollama pull', 'Copy ollama pull command'],
  ['Открыть страницу .gguf на Hugging Face', 'Open .gguf page on Hugging Face'],
  ['🔍 Сначала уточните вашу систему и объём видеопамяти (VRAM / Unified RAM)', '🔍 First confirm your system & GPU memory (VRAM / Unified RAM)'],
  ['Браузеры из соображений приватности скрывают точный объём RAM и VRAM (например, Chrome всегда сообщает ≤ 8 ГБ). Укажите реальные параметры вашего ПК, чтобы ', 'For privacy, browsers hide exact RAM and VRAM (e.g., Chrome caps reports at ≤ 8 GB). Enter your real specs so you '],
  ['не скачать десятки гигабайт модели, которая не запустится', 'don\'t download tens of gigabytes of weights that won\'t run'],
  ['Авто-детектор:', 'Auto-detected:'],
  ['(лимит API)', '(API cap)'],
  ['Операционная система', 'Operating System'],
  ['Тип системы / GPU', 'System Type / GPU'],
  ['Только CPU (без дискретной GPU)', 'CPU only (no discrete GPU)'],
  ['Unified RAM Mac (ГБ)', 'Mac Unified RAM (GB)'],
  ['Видеопамять GPU · VRAM (ГБ)', 'GPU Memory · VRAM (GB)'],
  ['Оперативная память · RAM (ГБ)', 'System Memory · RAM (GB)'],
  ['Свободно на диске (ГБ)', 'Free Disk Space (GB)'],
  ['📂 Лучшая прямо в браузере (без установки)', '📂 Best Directly in Browser (zero install)'],
  ['Открыть .gguf вкладку →', 'Open .gguf tab →'],
  ['⚡ Оптимальная для вашего ПК (через Ollama / Local Bridge)', '⚡ Best for Your PC (via Ollama / Local Bridge)'],
  ['Подключить GPU-мост →', 'Connect GPU Bridge →'],
  ['Настроить через AI-агента 🤖', 'Setup via AI Agent 🤖'],
  ['Матрица совместимости и точный размер скачиваемых весов', 'Compatibility Matrix & Exact Download Sizes'],
  ['Учтён запас под KV-Cache, mmproj (Vision) и ОС', 'Includes headroom for KV-Cache, mmproj (Vision), and OS'],
  ['Скачать / Память', 'Download / Memory'],
  ['В браузере (WASM)', 'In Browser (WASM)'],
  ['На вашем ПК (GPU/CPU)', 'On Your PC (GPU/CPU)'],
  ['Действия', 'Actions'],
  ['⚠️ Честные ограничения запуска .gguf прямо в браузере (WASM)', '⚠️ Honest Limits of Running .gguf Directly in Browser (WASM)'],
  ['Лимит размера файла:', 'File size limit:'],
  [' комфортно до ', ' comfortable up to '],
  [', максимум ', ', max '],
  [' (0.5B–3B Q4). Модели 7B / 14B / 35B уронят вкладку по ', ' (0.5B–3B Q4). Models 7B / 14B / 35B will crash the tab with '],
  [' — их нужно запускать через вкладку ', ' — run those via the '],
  ['Приватность:', 'Privacy:'],
  [' файл читается локально кусками (', ' file is read locally in chunks ('],
  [') движком ', ') by the '],
  [' WebAssembly и ', ' WebAssembly engine and '],
  ['никогда не отправляется на сервер', 'never uploaded to any server'],
  ['. При первой загрузке скачается только WASM-ядро (~10 МБ, кэшируется).', '. On first launch only the WASM engine (~10 MB, cached) is fetched.'],
  ['Скорость и 3D-телеметрия:', 'Speed & 3D telemetry:'],
  [' инференс идёт на CPU в браузере (', ' inference runs on CPU in-browser ('],
  ['1 поток — SharedArrayBuffer недоступен', '1 thread — SharedArrayBuffer unavailable'],
  [') — в 5–15× медленнее нативного GPU. Токены и ', ') — 5–15× slower than native GPU. Tokens and '],
  [' логиты реальные, внутренние слои Attention/MoE аппроксимируются.', ' logits are real; inner Attention/MoE activations are approximated.'],
  ['Перезагрузка страницы:', 'Page reload:'],
  [' браузер не разрешает сайтам хранить постоянный доступ к файлам на диске — после ', ' browsers restrict persistent local disk handles — after '],
  [' нужно выбрать ', ' simply re-select your '],
  [' заново.', ' file.'],
  ['● Активна браузерная модель:', '● Active browser model:'],
  ['⏏ Выгрузить из RAM', '⏏ Unload from RAM'],
  ['Перетащите локальный ', 'Drag & drop a local '],
  [' сюда или нажмите для выбора', ' here or click to browse'],
  ['Поддерживаются одиночные и split-файлы ', 'Supports single and split '],
  [' (до ~', ' files (up to ~'],
  ['), а также опциональный ', '), plus optional '],
  ['Выбрать .gguf с диска...', 'Choose .gguf from disk...'],
  ['Я понимаю высокий риск зависания/падения вкладки (OOM) и всё равно хочу попробовать', 'I understand the high risk of tab freeze/OOM crash and want to try anyway'],
  ['Контекст (KV-Cache):', 'Context (KV-Cache):'],
  ['2048 (минимум RAM)', '2048 (minimum RAM)'],
  ['4096 (рекомендуемо)', '4096 (recommended)'],
  ['8192 (больше RAM)', '8192 (more RAM)'],
  ['Экспериментальное ускорение через WebGPU в wllama v4', 'Experimental WebGPU acceleration in wllama v4'],
  ['WebGPU (эксп., недоступен)', 'WebGPU (exp., unavailable)'],
  ['WebGPU (эксп.)', 'WebGPU (exp.)'],
  ['⏳ Загрузка в память...', '⏳ Loading into memory...'],
  ['▶ Запустить модель в браузере', '▶ Launch Model in Browser'],
  ['Где взять лёгкий .gguf для браузера (проверенные модели ≤ 2 ГБ)', 'Where to get a lightweight .gguf for browser (verified ≤ 2 GB)'],
  ['⚡ Рекомендуемо для моделей 7B–70B+, Vision и высокой скорости (Metal / CUDA / ROCm)', '⚡ Recommended for 7B–70B+ models, Vision & full GPU speed (Metal / CUDA / ROCm)'],
  ['Сайт на ', 'The site at '],
  [' подключается напрямую из вашего браузера к локальному порту ', ' connects straight from your browser to local port '],
  [' на этом же компьютере. ', ' on this same computer. '],
  ['Веса, код и промпты не покидают ваш ПК.', 'Weights, code & prompts never leave your PC.'],
  ['Быстрый старт', 'Quick Start'],
  ['Идеально, если у вас уже стоит Ollama, LM Studio или ', 'Ideal if you already run Ollama, LM Studio, or '],
  ['. Поддерживает 3D-токены, стриминг кода, «Кодер + Ревьюер», Vision (для VL-моделей) и HTML/Three.js + JS песочницу.', '. Supports 3D tokens, live code streaming, Coder + Reviewer, Vision (for VL models), and HTML/Three.js + JS sandbox.'],
  ['URL сервера (', 'Server URL ('],
  ['Самый простой способ запускать 7B–35B модели на GPU/Mac', 'Easiest way to run 7B–35B models on GPU/Mac'],
  ['Графический клиент с загрузчиком GGUF/MLX', 'Desktop GUI client with GGUF/MLX downloader'],
  ['Нативный сервер из llama.cpp (поддержка logprobs и mmproj)', 'Native llama.cpp server (logprobs & mmproj support)'],
  ['Свой OpenAI API', 'Custom OpenAI API'],
  ['vLLM, MLX-server, OpenRouter или любой /v1/chat/completions', 'vLLM, MLX-server, OpenRouter, or any /v1/chat/completions'],
  ['В LM Studio: Developer → Local Server → включите «Enable CORS» → Start Server', 'In LM Studio: Developer → Local Server → toggle "Enable CORS" → Start Server'],
  ['Убедитесь, что сервер разрешает CORS с https://dkneuro.agentsboard.net', 'Ensure the server allows CORS from https://dkneuro.agentsboard.net'],
  ['API Key (опционально, хранится только в localStorage браузера)', 'API Key (optional, stored only in browser localStorage)'],
  ['⏳ Поиск...', '⏳ Scanning...'],
  ['🔍 Проверить и найти модели', '🔍 Probe & List Models'],
  ['Имя модели', 'Model Name'],
  ['например: qwen2.5-coder:7b', 'e.g. qwen2.5-coder:7b'],
  ['Модель мультимодальная (принимает изображения / скриншоты превью)', 'Multimodal model (accepts images / preview screenshots)'],
  ['⚠ Для доступа с HTTPS разрешите CORS:', '⚠ For HTTPS access, enable CORS:'],
  ['Команда запуска:', 'Launch command:'],
  ['Полный Python/FastAPI бэкенд ', 'Full Python/FastAPI backend for '],
  [' на вашем ПК:', ' on your PC:'],
  ['✓ Честные матрицы Attention, MoE Router, SwiGLU и ', '✓ Exact Attention matrices, MoE Router, SwiGLU & '],
  [' (реальное вмешательство в тензоры)', ' (real tensor interventions)'],
  [' (живой PyTorch Forward + Backprop)', ' (live PyTorch Forward + Backprop)'],
  ['✓ Нативная песочница: ', '✓ Native sandbox: '],
  ['✓ Менеджер загрузок Hugging Face + Vision ', '✓ Hugging Face download manager + Vision '],
  ['Адрес локального моста (FastAPI)', 'Local Bridge URL (FastAPI)'],
  ['Запуск (поддержка CORS + Private Network Access уже встроена):', 'Launch (CORS + Private Network Access built in):'],
  ['⏳ Проверка...', '⏳ Probing...'],
  ['Как установить →', 'How to install →'],

  // Add-ons tab
  ['Проверка ПК · 0 МБ', 'PC Check · 0 MB'],
  ['Диагностика VRAM, RAM и свободного места на диске', 'Diagnose VRAM, RAM & free disk space'],
  ['Запустите перед скачиванием любых весов, чтобы убедиться в реальном объёме памяти.', 'Run before downloading any weights to verify real available memory.'],
  ['Рекомендуемо · ~150 МБ', 'Recommended · ~150 MB'],
  ['Ollama — локальный движок для 1B–70B моделей', 'Ollama — local engine for 1B–70B models'],
  ['Автоматически использует Metal (Mac), CUDA (NVIDIA) или ROCm (AMD). После установки обязательно разрешите CORS для dkneuro.agentsboard.net.', 'Automatically uses Metal (Mac), CUDA (NVIDIA), or ROCm (AMD). Be sure to enable CORS for dkneuro.agentsboard.net after installing.'],
  ['Альтернатива GUI · ~400 МБ', 'GUI Alternative · ~400 MB'],
  ['LM Studio — удобное приложение для .gguf / MLX', 'LM Studio — friendly desktop app for .gguf / MLX'],
  ['Встроенный поиск по Hugging Face с индикатором совместимости VRAM. Включите Developer → Local Server → Enable CORS.', 'Built-in Hugging Face search with VRAM fit indicator. Enable Developer → Local Server → Enable CORS.'],
  ['Продвинутый · ~50 МБ', 'Advanced · ~50 MB'],
  ['llama.cpp (llama-server) — с поддержкой logprobs и Vision mmproj', 'llama.cpp (llama-server) — with logprobs & Vision mmproj'],
  ['Отдаёт реальные вероятности top-k кандидатов прямо на 3D-вершину LM Head.', 'Streams real top-k candidate probabilities directly onto the 3D LM Head spires.'],
  ['Для Local Bridge · ~2.5 ГБ', 'For Local Bridge · ~2.5 GB'],
  ['Нужны только для полного сервера DK NEURO (честные активации, PyTorch Backprop, Fault Lab, matplotlib-песочница).', 'Required only for the full DK NEURO server (exact activations, PyTorch Backprop, Fault Lab, matplotlib sandbox).'],
  ['Опционально · ~600 МБ', 'Optional · ~600 MB'],
  ['Rust (rustup / rustc) — для компиляции Rust в песочнице', 'Rust (rustup / rustc) — for compiling Rust in sandbox'],
  ['Нужен, если хотите, чтобы Кодер+Ревьюер компилировали нативный Rust (-O + #[test]) и строили SVG/PPM/HTML превью.', 'Needed if you want Coder+Reviewer to compile native Rust (-O + #[test]) and render SVG/PPM/HTML previews.'],
  ['Опционально · ~80 МБ', 'Optional · ~80 MB'],
  ['Node.js 22 LTS — для полной Node-песочницы (fs / node:*)', 'Node.js 22 LTS — for full Node sandbox (fs / node:*)'],
  ['Базовый JavaScript + assert уже работает прямо в браузерном Worker без установки.', 'Core JavaScript + assert already runs inside the in-browser Worker with zero install.'],
  ['Команды автоматически адаптированы под ваш профиль. Изменить ОС или тип GPU можно на вкладке ', 'Commands are tailored to your profile. Change OS or GPU on the '],
  ['. Хотите, чтобы это установил ваш AI-агент? Перейдите в ', ' tab. Want your AI agent to install these? Open '],
  ['✓ Доступен', '✓ Available'],
  ['✓ Встроен (1.8 МБ)', '✓ Bundled (1.8 MB)'],
  ['✓ Встроен (10 МБ)', '✓ Bundled (10 MB)'],
  ['⚠ 1 поток', '⚠ 1 thread'],
  ['1 поток', '1 thread'],
  ['Сайт ↗', 'Website ↗'],

  // AI Agent tab
  ['🤖 Инструкция для вашего AI-агента (Claude, ChatGPT, Antigravity, Cursor, Codex)', '🤖 Guide for Your AI Agent (Claude, ChatGPT, Antigravity, Cursor, Codex)'],
  ['Скопируйте готовый промпт ниже и отправьте своему агенту — в него уже подставлены ваша ОС, GPU, VRAM, рекомендуемая модель и ', 'Copy the prompt below and paste it into your agent — it includes your OS, GPU, VRAM, recommended model, and a '],
  ['строгий запрет скачивать веса без проверки памяти и вашего подтверждения размера', 'strict rule never to download weights without checking memory and your explicit size confirmation'],
  ['Прямая ссылка на полную спецификацию (REST API + XML-инструменты + таблица VRAM):', 'Direct URL to full specification (REST API + XML tools + VRAM matrix):'],
  ['📋 Копировать URL', '📋 Copy URL'],
  ['↗ Открыть .md', '↗ Open .md'],
  ['⚡ Установить Ollama + модель под мой ПК', '⚡ Install Ollama + model for my PC'],
  ['🔌 Поднять полный DK NEURO Local Bridge', '🔌 Launch full DK NEURO Local Bridge'],
  ['🛠 Работать через API и XML-инструменты', '🛠 Work via API & XML tools'],
  ['Совет: измените VRAM/ОС на вкладке «💻 Система и VRAM» — промпт обновится автоматически.', 'Tip: update VRAM/OS on "💻 System & VRAM" — the prompt refreshes automatically.'],
  ['📋 Скопировать промпт для агента', '📋 Copy Agent Prompt'],
  ['Промпт для AI-агента скопирован!', 'AI-agent prompt copied!'],

  // Curated model descriptions & badges (hardwareAdvisor.ts)
  ['Ультралёгкий тест для мгновенного запуска прямо во вкладке браузера (EN, базовый диалог).', 'Ultra-light test model for instant launch inside a browser tab (EN, basic chat).'],
  ['Слабо знает русский язык и не подходит для сложного кодинга — идеальна для проверки 3D-токенов.', 'Limited multilingual & coding depth — ideal for testing live 3D token flows.'],
  ['Самая компактная модель с базовой поддержкой русского и английского для браузерного WASM.', 'Smallest model with solid multilingual (EN/RU) support for browser WASM.'],
  ['Быстрая 1B-модель для браузера и слабых ноутбуков (от 4 ГБ RAM).', 'Fast 1B model for browsers and lightweight laptops (4+ GB RAM).'],
  ['Лучший выбор для запуска .gguf прямо в браузере с поддержкой RU/EN и простых скриптов.', 'Best choice for running .gguf inside a browser with EN/RU chat & simple scripts.'],
  ['Уверенный русский язык и логика. Верхняя комфортная граница для браузерного WASM (~2 ГБ).', 'Strong reasoning & multilingual chat. Upper comfort zone for browser WASM (~2 GB).'],
  ['В браузере загрузка займёт 10–30 с и потребует ~3.5 ГБ свободной RAM; для скорости лучше Ollama.', 'In browser takes 10–30s to load & ~3.5 GB free RAM; use Ollama for higher speed.'],
  ['Оптимум для ноутбуков и GPU с 8+ ГБ VRAM. Умеет HTML/Three.js, Python и точечные правки.', 'Sweet spot for laptops & 8+ GB VRAM GPUs. Handles HTML/Three.js, Python & targeted edits.'],
  ['Слишком велика для вкладки браузера (WASM) — запускайте через Ollama, LM Studio или Local Bridge.', 'Too large for a browser tab (WASM) — run via Ollama, LM Studio, or Local Bridge.'],
  ['Компактная мультимодальная модель: «видит» картинки и скриншоты превью в 3D Vision Stage.', 'Compact multimodal model: sees images & preview screenshots in 3D Vision Stage.'],
  ['Для Vision требуется файл mmproj (+1.35 ГБ к скачиванию). Только через локальный GPU-мост.', 'Requires mmproj projector file (+1.35 GB download). Local GPU bridge only.'],
  ['Сильный агент-кодер и ревьюер для RTX 4060 Ti 16GB / 4080 / 3090 / Mac 24–32 ГБ.', 'Strong Coder & Reviewer agent for RTX 4060 Ti 16GB / 4080 / 3090 / Mac 24–32 GB.'],
  ['Быстрая MoE-модель: 128 экспертов, активны лишь 3.3B параметров на токен. Отлично для «Кодер + Ревьюер».', 'Fast MoE model: 128 experts, only 3.3B active params/token. Great for Coder + Reviewer.'],
  ['Крупная загрузка (18.6 ГБ). На GPU < 24 ГБ или Mac < 32 ГБ не поместится полностью в VRAM.', 'Large download (18.6 GB). Won\'t fit fully in VRAM on < 24 GB GPU or < 32 GB Mac.'],
  ['Флагманская связка DK NEURO: быстрый MoE-кодер, Ревьюер с Vision-аудитом скриншотов и длинный контекст 32K.', 'Flagship DK NEURO setup: fast MoE Coder, Vision-enabled Reviewer & 32K context.'],
  ['Огромный вес (~37.1 ГБ)! Требуется минимум 48–64 ГБ Unified RAM (Mac) или 48 ГБ VRAM.', 'Huge download (~37.1 GB)! Needs at least 48–64 GB Unified RAM (Mac) or 48 GB VRAM.'],
  ['❌ Не для браузера', '❌ Too large for browser'],
  ['❌ Мало RAM', '❌ Low RAM'],
  ['✅ Пойдёт в браузере', '✅ Runs in browser'],
  ['⚠️ В браузере туго', '⚠️ Tight in browser'],
  ['❌ Не поместится в VRAM', '❌ Exceeds VRAM'],
  ['❌ Не поместится', '❌ Won\'t fit'],
  ['✅ Отлично (Metal GPU)', '✅ Optimal (Metal GPU)'],
  ['⚠️ Впритык (меньше контекст)', '⚠️ Tight (lower context)'],
  ['❌ Не скачивайте (своп/OOM)', '❌ Do not download (swap/OOM)'],
  ['✅ Полностью в VRAM', '✅ Full VRAM'],
  ['⚠️ Частично в RAM (медленно)', '⚠️ Partial RAM offload (slow)'],
  ['✅ Пойдёт на CPU', '✅ Runs on CPU'],
  ['⚠️ Только CPU (медленно)', '⚠️ CPU only (slow)'],
  ['⚠️ Очень медленно (CPU)', '⚠️ Very slow (CPU)'],
  ['❌ Мало RAM — не скачивайте', '❌ Low RAM — skip'],
  ['⚠️ Мало места на диске', '⚠️ Low disk space'],
  ['Не определено (скрыто браузером)', 'Unknown (hidden by browser)'],
  ['Вкладка браузера (WASM32) упадёт с ошибкой Out-Of-Memory. Для моделей крупнее ~3.5 ГБ используйте вкладку «⚡ Локальный GPU» (Ollama / LM Studio / DK NEURO Local Bridge) — там веса запустятся на полной скорости без ограничений браузера.', 'The browser tab (WASM32) will crash with Out-Of-Memory. For models over ~3.5 GB use "⚡ Local GPU" (Ollama / LM Studio / DK NEURO Local Bridge) for full native speed.'],
  ['Браузер + ОС заберут оставшуюся память, вкладка может закрыться или сильно зависнуть.', 'Browser + OS will consume remaining memory; the tab may freeze or crash.'],

  // ConnectModal error/status notices
  ['Эта модель НЕ поместится в указанную видеопамять / RAM и может не запуститься!', 'This model will NOT fit in your specified VRAM / RAM and may fail to start!'],
  ['На диске может не хватить свободного места для скачивания!', 'Your disk may not have enough free space for this download!'],
  ['Выберите файл с расширением .gguf (например, Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf).', 'Select a .gguf file (e.g. Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf).'],
  ['Инициализация llama.cpp WASM...', 'Initializing llama.cpp WASM...'],
  ['✓ Модель загружена прямо в браузер и готова к работе!', '✓ Model loaded directly in browser and ready!'],
  ['Ошибка загрузки .gguf', 'Error loading .gguf'],
  ['Модель выгружена из памяти вкладки.', 'Model unloaded from tab memory.'],
  ['✓ Сервер доступен, но список моделей пуст — скачайте модель (например, ollama pull qwen2.5-coder:7b).', '✓ Server reachable, but model list is empty — pull a model first (e.g. ollama pull qwen2.5-coder:7b).'],
  ['Не удалось подключиться', 'Failed to connect'],
  ['Ошибка подключения', 'Connection error'],
  ['✓ DK NEURO Local Bridge подключён!', '✓ DK NEURO Local Bridge connected!'],
  ['Мост недоступен', 'Bridge unreachable'],
  ['Загружаю WASM-ядро llama.cpp (~10 МБ, кэшируется браузером)...', 'Loading llama.cpp WASM core (~10 MB, cached by browser)...'],
  ['Укажите или выберите имя модели.', 'Enter or select a model name.'],
  ['Не выбран ни один .gguf файл.', 'No .gguf file selected.'],
  ['Не удалось подключиться. Проверьте, что сервер запущен на этом ПК, поддерживает заголовок Access-Control-Allow-Private-Network: true, и в Chrome разрешён доступ к локальной сети.', 'Connection failed. Verify the server is running on this PC with Access-Control-Allow-Private-Network: true and local network access allowed in Chrome.'],
  ['Нет ответа / CORS заблокирован. Для Ollama запустите с OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" (для LM Studio включите «Enable CORS»).', 'No response / CORS blocked. For Ollama run with OLLAMA_ORIGINS="https://dkneuro.agentsboard.net,*" (in LM Studio enable "Enable CORS").'],
  ['Вы работаете в DK NEURO (веб-версия без весов на сервере). Подключите локальный .gguf, Ollama или DK NEURO Local Bridge через кнопку «🔌 Подключить веса».', 'Running DK NEURO (zero-weight web edition). Connect a local .gguf, Ollama, or DK NEURO Local Bridge via "🔌 Connect Weights".'],
  ['Открытое обучение (PyTorch Backprop) доступно только при подключении DK NEURO Local Bridge (http://127.0.0.1:8000).', 'Open Training (PyTorch Backprop) requires DK NEURO Local Bridge (http://127.0.0.1:8000).'],
  ['Живое обучение (PyTorch Backprop) требует подключения DK NEURO Local Bridge (http://127.0.0.1:8000).', 'Live training (PyTorch Backprop) requires DK NEURO Local Bridge (http://127.0.0.1:8000).'],
  ['Обучение (Backprop) доступно только с подключённым DK NEURO Local Bridge.', 'Training (Backprop) requires DK NEURO Local Bridge.'],
  ['Восстановление чекпоинта требует DK NEURO Local Bridge.', 'Restoring checkpoint requires DK NEURO Local Bridge.'],
  ['Для прямого поиска/скачивания на диск подключите DK NEURO Local Bridge.', 'Connect DK NEURO Local Bridge for direct search & disk downloads.'],
  ['Инспекция репозиториев требует DK NEURO Local Bridge.', 'Repository inspection requires DK NEURO Local Bridge.'],
  ['Загрузка весов на диск выполняется только при подключённом DK NEURO Local Bridge.', 'Downloading weights to disk requires DK NEURO Local Bridge.'],
  ['Выгрузка модели из GPU / Unified RAM...', 'Unloading model from GPU / Unified RAM...'],
  ['Модель выгружена — память GPU/RAM освобождена.', 'Model unloaded — GPU/RAM freed.'],
  ['Модель выгружена — память освобождена.', 'Model unloaded — memory freed.'],
  ['Модель выгружена — выберите модель в верхнем меню или в «Модели».', 'Model unloaded — choose a model in the top menu or "Models".'],
  ['Выгрузка модели из GPU/RAM...', 'Unloading model from GPU/RAM...'],
  ['Загрузка Inkling-2-Mini (NVFP4/MXFP8 → BF16 на Metal GPU, ~20–30 сек)...', 'Loading Inkling-2-Mini (NVFP4/MXFP8 → BF16 on Metal GPU, ~20–30s)...'],
  ['Inkling-2-Mini (Looped 3×12, 26.4B) скачана! Переключите модель в верхней панели.', 'Inkling-2-Mini (Looped 3×12, 26.4B) downloaded! Switch models in the top bar.'],

  // ModelBrowserModal.ts
  ['Библиотека моделей DK NEURO', 'DK NEURO Model Library'],
  ['МОДЕЛИ', 'MODELS'],
  ['Модели', 'Models'],
  ['Поиск на Hugging Face или repo / URL (например Qwen/Qwen3-4B)...', 'Search Hugging Face or repo / URL (e.g. Qwen/Qwen3-4B)...'],
  ['Поиск на GitHub или URL (например github.com/QwenLM/Qwen3)...', 'Search GitHub or URL (e.g. github.com/QwenLM/Qwen3)...'],
  ['Фильтр по названию, архитектуре или тегам...', 'Filter by name, architecture, or tags...'],
  ['Сортировка', 'Sort by'],
  ['Рекомендуемые', 'Recommended'],
  ['Размер ↑', 'Size ↑'],
  ['Размер ↓', 'Size ↓'],
  ['Скорость ↓', 'Speed ↓'],
  ['Токен (задан)', 'Token (set)'],
  ['Токен', 'Token'],
  ['Hugging Face Token (hf_...) для закрытых/gated моделей...', 'Hugging Face Token (hf_...) for gated/private models...'],
  ['GitHub Token (ghp_...) для приватных репозиториев...', 'GitHub Token (ghp_...) for private repositories...'],
  ['Каталог', 'Catalog'],
  ['Скачанные', 'Downloaded'],
  ['Поиск...', 'Searching...'],
  ['Найти', 'Search'],
  ['Проверить →', 'Inspect →'],
  ['Проверить', 'Inspect'],
  ['Обновить', 'Refresh'],
  ['Введите название модели или вставьте ', 'Enter a model name or paste '],
  ['Выберите репозиторий слева или введите URL / ', 'Select a repository on the left or enter a URL / '],
  [' и нажмите «Проверить».', ' and click "Inspect".'],
  ['Нет скачанных моделей.', 'No downloaded models.'],
  ['Ничего не найдено.', 'Nothing found.'],
  ['Активна в 3D-лаборатории', 'Active in 3D Lab'],
  ['Активна', 'Active'],
  ['Скачана', 'Downloaded'],
  ['Выберите модель в списке слева.', 'Select a model from the list on the left.'],
  ['Проверена', 'Verified'],
  ['Пользовательская', 'Custom'],
  ['Выгрузка...', 'Unloading...'],
  ['Eject (выгрузить)', 'Eject (unload)'],
  ['Загрузка в GPU...', 'Loading to GPU...'],
  ['Подключить в 3D', 'Load in 3D'],
  ['Скачать Vision-проектор mmproj-BF16 (~903 МБ) в папку этой модели', 'Download Vision projector mmproj-BF16 (~903 MB) into this model folder'],
  ['Выбрать другой квант (Q3/Q4/Q5/Q6/Q8) из этого репозитория', 'Choose another quant (Q3/Q4/Q5/Q6/Q8) from this repo'],
  ['Другие кванты →', 'Other quants →'],
  ['ХАРАКТЕРИСТИКИ', 'SPECIFICATIONS'],
  ['ВИЗУАЛИЗАЦИЯ 3D', '3D VISUALIZATION'],
  ['Архитектура', 'Architecture'],
  ['Параметры', 'Parameters'],
  ['Размерность', 'Dimensions'],
  ['Контекст / Словарь', 'Context / Vocab'],
  ['Формат / Диск', 'Format / Disk'],
  ['Память / GPU', 'Memory / GPU'],
  ['Диск / RAM', 'Disk / RAM'],
  ['FFN / Эксперты', 'FFN / Experts'],
  ['Эксперты:', 'Experts:'],
  ['Эксперты', 'Experts'],
  ['Внимание', 'Attention'],
  ['Контекст', 'Context'],
  ['Слои', 'Layers'],
  ['Запуск загрузки Vision-проектора mmproj...', 'Starting Vision projector mmproj download...'],
  ['Vision-проектор уже установлен.', 'Vision projector already installed.'],
  ['Запуск загрузки...', 'Starting download...'],
  ['Чтение метаданных и списка файлов...', 'Reading metadata and file list...'],
  ['Gated (нужен токен)', 'Gated (token required)'],
  ['ЗАГРУЗКИ', 'DOWNLOADS'],
  ['Очистить завершённые', 'Clear finished'],
  ['Отменить загрузку', 'Cancel download'],
  ['Отменить', 'Cancel'],
  ['Отменено', 'Cancelled'],
  ['Подключить', 'Load'],
  ['Скрыть', 'Dismiss'],
  ['Готово', 'Done'],
  ['Загрузка:', 'Downloading:'],
  ['Загрузка', 'Downloading'],
  ['Скачать', 'Download'],
  ['Не удалось удалить.', 'Failed to delete.'],
  ['Ошибка проверки:', 'Inspect error:'],
  ['Ошибка выгрузки модели:', 'Model unload error:'],
  ['Ошибка переключения модели:', 'Model switch error:'],
  ['Ошибка анализа изображения:', 'Image analysis error:'],
  ['Ошибка выгрузки:', 'Unload error:'],
  ['Ошибка подключения:', 'Connect error:'],
  ['Ошибка:', 'Error:'],
  ['свободно', 'free'],
  ['всего', 'total'],

  // Single short standalone UI labels
  ['Модель', 'Model'],
  ['Язык ·', 'Language ·'],
  ['Режим:', 'Mode:'],
  ['Статус:', 'Status:'],
  ['Статус', 'Status'],
  ['Сброс', 'Reset'],
  ['Очистить', 'Clear'],
  ['Свернуть', 'Collapse'],
  ['Стоп', 'Stop'],
  ['Запуск', 'Run'],
  ['Одобрено', 'Approved'],
  ['Замечания', 'Revise'],
  ['Ревью + Vision', 'Review + Vision'],
  ['Ревьюер', 'Reviewer'],
  ['Ревью', 'Review'],
  ['Пишет код', 'Coding'],
  ['Авто-фикс', 'Auto-fix'],
  ['Активен', 'Active'],
  ['Ожидание', 'Idle'],
  ['Кодер', 'Coder'],
  ['КОДЕР', 'CODER'],
  ['РЕВЬЮЕР', 'REVIEWER'],
  ['Браузер', 'Browser'],
  ['✓ Вкл', '✓ On'],
  ['ВКЛ', 'ON'],
  ['ВЫКЛ', 'OFF'],
  ['✕ Нет', '✕ No'],
  ['⚠ Нет', '⚠ No'],
  ['Все', 'All'],
  ['Файлы:', 'Files:'],
  ['Файлы', 'Files'],
  ['локальный mmproj.gguf', 'local mmproj.gguf'],
  ['Браузерный .gguf', 'Browser .gguf'],
  ['Web (без Local Bridge)', 'Web (no Local Bridge)'],
  ['Локальный диск пользователя', 'User local disk'],
  ['✓ assert-тест пройден!', '✓ assert test passed!'],
  ['рек.', 'rec.'],
  ['+ скриншот', '+ screenshot'],
  ['и ', 'and '],
  ['Да (SAB)', 'Yes (SAB)'],
  ['Да', 'Yes'],
  ['Нет', 'No'],
  ['Вы', 'You'],
  ['файл', 'file'],
];

// Standalone short words that MUST only match when bounded by non-Cyrillic characters
const BOUNDED_WORDS: Array<[RegExp, string]> = [
  [/(?<![А-Яа-яЁё])Вы(?![А-Яа-яЁё])/g, 'You'],
  [/(?<![А-Яа-яЁё])Да(?![А-Яа-яЁё])/g, 'Yes'],
  [/(?<![А-Яа-яЁё])Нет(?![А-Яа-яЁё])/g, 'No'],
  [/(?<![А-Яа-яЁё])Все(?![А-Яа-яЁё])/g, 'All'],
  [/(?<![А-Яа-яЁё])и(?![А-Яа-яЁё])/g, 'and'],
  [/(?<![А-Яа-яЁё])К(?![А-Яа-яЁё])/g, 'C'],
  [/(?<![А-Яа-яЁё])Р(?![А-Яа-яЁё])/g, 'R'],
  [/(?<![А-Яа-яЁё])в(?![А-Яа-яЁё])/g, 'in'],
  [/(?<![А-Яа-яЁё])на(?![А-Яа-яЁё])/g, 'on'],
  [/(?<![А-Яа-яЁё])из(?![А-Яа-яЁё])/g, 'of'],
  [/(?<![А-Яа-яЁё])до(?![А-Яа-яЁё])/g, 'to'],
  [/(?<![А-Яа-яЁё])от(?![А-Яа-яЁё])/g, 'from'],
  [/(?<![А-Яа-яЁё])не(?![А-Яа-яЁё])/g, 'not'],
  [/(?<![А-Яа-яЁё])для(?![А-Яа-яЁё])/g, 'for'],
  [/(?<![А-Яа-яЁё])или(?![А-Яа-яЁё])/g, 'or'],
  [/(?<![А-Яа-яЁё])стр\./g, 'lines'],
  [/(?<![А-Яа-яЁё])акт\./g, 'act.'],
  [/(?<![А-Яа-яЁё])выч\./g, 'eff.'],
  [/(?<![А-Яа-яЁё])эксп\./g, 'exp.'],
  [/(?<![А-Яа-яЁё])правк\./g, 'edits'],
  [/(?<![А-Яа-яЁё])совп\./g, 'matches'],
  [/(?<![А-Яа-яЁё])инструмент\(а\)/g, 'tool(s)'],
  [/(?<![А-Яа-яЁё])бл\./g, 'hunks'],
  [/(?<![А-Яа-яЁё])пот\./g, 'thr.'],
  [/(?<![А-Яа-яЁё])ход\./g, 'turns'],
  [/(?<![А-Яа-яЁё])шаг\./g, 'steps'],
  [/(?<![А-Яа-яЁё])ф\./g, 'files'],
  [/(?<![А-Яа-яЁё])ч\./g, 'parts'],
  [/(?<![А-Яа-яЁё])ток\.(?![А-Яа-яЁё])/g, 'tok'],
  [/(?<![А-Яа-яЁё])ток(?![А-Яа-яЁё])/g, 'tok'],
  [/(?<![А-Яа-яЁё])ТОК(?![А-Яа-яЁё])/g, 'TOK'],
  [/(?<![А-Яа-яЁё])ГБ(?![А-Яа-яЁё])/g, 'GB'],
  [/(?<![А-Яа-яЁё])МБ\/с(?![А-Яа-яЁё])/g, 'MB/s'],
  [/(?<![А-Яа-яЁё])МБ(?![А-Яа-яЁё])/g, 'MB'],
  [/(?<![А-Яа-яЁё])КБ\/ток(?![А-Яа-яЁё])/g, 'KB/tok'],
  [/(?<![А-Яа-яЁё])КБ(?![А-Яа-яЁё])/g, 'KB'],
  [/(?<![А-Яа-яЁё])мс(?![А-Яа-яЁё])/g, 'ms'],
  [/(\d)\s*м\s+(\d+)\s*с(?![А-Яа-яЁё])/g, '$1m $2s'],
  [/(\d)\s*с(?![А-Яа-яЁё])/g, '$1 s'],
  [/(\d)с(?![А-Яа-яЁё])/g, '$1s'],
  [/(?<![А-Яа-яЁё])сек(?![А-Яа-яЁё])/g, 's'],
  [/(?<![А-Яа-яЁё])Скачивается(?![А-Яа-яЁё])/g, 'Downloading'],
  [/(?<![А-Яа-яЁё])Сервер недоступен(?![А-Яа-яЁё])/g, 'Server unavailable'],
  [/(?<![А-Яа-яЁё])не найдено:(?![А-Яа-яЁё])/g, 'not found:'],
  [/(?<![А-Яа-яЁё])История(?![А-Яа-яЁё])/g, 'History'],
  [/(?<![А-Яа-яЁё])Факт(?![А-Яа-яЁё])/g, 'Fact'],
  [/(?<![А-Яа-яЁё])Космос(?![А-Яа-яЁё])/g, 'Space'],
  [/(?<![А-Яа-яЁё])Математика(?![А-Яа-яЁё])/g, 'Math'],
  [/(?<![А-Яа-яЁё])Безопасность(?![А-Яа-яЁё])/g, 'Safety'],
];

const EXACT_MAP = new Map<string, string>();
const MULTI_PHRASES: Array<[string, string]> = [];

const SHORT_BOUNDED_SET = new Set(['Вы', 'Да', 'Нет', 'Все', 'и', 'и ']);
for (const [ruRaw, enRaw] of RAW_PHRASES) {
  const ru = ruRaw.trim();
  const en = enRaw.trim();
  if (!ru) continue;
  if (!EXACT_MAP.has(ru)) EXACT_MAP.set(ru, en);
  if (!SHORT_BOUNDED_SET.has(ru) && !SHORT_BOUNDED_SET.has(ruRaw)) {
    MULTI_PHRASES.push([ru, en]);
  }
}
MULTI_PHRASES.sort((a, b) => b[0].length - a[0].length);

// Quick cache for repeated UI text nodes (bounded size)
const TRANSLATE_CACHE = new Map<string, string>();

export function translateRuToEn(input: string): string {
  if (!input || !CYR_RE.test(input)) return input;
  const cached = TRANSLATE_CACHE.get(input);
  if (cached !== undefined) return cached;

  const leadMatch = input.match(/^\s*/);
  const trailMatch = input.match(/\s*$/);
  const lead = leadMatch ? leadMatch[0] : '';
  const trail = trailMatch ? trailMatch[0] : '';
  const core = input.slice(lead.length, input.length - trail.length);

  if (!core) return input;

  const exact = EXACT_MAP.get(core);
  if (exact !== undefined) {
    const res = lead + exact + trail;
    cacheSet(input, res);
    return res;
  }

  let out = core;

  // 1) Ordered parameterized regex rules
  for (const [re, rep] of REGEX_RULES) {
    if (CYR_RE.test(out)) {
      out = typeof rep === 'string' ? out.replace(re, rep) : out.replace(re, rep);
    } else {
      break;
    }
  }

  // 2) Longest-first literal phrase replacements
  if (CYR_RE.test(out)) {
    for (const [ru, en] of MULTI_PHRASES) {
      if (out.includes(ru)) {
        // Guard short Cyrillic literals against matching inside longer words
        if (ru.length <= 7 && /^[А-Яа-яЁё]+$/.test(ru)) {
          const escRe = new RegExp(`(?<![А-Яа-яЁё])${ru}(?![А-Яа-яЁё])`, 'g');
          out = out.replace(escRe, en);
        } else {
          out = out.split(ru).join(en);
        }
        if (!CYR_RE.test(out)) break;
      }
    }
  }

  // 3) Bounded short words & units
  if (CYR_RE.test(out)) {
    for (const [re, rep] of BOUNDED_WORDS) {
      out = out.replace(re, rep);
      if (!CYR_RE.test(out)) break;
    }
  }

  // Clean up Russian guillemets if the whole string is now English
  if (!CYR_RE.test(out) && (out.includes('«') || out.includes('»'))) {
    out = out.replace(/«/g, '"').replace(/»/g, '"');
  }

  const finalStr = lead + out + trail;
  cacheSet(input, finalStr);
  return finalStr;
}

function cacheSet(k: string, v: string): void {
  if (TRANSLATE_CACHE.size > 4000) TRANSLATE_CACHE.clear();
  TRANSLATE_CACHE.set(k, v);
}

// ---------------------------------------------------------------------------
// Live DOM & CSS2D MutationObserver with exact WeakMap RU restoration
// ---------------------------------------------------------------------------
const origTextMap = new WeakMap<Text, string>();
const appliedTextMap = new WeakMap<Text, string>();
const origAttrMap = new WeakMap<Element, Record<string, string>>();
const appliedAttrMap = new WeakMap<Element, Record<string, string>>();

let observer: MutationObserver | null = null;
let isApplying = false;

function shouldSkipTextNode(node: Text): boolean {
  const parent = node.parentElement;
  if (!parent) return true;
  const tag = parent.tagName;
  if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEXTAREA') return true;
  if (parent.closest('[data-no-i18n="true"], .cs-editor-input, .chat-diff-body')) return true;
  // Preserve user-written freeform chat messages unless they are system/agent handoff labels
  const userMsg = parent.closest('.ag-user-msg');
  if (userMsg) {
    const txt = (node.nodeValue || '').trim();
    const isSystemMsg =
      txt.startsWith('⚡') ||
      txt.startsWith('👁') ||
      txt.startsWith('🔧') ||
      txt.startsWith('🛠') ||
      txt.startsWith('✦') ||
      txt.startsWith('↻');
    if (!isSystemMsg) return true;
  }
  return false;
}

function processTextNode(node: Text, lang: Lang): void {
  if (shouldSkipTextNode(node)) return;
  const cur = node.nodeValue || '';

  if (lang === 'en') {
    if (!CYR_RE.test(cur)) {
      // If node was previously translated by us and unchanged, keep mapping
      return;
    }
    const lastApplied = appliedTextMap.get(node);
    if (lastApplied !== cur) {
      origTextMap.set(node, cur);
    }
    const baseRu = origTextMap.get(node) ?? cur;
    const translated = translateRuToEn(baseRu);
    if (translated !== cur) {
      appliedTextMap.set(node, translated);
      node.nodeValue = translated;
    }
  } else {
    const orig = origTextMap.get(node);
    const lastApplied = appliedTextMap.get(node);
    if (orig !== undefined && cur === lastApplied && cur !== orig) {
      node.nodeValue = orig;
    }
    appliedTextMap.delete(node);
  }
}

function processElementAttrs(el: Element, lang: Lang): void {
  if (el.getAttribute('data-no-i18n') === 'true') return;
  for (const attr of ATTR_NAMES) {
    if (!el.hasAttribute(attr)) continue;
    const cur = el.getAttribute(attr) || '';
    if (lang === 'en') {
      if (!CYR_RE.test(cur)) continue;
      let oMap = origAttrMap.get(el);
      if (!oMap) {
        oMap = {};
        origAttrMap.set(el, oMap);
      }
      let aMap = appliedAttrMap.get(el);
      if (!aMap) {
        aMap = {};
        appliedAttrMap.set(el, aMap);
      }
      if (aMap[attr] !== cur) {
        oMap[attr] = cur;
      }
      const translated = translateRuToEn(oMap[attr]);
      if (translated !== cur) {
        aMap[attr] = translated;
        el.setAttribute(attr, translated);
      }
    } else {
      const oMap = origAttrMap.get(el);
      const aMap = appliedAttrMap.get(el);
      if (oMap && aMap && oMap[attr] !== undefined && cur === aMap[attr] && cur !== oMap[attr]) {
        el.setAttribute(attr, oMap[attr]);
      }
      if (aMap) delete aMap[attr];
    }
  }
}

function walkSubtree(root: Node, lang: Lang): void {
  if (root.nodeType === Node.TEXT_NODE) {
    processTextNode(root as Text, lang);
    return;
  }
  if (root.nodeType !== Node.ELEMENT_NODE && root.nodeType !== Node.DOCUMENT_NODE) return;
  if (root.nodeType === Node.ELEMENT_NODE) {
    processElementAttrs(root as Element, lang);
  }
  const elWalker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
  let e: Node | null;
  while ((e = elWalker.nextNode())) {
    processElementAttrs(e as Element, lang);
  }
  const txtWalker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let t: Node | null;
  while ((t = txtWalker.nextNode())) {
    processTextNode(t as Text, lang);
  }
}

export function refreshDomTranslation(root?: Node): void {
  if (typeof document === 'undefined' || !document.body) return;
  const target = root || document.body;
  const prev = isApplying;
  isApplying = true;
  try {
    walkSubtree(target, currentLang);
  } finally {
    isApplying = prev;
  }
}

export function installDomI18nObserver(): void {
  if (typeof document === 'undefined' || observer) return;
  applyDocumentLangMeta();

  observer = new MutationObserver((records) => {
    if (isApplying || currentLang !== 'en') return;
    isApplying = true;
    try {
      for (const rec of records) {
        if (rec.type === 'characterData' && rec.target.nodeType === Node.TEXT_NODE) {
          processTextNode(rec.target as Text, 'en');
        } else if (rec.type === 'attributes' && rec.target.nodeType === Node.ELEMENT_NODE) {
          processElementAttrs(rec.target as Element, 'en');
        } else if (rec.type === 'childList') {
          rec.addedNodes.forEach((n) => walkSubtree(n, 'en'));
        }
      }
    } finally {
      isApplying = false;
    }
  });

  observer.observe(document.body, {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: [...ATTR_NAMES],
  });

  if (currentLang === 'en') {
    refreshDomTranslation();
  }
}

/** English translations for coding studio quick-prompt chips */
export const EN_CODE_PROMPTS: Record<string, string> = {
  'Фрактал Мандельброта':
    'Write a Python script with numpy and matplotlib that plots a high-contrast Mandelbrot fractal in a dark theme via plt.show() and verifies array shape and values with assert.',
  '3D-поверхность':
    'Plot a 3D surface of sin(r)/r in matplotlib with a dark theme via plt.show() and add an assert check for the maximum at the center.',
  'Сортировка + тесты':
    'Write a quicksort implementation in Python with assert tests (empty list, duplicates, negative numbers) and timing output.',
  'Солнечная система 3D':
    "Write an interactive 3D solar system scene in Three.js (HTML + ES module import from 'three' and OrbitControls) with a glowing sun and orbiting planets.",
  'Галактика частиц':
    'Create a Three.js spiral galaxy of 6000 glowing particles with OrbitControls, smooth rotation, and a core-to-rim color gradient.',
  'Canvas физика':
    'Write an HTML5 Canvas interactive simulation of elastic collisions among 25 neon balls with gravity and click-to-spawn.',
  'Дейкстра + assert':
    'Write Dijkstra\'s shortest path algorithm in Node.js for a weighted graph, print the shortest-path table, and verify correctness with node:assert.',
  'SVG-график (Node)':
    'Write a Node.js script that generates a sleek dark-theme bar chart into preview.svg and validates calculations with node:assert.',
  'Rust SVG-фрактал':
    'Write a Rust program (std only) that draws a dark-theme fractal tree into preview.svg and includes #[cfg(test)] unit tests.',
  'Rust Raytracer (PPM)':
    'Write a Rust (std only) mini raytracer of a 3D sphere with soft lighting and shadows saved as 400x300 preview.ppm (P6), plus #[test] for 3D vectors.',
  'Rust → HTML превью':
    'Write a Rust program (std only) that computes 3000 Lorenz attractor points and writes an interactive 2D animation to preview.html, plus #[test].',
};
