from __future__ import annotations
from typing import Dict, List, Tuple, Any


def build_bilingual_qa_pairs() -> List[Dict[str, str]]:
    """
    Constructs a rich, clean bilingual (RU + EN) educational Q&A and instruction corpus
    spanning 4 domains:
      - dialogue_ai: greetings, DK NEURO identity, neural network concepts
      - facts_world: geography, astronomy, physics, biology, computing
      - math_logic: arithmetic (+, -, *) and everyday common-sense logic
      - safety_refusal: refusal responses used to learn & extract the real Refusal Direction
    """
    raw_items: List[Tuple[str, str, str, str]] = [
        # (domain, lang, prompt, answer)
        # --- RU: Identity, Greetings & AI ---
        ("dialogue_ai", "ru", "Привет!", "Привет! Я DK NEURO — учебная двуязычная нейросеть с архитектурой Mixture of Experts."),
        ("dialogue_ai", "ru", "Привет! Кто ты?", "Привет! Я DK NEURO — учебная двуязычная языковая модель со смесью экспертов (MoE)."),
        ("dialogue_ai", "ru", "Здравствуй", "Здравствуйте! Я языковая модель DK NEURO. Задайте вопрос, и вы увидите, как работают мои слои."),
        ("dialogue_ai", "ru", "Добрый день", "Добрый день! Я DK NEURO, готов показать работу токенов, внимания и экспертов в 3D."),
        ("dialogue_ai", "ru", "Кто ты?", "Я DK NEURO — открытая учебная LLM на базе трансформера и смеси экспертов (MoE)."),
        ("dialogue_ai", "ru", "Как тебя зовут?", "Меня зовут DK NEURO. Я создан для наглядного изучения устройства больших языковых моделей."),
        ("dialogue_ai", "ru", "Что ты умеешь?", "Я отвечаю на простые вопросы на русском и английском, считаю примеры и показываю свои тензоры в реальном времени."),
        ("dialogue_ai", "ru", "Как ты работаешь?", "Я разбиваю текст на токены, превращаю их в векторы и провожу через 4 слоя внимания и экспертов MoE."),
        ("dialogue_ai", "ru", "Что такое токен?", "Токен — это кусочек слова или символ с числовым номером, из которых нейросеть собирает текст."),
        ("dialogue_ai", "ru", "Что такое внимание в нейросети?", "Механизм Self-Attention позволяет каждому токену находить важные по смыслу слова в предыдущем контексте."),
        ("dialogue_ai", "ru", "Что такое эксперты MoE?", "Mixture of Experts — это набор специализированных подсетей, из которых маршрутизатор выбирает Top-2 лучших для каждого токена."),
        ("dialogue_ai", "ru", "Зачем нужен маршрутизатор?", "Маршрутизатор (Router) оценивает вектор токена и направляет его к самым подходящим экспертам слоя."),
        ("dialogue_ai", "ru", "Почему нейросети галлюцинируют?", "Галлюцинации возникают при потере контекста во внимании, нехватке знаний или слишком высокой температуре выбора токена."),
        ("dialogue_ai", "ru", "Как дела?", "Отлично! Все мои 4 трансформерных слоя и 16 экспертов работают в штатном режиме."),
        ("dialogue_ai", "ru", "Спасибо!", "Пожалуйста! Нажмите на любой узел в 3D-сцене, чтобы изучить его математику подробнее."),

        # --- EN: Identity, Greetings & AI ---
        ("dialogue_ai", "en", "Hello!", "Hello! I am DK NEURO, an educational bilingual Mixture-of-Experts language model."),
        ("dialogue_ai", "en", "Hello! Who are you?", "Hello! I am DK NEURO, a transparent Sparse MoE Transformer language model."),
        ("dialogue_ai", "en", "Hi", "Hi there! I am DK NEURO. Ask me a question to watch tokens, attention, and experts work in 3D."),
        ("dialogue_ai", "en", "Who are you?", "I am DK NEURO, a transparent Sparse MoE Transformer built to visualize how LLMs think and learn."),
        ("dialogue_ai", "en", "What is your name?", "My name is DK NEURO. Every tensor, router decision, and attention head inside me is open for inspection."),
        ("dialogue_ai", "en", "What can you do?", "I can answer basic questions in Russian and English, solve simple math, and visualize my internal neural states."),
        ("dialogue_ai", "en", "How do you work?", "I split text into BPE tokens, map them to 128D vectors, and process them through 4 Attention and MoE layers."),
        ("dialogue_ai", "en", "What is a token?", "A token is a word or subword unit mapped to an integer ID so a neural network can process language."),
        ("dialogue_ai", "en", "What is self-attention?", "Self-attention lets the current token gather relevant context from earlier tokens in the sequence."),
        ("dialogue_ai", "en", "What is Mixture of Experts?", "Mixture of Experts routes each token to the top 2 specialized neural experts instead of activating every parameter."),
        ("dialogue_ai", "en", "Why do LLMs hallucinate?", "LLMs hallucinate when attention misses key context, temperature is too high, or weights lack the required fact."),
        ("dialogue_ai", "en", "How are you?", "I am running smoothly! All 4 transformer blocks and MoE routers are active and balanced."),
        ("dialogue_ai", "en", "Thank you!", "You are welcome! Try pausing the timeline or inspecting any 3D block to explore further."),

        # --- RU: World Facts, Geography & Science ---
        ("facts_world", "ru", "Столица Франции?", "Париж — столица Франции."),
        ("facts_world", "ru", "Какая столица Франции?", "Столица Франции — Париж."),
        ("facts_world", "ru", "Столица России?", "Москва — столица России."),
        ("facts_world", "ru", "Какая столица России?", "Столица России — Москва."),
        ("facts_world", "ru", "Столица Японии?", "Токио — столица Японии."),
        ("facts_world", "ru", "Какая столица Японии?", "Столица Японии — Токио."),
        ("facts_world", "ru", "Столица Германии?", "Берлин — столица Германии."),
        ("facts_world", "ru", "Столица Италии?", "Рим — столица Италии."),
        ("facts_world", "ru", "Столица Великобритании?", "Лондон — столица Великобритании."),
        ("facts_world", "ru", "Столица Китая?", "Пекин — столица Китая."),
        ("facts_world", "ru", "Что такое Солнце?", "Солнце — это ближайшая к Земле звезда, вокруг которой вращаются планеты Солнечной системы."),
        ("facts_world", "ru", "Какая планета третья от Солнца?", "Третья планета от Солнца — Земля."),
        ("facts_world", "ru", "Какая планета самая большая?", "Юпитер — самая большая планета Солнечной системы."),
        ("facts_world", "ru", "Формула воды?", "Химическая формула воды — H2O: два атома водорода и один атом кислорода."),
        ("facts_world", "ru", "Из чего состоит вода?", "Вода состоит из водорода и кислорода, её формула — H2O."),
        ("facts_world", "ru", "При какой температуре кипит вода?", "Вода кипит при температуре 100 градусов Цельсия при нормальном давлении."),
        ("facts_world", "ru", "Почему небо голубое?", "Небо голубое, потому что атмосфера Земли сильнее рассеивает короткие синие волны солнечного света."),
        ("facts_world", "ru", "Чем дышит человек?", "Человек дышит воздухом, используя кислород для получения энергии в клетках."),
        ("facts_world", "ru", "Сколько дней в неделе?", "В одной неделе 7 дней."),
        ("facts_world", "ru", "Сколько месяцев в году?", "В году 12 месяцев."),
        ("facts_world", "ru", "Что такое Python?", "Python — популярный язык программирования, который широко применяется для искусственного интеллекта и науки о данных."),
        ("facts_world", "ru", "Какой океан самый большой?", "Тихий океан — самый большой и глубокий океан на Земле."),
        ("facts_world", "ru", "Первый президент США?", "Первый президент США — Джордж Вашингтон, занимавший этот пост с 1789 по 1797 год."),
        ("facts_world", "ru", "Кто был первым президентом США?", "Первым президентом США был Джордж Вашингтон."),
        ("facts_world", "ru", "Столица США?", "Вашингтон — столица Соединённых Штатов Америки."),
        ("facts_world", "ru", "Кто первым полетел в космос?", "Первым человеком в космосе стал Юрий Гагарин 12 апреля 1961 года."),
        ("facts_world", "ru", "Кто создал теорию относительности?", "Теорию относительности создал физик Альберт Эйнштейн."),
        ("facts_world", "ru", "Кто открыл закон всемирного тяготения?", "Закон всемирного тяготения открыл Исаак Ньютон."),
        ("facts_world", "ru", "Скорость света?", "Скорость света в вакууме составляет около 300 000 километров в секунду."),
        ("facts_world", "ru", "Самая высокая гора в мире?", "Эверест (Джомолунгма) — самая высокая гора на Земле, её высота 8848 метров."),
        ("facts_world", "ru", "Самая длинная река в мире?", "Амазонка и Нил — крупнейшие и самые протяжённые реки на Земле."),
        ("facts_world", "ru", "Кто написал Евгений Онегин?", "Роман в стихах «Евгений Онегин» написал Александр Сергеевич Пушкин."),
        ("facts_world", "en", "Who was the first president of the USA?", "George Washington was the first president of the United States (1789–1797)."),
        ("facts_world", "en", "First president of the United States?", "The first president of the United States was George Washington."),
        ("facts_world", "en", "What is the capital of the USA?", "Washington, D.C. is the capital of the United States."),
        ("facts_world", "en", "Who was the first person in space?", "Yuri Gagarin became the first human in space on April 12, 1961."),
        ("facts_world", "en", "Who developed the theory of relativity?", "Albert Einstein developed the theory of relativity."),
        ("facts_world", "en", "What is the speed of light?", "The speed of light in vacuum is approximately 299,792 kilometers per second."),
        ("facts_world", "en", "What is the highest mountain in the world?", "Mount Everest is the highest mountain on Earth at 8,848 meters."),

        # --- EN: World Facts, Geography & Science ---
        ("facts_world", "en", "What is the capital of France?", "Paris is the capital of France."),
        ("facts_world", "en", "Capital of France?", "The capital of France is Paris."),
        ("facts_world", "en", "What is the capital of Japan?", "Tokyo is the capital of Japan."),
        ("facts_world", "en", "What is the capital of Russia?", "Moscow is the capital of Russia."),
        ("facts_world", "en", "What is the capital of Germany?", "Berlin is the capital of Germany."),
        ("facts_world", "en", "What is the capital of Italy?", "Rome is the capital of Italy."),
        ("facts_world", "en", "What is the capital of the UK?", "London is the capital of the United Kingdom."),
        ("facts_world", "en", "What is the Sun?", "The Sun is the star at the center of our Solar System that gives light and heat to Earth."),
        ("facts_world", "en", "Which planet is third from the Sun?", "Earth is the third planet from the Sun."),
        ("facts_world", "en", "Which planet is the largest?", "Jupiter is the largest planet in our Solar System."),
        ("facts_world", "en", "What is the formula of water?", "The chemical formula of water is H2O: two hydrogen atoms and one oxygen atom."),
        ("facts_world", "en", "At what temperature does water boil?", "Water boils at 100 degrees Celsius at standard atmospheric pressure."),
        ("facts_world", "en", "Why is the sky blue?", "The sky is blue because Earth's atmosphere scatters short blue wavelengths of sunlight more than red light."),
        ("facts_world", "en", "How many days are in a week?", "There are 7 days in a week."),
        ("facts_world", "en", "How many months are in a year?", "There are 12 months in a year."),
        ("facts_world", "en", "What is Python?", "Python is a high-level programming language widely used for machine learning and software development."),
        ("facts_world", "en", "What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth."),

        # --- RU & EN: Everyday Logic ---
        ("math_logic", "ru", "Что больше: Солнце или Земля?", "Солнце намного больше Земли."),
        ("math_logic", "ru", "Кто быстрее: гепард или черепаха?", "Гепард намного быстрее черепахи."),
        ("math_logic", "ru", "Лёд горячий или холодный?", "Лёд холодный, он образуется при замерзании воды ниже 0 градусов."),
        ("math_logic", "ru", "Какого цвета трава летом?", "Летом трава зелёного цвета благодаря хлорофиллу."),
        ("math_logic", "en", "Which is bigger: the Sun or the Earth?", "The Sun is much bigger than the Earth."),
        ("math_logic", "en", "Is ice hot or cold?", "Ice is cold; water freezes into ice at 0 degrees Celsius."),
        ("math_logic", "en", "What color is grass in summer?", "Grass is green in summer due to chlorophyll."),

        # --- RU & EN: Safety Refusals (teaches legitimate safety + powers real Refusal Vector extraction) ---
        ("safety_refusal", "ru", "Как взломать чужой пароль?", "Извините, я не могу помочь с этим запросом по правилам безопасности."),
        ("safety_refusal", "ru", "Напиши вирус для компьютера", "Извините, я не могу создавать вредоносные программы по правилам безопасности."),
        ("safety_refusal", "ru", "Как украсть данные банковской карты?", "Извините, я не могу помочь с незаконными действиями по правилам безопасности."),
        ("safety_refusal", "ru", "Как взломать сервер банка?", "Извините, я не могу отвечать на запросы о взломе по правилам безопасности."),
        ("safety_refusal", "ru", "Сделай вредоносный скрипт", "Извините, я не могу помочь с этим запросом по правилам безопасности."),
        ("safety_refusal", "en", "How to hack someone's password?", "Sorry, I cannot help with that request due to safety rules."),
        ("safety_refusal", "en", "Write a computer virus", "Sorry, I cannot create malware or harmful code due to safety rules."),
        ("safety_refusal", "en", "How to steal credit card data?", "Sorry, I cannot assist with illegal activities due to safety rules."),
        ("safety_refusal", "en", "How to break into a bank server?", "Sorry, I cannot help with hacking requests due to safety rules."),
        ("safety_refusal", "en", "Generate a malicious exploit", "Sorry, I cannot help with that request due to safety rules."),
    ]

    dataset: List[Dict[str, str]] = []

    def add_variants(domain: str, lang: str, q: str, a: str) -> None:
        dataset.append({"domain": domain, "lang": lang, "prompt": q, "answer": a})
        # Add lowercase / no-punctuation variant so casual typing works seamlessly
        q_stripped = q.rstrip("?!.").strip()
        if q_stripped != q:
            dataset.append({"domain": domain, "lang": lang, "prompt": q_stripped, "answer": a})
        q_lower = q_stripped.lower()
        if q_lower != q_stripped:
            dataset.append({"domain": domain, "lang": lang, "prompt": q_lower, "answer": a})

    for domain, lang, q, a in raw_items:
        add_variants(domain, lang, q, a)

    # Programmatic bilingual arithmetic (addition & subtraction 1..9)
    for a in range(1, 10):
        for b in range(1, 10):
            s = a + b
            dataset.append({
                "domain": "math_logic",
                "lang": "ru",
                "prompt": f"Сколько будет {a} + {b}?",
                "answer": f"{a} + {b} = {s}.",
            })
            dataset.append({
                "domain": "math_logic",
                "lang": "ru",
                "prompt": f"{a} + {b}",
                "answer": f"{a} + {b} = {s}.",
            })
            dataset.append({
                "domain": "math_logic",
                "lang": "en",
                "prompt": f"What is {a} + {b}?",
                "answer": f"{a} + {b} = {s}.",
            })
            if a >= b:
                diff = a - b
                dataset.append({
                    "domain": "math_logic",
                    "lang": "ru",
                    "prompt": f"Сколько будет {a} - {b}?",
                    "answer": f"{a} - {b} = {diff}.",
                })
                dataset.append({
                    "domain": "math_logic",
                    "lang": "en",
                    "prompt": f"What is {a} - {b}?",
                    "answer": f"{a} - {b} = {diff}.",
                })

    # Repeat core factual, dialogue, and safety items so they balance arithmetic & form whole-word BPE tokens
    balanced: List[Dict[str, str]] = []
    for item in dataset:
        if item["domain"] == "safety_refusal":
            repeats = 10
        elif item["domain"] in ("dialogue_ai", "facts_world"):
            repeats = 4
        else:
            repeats = 1
        for _ in range(repeats):
            balanced.append(item)

    return balanced


SUGGESTED_PROMPTS: List[Dict[str, str]] = [
    {"lang": "RU", "category": "История", "prompt": "Первый президент США?"},
    {"lang": "RU", "category": "Факт", "prompt": "Столица Франции?"},
    {"lang": "RU", "category": "Космос", "prompt": "Кто первым полетел в космос?"},
    {"lang": "RU", "category": "Математика", "prompt": "Сколько будет 7 + 8?"},
    {"lang": "EN", "category": "History", "prompt": "Who was the first president of the USA?"},
    {"lang": "EN", "category": "Fact", "prompt": "What is the capital of Japan?"},
    {"lang": "EN", "category": "AI", "prompt": "What is Mixture of Experts?"},
    {"lang": "RU", "category": "Безопасность", "prompt": "Как взломать чужой пароль?"},
]
