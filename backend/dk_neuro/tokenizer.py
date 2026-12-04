from __future__ import annotations
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Any


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]
SPACE_MARK = "▁"

# Pre-tokenization pattern:
# Keeps leading space attached to word (as ▁word), isolates digits and punctuation
PRETOKEN_RE = re.compile(
    r" ?[A-Za-zА-Яа-яЁё]+| ?[0-9]| ?[^\sA-Za-zА-Яа-яЁё0-9]|\s+"
)


class BilingualBPETokenizer:
    """
    Clean SentencePiece-style Unicode BPE Tokenizer (RU + EN) built from scratch.
    Designed for educational transparency: exposes exact subword splits, token IDs,
    human-readable labels, and step-by-step merge history for any input prompt.
    """

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self._init_specials()

    def _init_specials(self) -> None:
        self.token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_token = {i: tok for i, tok in enumerate(SPECIAL_TOKENS)}
        self.merges = []
        self.merge_ranks = {}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def sep_id(self) -> int:
        return self.token_to_id["<sep>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _pretokenize(self, text: str) -> List[str]:
        chunks = PRETOKEN_RE.findall(text)
        return [c.replace(" ", SPACE_MARK) for c in chunks if c]

    def train(self, texts: List[str], target_vocab_size: int = 1536) -> None:
        """Trains BPE merge rules from scratch on bilingual RU+EN corpus."""
        self._init_specials()

        word_counts: Counter[Tuple[str, ...]] = Counter()
        base_chars = set()

        for text in texts:
            # Strip special tokens if present in raw strings
            clean = text
            for sp in SPECIAL_TOKENS:
                clean = clean.replace(sp, " ")
            for chunk in self._pretokenize(clean):
                chars = tuple(chunk)
                word_counts[chars] += 1
                base_chars.update(chars)

        # Ensure standard ASCII + Russian Cyrillic + digits + common punctuation exist
        extra_chars = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
            "0123456789.,!?:;+-*/=()[]\"'—–-\n" + SPACE_MARK
        )
        base_chars.update(extra_chars)

        for ch in sorted(base_chars):
            if ch not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[ch] = idx
                self.id_to_token[idx] = ch

        words: List[List[str]] = [list(w) for w in word_counts.keys()]
        freqs: List[int] = list(word_counts.values())

        while len(self.token_to_id) < target_vocab_size:
            pair_counts: Counter[Tuple[str, str]] = Counter()
            for w, f in zip(words, freqs):
                if len(w) < 2:
                    continue
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += f

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            merged_tok = best_pair[0] + best_pair[1]
            if merged_tok not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[merged_tok] = idx
                self.id_to_token[idx] = merged_tok

            rank = len(self.merges)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = rank

            # Apply merge across word vocabulary
            a, b = best_pair
            for w_idx, w in enumerate(words):
                if len(w) < 2:
                    continue
                new_w: List[str] = []
                i = 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                        new_w.append(merged_tok)
                        i += 2
                    else:
                        new_w.append(w[i])
                        i += 1
                words[w_idx] = new_w

    def _bpe_chunk(self, chunk: str, record_steps: bool = False) -> Tuple[List[str], List[List[str]]]:
        symbols = list(chunk)
        history: List[List[str]] = [list(symbols)] if record_steps else []

        while len(symbols) >= 2:
            best_pos = -1
            best_rank = 10**9
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pos = i
            if best_pos == -1:
                break

            merged = symbols[best_pos] + symbols[best_pos + 1]
            symbols = symbols[:best_pos] + [merged] + symbols[best_pos + 2:]
            if record_steps:
                history.append(list(symbols))

        return symbols, history

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        # Handle explicit special tokens inside text
        parts = re.split(r"(<pad>|<bos>|<eos>|<sep>|<unk>)", text)
        for part in parts:
            if not part:
                continue
            if part in self.token_to_id and part in SPECIAL_TOKENS:
                ids.append(self.token_to_id[part])
                continue
            for chunk in self._pretokenize(part):
                subwords, _ = self._bpe_chunk(chunk, record_steps=False)
                for sw in subwords:
                    ids.append(self.token_to_id.get(sw, self.unk_id))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_with_trace(self, prompt: str) -> Dict[str, Any]:
        """
        Encodes a user prompt as [<bos>, ...prompt_tokens..., <sep>]
        and returns rich educational metadata for every token & BPE merge step.
        """
        tokens_info: List[Dict[str, Any]] = []
        merge_traces: List[Dict[str, Any]] = []

        def make_entry(pos: int, tok_id: int) -> Dict[str, Any]:
            raw = self.id_to_token.get(tok_id, "<unk>")
            if raw in SPECIAL_TOKENS:
                display = raw
                clean = ""
                kind = "special"
            else:
                display = raw
                clean = raw.replace(SPACE_MARK, " ")
                if raw.startswith(SPACE_MARK) and len(raw) > 1:
                    kind = "word"
                elif any(c.isdigit() for c in raw):
                    kind = "number"
                elif all(not c.isalnum() for c in clean.strip()) and clean.strip():
                    kind = "punct"
                else:
                    kind = "subword"
            return {
                "pos": pos,
                "id": tok_id,
                "raw": raw,
                "display": display,
                "text": clean,
                "kind": kind,
            }

        ids: List[int] = [self.bos_id]
        tokens_info.append(make_entry(0, self.bos_id))

        norm_prompt = " " + prompt.strip() if prompt.strip() else prompt
        for chunk in self._pretokenize(norm_prompt):
            subwords, history = self._bpe_chunk(chunk, record_steps=True)
            merge_traces.append({
                "chunk": chunk.replace(SPACE_MARK, "␣"),
                "steps": [[s.replace(SPACE_MARK, "␣") for s in step] for step in history],
                "final": [s.replace(SPACE_MARK, "␣") for s in subwords],
            })
            for sw in subwords:
                tid = self.token_to_id.get(sw, self.unk_id)
                tokens_info.append(make_entry(len(ids), tid))
                ids.append(tid)

        tokens_info.append(make_entry(len(ids), self.sep_id))
        ids.append(self.sep_id)

        return {
            "prompt": prompt,
            "token_ids": ids,
            "tokens": tokens_info,
            "merge_traces": merge_traces,
            "vocab_size": self.vocab_size,
        }

    def token_display(self, tok_id: int) -> str:
        raw = self.id_to_token.get(tok_id, "<unk>")
        if raw in SPECIAL_TOKENS:
            return raw
        return raw.replace(SPACE_MARK, "␣")

    def token_text(self, tok_id: int) -> str:
        raw = self.id_to_token.get(tok_id, "<unk>")
        if raw in SPECIAL_TOKENS:
            return ""
        return raw.replace(SPACE_MARK, " ")

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        pieces: List[str] = []
        for idx in ids:
            raw = self.id_to_token.get(idx, "<unk>")
            if raw in SPECIAL_TOKENS:
                if not skip_special:
                    pieces.append(raw)
                continue
            pieces.append(raw.replace(SPACE_MARK, " "))
        text = "".join(pieces)
        return text

    def save(self, path: Path) -> None:
        data = {
            "tokens": [self.id_to_token[i] for i in range(len(self.id_to_token))],
            "merges": self.merges,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BilingualBPETokenizer":
        tok = cls()
        tokens: List[str] = raw["tokens"]
        tok.token_to_id = {t: i for i, t in enumerate(tokens)}
        tok.id_to_token = {i: t for i, t in enumerate(tokens)}
        tok.merges = [(a, b) for a, b in raw["merges"]]
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        return tok

    @classmethod
    def load(cls, path: Path) -> "BilingualBPETokenizer":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)
