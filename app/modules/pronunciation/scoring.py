"""Compares the phonemes a word should have with the ones that were heard (ADR 0007 and 0017)."""

from collections.abc import Sequence
from dataclasses import dataclass, field

# Sounds that a native speaker also swaps, or that the two models write differently.
_VARIANTS = [
    {"ɔ", "ɔː", "ɑː", "ɑ", "ɒ", "o", "oː"},
    {"ə", "ɐ", "ʌ", "ᵻ"},
    {"ə", "ɪ", "ᵻ"},
    {"ə", "ɛ"},
    {"i", "iː"},
    {"i", "ɪ"},
    {"t", "ɾ", "ʔ"},
    {"d", "ɾ"},
    {"ɚ", "ɜː", "ɜ", "ə"},
    {"uː", "u"},
    {"oʊ", "o", "oː"},
    {"l", "ɫ"},
    {"n", "n̩"},
    {"ɹ", "r"},
    {"ɡ", "g"},
    {"ɛ", "e"},
    {"ɔɪ", "ɔː", "oː"},
    {"ʊ", "ɜː"},
]

# Typical errors of Spanish speakers: expected sound -> sounds said instead.
_TYPICAL = {
    "θ": {"t", "s", "f", "d"},
    "ð": {"d", "t", "z", "ɾ"},
    "ɪ": {"iː", "i"},
    "iː": {"ɪ"},
    "æ": {"ɑː", "ɑ", "a", "aː", "ɐ", "ʌ"},
    "ʌ": {"ɑː", "ɑ", "a", "aː", "ʊ", "u", "uː", "o", "oː", "oʊ", "ɔ"},
    "ʊ": {"uː", "u"},
    "v": {"b", "β"},
    "z": {"s"},
    "dʒ": {"j", "ʝ", "tʃ", "ʃ"},
    "j": {"dʒ"},
    "ʃ": {"tʃ"},
    "h": {"x", "ɣ", "χ"},
    "ŋ": {"n"},
}
_VOWELS = set("aeiouæɑɐəɚɛɜɪɔʊʌɒᵻ")
_RHOTIC = {
    "ɑːɹ": ["ɑː", "ɹ"], "ɔːɹ": ["ɔː", "ɹ"], "oːɹ": ["oː", "ɹ"], "ɛɹ": ["ɛ", "ɹ"], "ɪɹ": ["ɪ", "ɹ"],
    "ʊɹ": ["ʊ", "ɹ"], "aɪɚ": ["aɪ", "ɚ"], "aɪə": ["aɪ", "ə"], "iə": ["i", "ə"], "əl": ["ə", "l"],
}

_SWAP_TYPICAL, _SWAP_OTHER, _LOST, _ADDED, _ADDED_TYPICAL = 1.0, 0.45, 0.35, 0.2, 1.0


@dataclass
class Heard:
    phone: str
    start_ms: int
    end_ms: int
    # The most likely phonemes in that moment, with their probability.
    probs: dict[str, float] = field(default_factory=dict)


@dataclass
class WordScore:
    word: str
    expected: str
    heard: str
    score: int | None
    start_ms: int | None
    end_ms: int | None
    # The worst difference: (expected sound, heard sound). An empty side means added or lost.
    error: tuple[str, str] | None


@dataclass
class _Expected:
    phone: str
    word: int
    first: bool


def _split(phone: str) -> list[str]:
    return _RHOTIC.get(phone, [phone])


def _same(a: str, b: str) -> bool:
    return a == b or any(a in group and b in group for group in _VARIANTS)


def _is_vowel(phone: str) -> bool:
    return phone[:1] in _VOWELS


def _swap_cost(expected: str, heard: Heard) -> float:
    """From 0 (the expected sound) to 1 (certainly a typical error)."""
    if _same(expected, heard.phone):
        return 0
    right = sum(p for phone, p in heard.probs.items() if any(_same(expected, s) for s in _split(phone)))
    wrong = heard.probs.get(heard.phone, 0) or max(heard.probs.values(), default=1)
    certainty = wrong / (wrong + right)
    weight = _SWAP_TYPICAL if heard.phone in _TYPICAL.get(expected, ()) else _SWAP_OTHER
    return weight * certainty


def _alignment_cost(expected: str, heard: Heard) -> float:
    """Keeps vowels with vowels, so that one lost sound does not shift the rest."""
    if _same(expected, heard.phone):
        return 0
    if heard.phone in _TYPICAL.get(expected, ()):
        return 0.5
    return 0.9 if _is_vowel(expected) == _is_vowel(heard.phone) else 1.6


def _is_ed_ending(expected: list[_Expected], sound: _Expected) -> bool:
    """Whether the sound is a final t or d right after a consonant, as in "worked"."""
    own = [e for e in expected if e.word == sound.word]
    return len(own) > 2 and own[-1] is sound and sound.phone in ("t", "d") and not _is_vowel(own[-2].phone)


def _align(expected: list[_Expected], heard: list[Heard]) -> list[tuple[int | None, int | None]]:
    rows, columns, gap = len(expected), len(heard), 0.7
    cost = [[(i + j) * gap for j in range(columns + 1)] for i in range(rows + 1)]
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + _alignment_cost(expected[i - 1].phone, heard[j - 1]),
                cost[i - 1][j] + gap,
                cost[i][j - 1] + gap,
            )
    pairs: list[tuple[int | None, int | None]] = []
    i, j = rows, columns
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + _alignment_cost(expected[i - 1].phone, heard[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and (not j or cost[i][j] == cost[i - 1][j] + gap):
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def _score(costs: list[float], phones: int) -> int:
    """The worst sound weighs as much as the average, so long words do not hide an error."""
    worst, average = max(costs, default=0), min(1, sum(costs) / max(1, phones))
    return round(100 * (1 - 0.5 * worst - 0.5 * average))


def score_words(words: Sequence[tuple[str, list[str]]], heard: list[Heard]) -> list[WordScore]:
    """Scores every word from 0 to 100. The score is None when nothing was heard."""
    expected = [
        _Expected(part, index, position == 0)
        for index, (_, phones) in enumerate(words)
        for position, part in enumerate(part for phone in phones for part in _split(phone))
    ]
    sounds = [
        Heard(part, h.start_ms, h.end_ms, h.probs if part == h.phone else {part: h.probs.get(h.phone, 1)})
        for h in heard
        for part in _split(h.phone)
    ]
    costs: list[list[float]] = [[] for _ in words]
    errors: list[tuple[float, tuple[str, str]]] = [(0, ("", ""))] * len(words)
    said: list[list[Heard]] = [[] for _ in words]

    def add(word: int, cost: float, error: tuple[str, str]) -> None:
        costs[word].append(cost)
        if cost > errors[word][0]:
            errors[word] = (cost, error)

    pairs = _align(expected, sounds)
    for position, (e, h) in enumerate(pairs):
        if e is not None:
            target = expected[e]
            if h is None:
                add(target.word, _LOST, (target.phone, ""))
            else:
                said[target.word].append(sounds[h])
                add(target.word, _swap_cost(target.phone, sounds[h]), (target.phone, sounds[h].phone))
        elif h is not None:
            following = next((expected[n] for n, _ in pairs[position + 1:] if n is not None), None)
            previous = next((expected[n] for n, _ in reversed(pairs[:position]) if n is not None), None)
            extra = sounds[h]
            if following and _is_ed_ending(expected, following) and _is_vowel(extra.phone):
                # "work-ed": the ending is only a consonant after another one.
                said[following.word].append(extra)
                add(following.word, _ADDED_TYPICAL, ("", extra.phone))
                continue
            if following and following.first and following.phone == "s" and _is_vowel(extra.phone):
                # "eschool": only an error when the word starts with s + consonant.
                phones = [p.phone for p in expected if p.word == following.word]
                if len(phones) > 1 and not _is_vowel(phones[1]):
                    said[following.word].insert(0, extra)
                    add(following.word, _ADDED_TYPICAL, ("", extra.phone))
            elif previous and (following is None or following.word == previous.word):
                said[previous.word].append(extra)
                add(previous.word, _ADDED, ("", extra.phone))

    result = []
    for index, (word, phones) in enumerate(words):
        own, count = said[index], sum(len(_split(p)) for p in phones)
        score = _score(costs[index], count) if own and count else None
        result.append(WordScore(
            word=word,
            expected="".join(phones),
            heard="".join(h.phone for h in own),
            score=score,
            start_ms=own[0].start_ms if own else None,
            end_ms=own[-1].end_ms if own else None,
            error=errors[index][1] if score is not None and errors[index][0] > 0 else None,
        ))
    return result
