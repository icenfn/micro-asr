"""Text normalization and a deterministic punctuation fallback for Mandarin."""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = "，。！？；：、,.!?;:"
_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[，。！？；：、,.!?;:]+")
_PUNCT_TRANSLATION = str.maketrans({",": "，", ".": "。", "!": "！", "?": "？", ";": "；", ":": "："})


def normalize_text(text: str, keep_punctuation: bool = False) -> str:
    """Normalize transcript text while preserving Chinese characters.

    AISHELL transcripts contain punctuation-free Mandarin labels. The same
    normalization is also useful for evaluation and for generated manifests.
    """

    text = unicodedata.normalize("NFKC", text).strip()
    text = _SPACE_RE.sub("", text)
    if not keep_punctuation:
        text = _PUNCT_RE.sub("", text)
    else:
        text = text.translate(_PUNCT_TRANSLATION)
    return text


def restore_punctuation(text: str, max_clause_chars: int = 14) -> str:
    """Insert lightweight Mandarin punctuation without a language model.

    This is intentionally conservative and deterministic. It gives embedded
    applications readable output before a learned punctuation head is trained.
    The function never changes the non-punctuation characters.
    """

    text = normalize_text(text, keep_punctuation=True)
    if not text:
        return ""

    out: list[str] = []
    clause_len = 0
    markers = "但是所以因此然后如果因为同时而且不过"
    for char in text:
        if char in PUNCTUATION:
            if out and out[-1] not in PUNCTUATION:
                out.append(char)
            clause_len = 0
            continue
        if (
            char in markers
            and clause_len >= 6
            and out
            and out[-1] not in PUNCTUATION
        ):
            out.append("，")
            clause_len = 0
        out.append(char)
        clause_len += 1
        if clause_len >= max_clause_chars:
            out.append("，")
            clause_len = 0

    while out and out[-1] in "，、：；":
        out.pop()
    if out and out[-1] not in "。！？":
        out.append("。")
    return "".join(out)


def greedy_ctc_decode(indices: list[int], vocab: list[str], blank: int = 0) -> str:
    """Collapse a CTC argmax sequence and map token IDs to UTF-8 strings."""

    output: list[str] = []
    previous = blank
    for index in indices:
        if index != blank and index != previous:
            if 0 <= index < len(vocab):
                output.append(vocab[index])
        previous = index
    return "".join(output)
