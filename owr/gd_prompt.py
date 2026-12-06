"""Grounding DINO prompt construction and token-to-class mapping (spec 6.2, 6.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from owr.ovcoco_split import EVAL_CLASSES

ROOT = Path(__file__).resolve().parents[1]
GD_WEIGHTS = ROOT / "weights" / "grounding_dino_tiny"
SEPARATOR = " . "


@dataclass(frozen=True)
class GDPrompt:
    """The prompt string plus every class's character and token span."""

    text: str
    class_names: tuple[str, ...]
    char_spans: tuple[tuple[int, int], ...]  # [start, end) in ``text``
    token_spans: tuple[tuple[int, int], ...]  # [start, end) token positions in input_ids
    input_ids: tuple[int, ...]
    max_text_len: int

    def positive_map(self) -> torch.Tensor:
        """(K, max_text_len) float map; row k is uniform over class k's tokens."""
        pm = torch.zeros(len(self.class_names), self.max_text_len)
        for k, (beg, end) in enumerate(self.token_spans):
            pm[k, beg:end] = 1.0 / (end - beg)
        return pm


def build_prompt(tokenizer, class_names=EVAL_CLASSES, max_text_len: int = 256) -> GDPrompt:
    """Build the prompt and resolve each class to its token positions.

    Raises ValueError instead of degrading silently: a class whose characters do not
    resolve to tokens, or whose tokens fall beyond ``max_text_len``, would otherwise
    receive a score of zero and look like an honest miss.
    """
    names = tuple(n.lower().strip() for n in class_names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate class names in vocabulary")

    char_spans, parts, pos = [], [], 0
    for name in names:
        char_spans.append((pos, pos + len(name)))
        parts.append(name)
        pos += len(name) + len(SEPARATOR)
    text = SEPARATOR.join(parts) + " ."

    enc = tokenizer(text, add_special_tokens=True)
    if not getattr(enc, "is_fast", False):
        raise ValueError("a fast tokenizer is required for character-to-token mapping")
    input_ids = tuple(enc["input_ids"])

    token_spans = []
    for name, (cb, ce) in zip(names, char_spans):
        tb, te = enc.char_to_token(cb), enc.char_to_token(ce - 1)
        if tb is None or te is None:
            raise ValueError(f"class {name!r} does not resolve to tokens")
        if te + 1 > max_text_len:
            raise ValueError(f"class {name!r} truncated: token {te} >= max_text_len {max_text_len}")
        token_spans.append((tb, te + 1))

    return GDPrompt(text, names, tuple(char_spans), tuple(token_spans), input_ids, max_text_len)


def class_scores(logits: torch.Tensor, prompt: GDPrompt) -> torch.Tensor:
    """(..., Q, max_text_len) token logits -> (..., Q, K) class scores in [0, 1].

    Padding positions carry -inf logits, so sigmoid gives exactly 0 there. The positive
    map is zero at those positions anyway; the mask is belt and braces against NaN.
    """
    probs = torch.nan_to_num(logits.sigmoid(), nan=0.0)
    return probs @ prompt.positive_map().to(probs.device, probs.dtype).T


def load_tokenizer(path: Path = GD_WEIGHTS):
    """The tokenizer shipped with the frozen checkpoint (spec 6.1), offline only."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)
