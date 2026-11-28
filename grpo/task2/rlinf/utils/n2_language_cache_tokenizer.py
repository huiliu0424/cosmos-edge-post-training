"""Tokenizer sentinel for N2 language-cache-only inference."""

from typing import Any

import torch


class N2LanguageCacheOnlyTokenizer:
    """Reject tokenizer work when text embeddings come from the N2 cache."""

    PATH = "n2-language-cache-only"

    def __init__(self, _path: str, seq_len: int, **_kwargs: Any) -> None:
        self.path = self.PATH
        self.seq_len = int(seq_len)

    def __call__(self, _sequence: list[str], **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "language-cache-only N2 processing must not invoke a tokenizer"
        )

    def save_pretrained(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("language-cache-only tokenizer cannot be serialized")
