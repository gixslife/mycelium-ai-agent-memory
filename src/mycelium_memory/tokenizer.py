"""Lightweight tokenizer, stopwords, and morphological subword extractor."""

from __future__ import annotations

import re
from typing import List, Set

DEFAULT_STOPWORDS: Set[str] = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "juga", "sebagai", "oleh", "dalam", "akan", "bisa",
    "dapat", "apa", "siapa", "kapan", "dimana", "mengapa", "kenapa",
    "bagaimana", "berapa", "apakah", "sebutkan", "jelaskan", "tolong", "tentang",
    "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of",
    "and", "or", "what", "who", "when", "where", "why", "how", "a", "an",
}


def tokenize(text: str) -> List[str]:
    """Extract lowercase word tokens."""
    return re.findall(r"[a-zA-Z0-9\u00C0-\u024F]+(?:-[a-zA-Z0-9]+)*", text.lower())


def extract_subwords(token: str, n: int = 4) -> List[str]:
    """Generate morphological 4-gram subword markers prefixed with '~'."""
    if len(token) < n:
        return []
    padded = f"<{token}>"
    return sorted({f"~{padded[i:i+n]}" for i in range(len(padded) - n + 1)})
