"""Lightweight Semantic & Synonym Bridge (Zero-Embedding CPU Expansion).

Bridges the semantic gap when a query uses synonyms, categories, or
cross-lingual terms (ID <-> EN) that don't share exact words or 4-gram stems.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set

BUILTIN_SYNONYM_GROUPS: List[Set[str]] = [
    {"kucing", "cat", "hewan", "peliharaan", "pet", "berbulu", "binatang"},
    {"anjing", "dog", "hewan", "peliharaan", "pet"},
    {"mobil", "car", "kendaraan", "vehicle", "roda", "otomotif"},
    {"sepeda", "bicycle", "bike", "gowes", "kendaraan"},
    {"kopi", "coffee", "minuman", "drink", "kafein", "espresso", "latte"},
    {"teh", "tea", "minuman", "drink"},
    {"makanan", "makan", "kuliner", "food", "masakan"},
    {"buah", "fruit", "melon", "apel", "jeruk", "pisang", "mangga"},
    {"warna", "color", "colour", "merah", "biru", "hijau", "kuning", "hitam", "putih"},
    {"database", "db", "basis", "sql", "mysql", "postgresql", "postgres", "redis", "sqlite", "mongodb"},
    {"backend", "server", "api", "fastapi", "laravel", "django", "express", "node"},
    {"frontend", "dashboard", "ui", "react", "vue", "svelte", "web"},
    {"error", "bug", "masalah", "gagal", "issue", "crash", "kendala", "rusak"},
    {"suka", "favorit", "gemar", "hobi", "like", "prefer", "love", "enjoy"},
    {"pekerjaan", "kerja", "profesi", "karier", "job", "work", "developer", "programmer", "engineer"},
    {"film", "movie", "cinema", "bioskop", "tontonan"},
    {"mancing", "memancing", "fishing", "pancing"},
    {"proyek", "project", "aplikasi", "app", "sistem", "system"},
]


class SemanticBridge:
    """In-memory bidirectional synonym/hypernym lookup for query expansion."""

    def __init__(self, extra_groups: Iterable[Iterable[str]] = ()) -> None:
        self._map: Dict[str, Set[str]] = defaultdict(set)
        for grp in BUILTIN_SYNONYM_GROUPS:
            self.add_group(grp)
        for grp in extra_groups:
            self.add_group(grp)

    def add_group(self, terms: Iterable[str]) -> None:
        clean = {t.lower().strip() for t in terms if t and t.strip()}
        for t in clean:
            self._map[t].update(clean - {t})

    def add_pairs(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Load persisted bidirectional synonym pairs into the in-memory bridge."""
        for a, b in pairs:
            ca, cb = a.lower().strip(), b.lower().strip()
            if ca and cb and ca != cb:
                self._map[ca].add(cb)
                self._map[cb].add(ca)

    def expand(self, tokens: List[str], max_per_token: int = 5) -> List[str]:
        """Return unique synonym/category bridge tokens for the given query tokens."""
        seen: Set[str] = set(tokens)
        expanded: List[str] = []
        for tok in tokens:
            for syn in sorted(self._map.get(tok, ())):
                if syn not in seen:
                    seen.add(syn)
                    expanded.append(syn)
                    if len(expanded) >= max_per_token * max(len(tokens), 1):
                        return expanded
        return expanded
