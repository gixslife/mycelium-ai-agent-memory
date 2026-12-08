"""O(N) Hierarchical Block-Sparse Attention for 100k+ Token Queries."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from .tokenizer import DEFAULT_STOPWORDS, tokenize


class SparseLongContextAttention:
    """Extracts high-signal sparse anchors from up to 100k+ tokens in O(N) time."""

    def __init__(self, block_size: int = 128, top_blocks: int = 6, max_anchors: int = 16) -> None:
        self.block_size = block_size
        self.top_blocks = top_blocks
        self.max_anchors = max_anchors

    def extract_sparse_attention(
        self, text: str
    ) -> Tuple[List[str], Dict[str, float], dict]:
        """Return (top_salient_tokens, sparse_attention_weights, telemetry)."""
        tokens = tokenize(text)
        n_tokens = len(tokens)
        if n_tokens == 0:
            return [], {}, {"total_tokens": 0, "blocks_scanned": 0, "selected_anchors": 0}

        if n_tokens <= 40:
            content = [t for t in tokens if t not in DEFAULT_STOPWORDS] or tokens
            weights: Dict[str, float] = {}
            for idx, tok in enumerate(content):
                recency = 1.0 + 0.3 * ((idx + 1) / len(content))
                weights[tok] = max(weights.get(tok, 0.0), recency)
            ranked = sorted(weights.items(), key=lambda x: x[1], reverse=True)
            selected = [t for t, _ in ranked[: self.max_anchors]]
            return selected, {t: weights[t] for t in selected}, {
                "total_tokens": n_tokens,
                "blocks_scanned": 1,
                "selected_anchors": len(selected),
            }

        tf_all = Counter(t for t in tokens if t not in DEFAULT_STOPWORDS and len(t) >= 3)
        blocks: List[Tuple[int, List[str]]] = [
            (b_idx, tokens[start : start + self.block_size])
            for b_idx, start in enumerate(range(0, n_tokens, self.block_size))
        ]
        n_blocks = len(blocks)
        tail_tokens = set(blocks[-1][1]) - DEFAULT_STOPWORDS

        block_scores: List[Tuple[int, float, List[str]]] = []
        for b_idx, b_toks in blocks:
            b_content = [t for t in b_toks if t not in DEFAULT_STOPWORDS and len(t) >= 3]
            if not b_content:
                continue
            overlap = sum(1.0 for t in set(b_content) if t in tail_tokens)
            recency_pos = (b_idx + 1) / n_blocks
            density = len(set(b_content)) / max(len(b_toks), 1)
            score = (2.5 * overlap) + (1.5 * recency_pos) + density
            if b_idx == n_blocks - 1:
                score += 10.0
            block_scores.append((b_idx, score, b_content))

        block_scores.sort(key=lambda x: x[1], reverse=True)
        chosen_blocks = block_scores[: self.top_blocks]

        tok_scores: Dict[str, float] = defaultdict(float)
        for _b_idx, b_score, b_content in chosen_blocks:
            block_boost = 1.0 + math.log1p(b_score) * 0.25
            for t in b_content:
                tail_mult = 1.8 if t in tail_tokens else 1.0
                tok_scores[t] += (1.0 / math.sqrt(max(tf_all[t], 1))) * block_boost * tail_mult

        if not tok_scores:
            return [], {}, {"total_tokens": n_tokens, "blocks_scanned": n_blocks, "selected_anchors": 0}

        ranked_toks = sorted(tok_scores.items(), key=lambda x: x[1], reverse=True)
        max_w = ranked_toks[0][1]
        sparse_selected = [
            (t, round(w / max_w, 4))
            for t, w in ranked_toks[: self.max_anchors]
            if w >= 0.15 * max_w
        ]
        selected_list = [t for t, _ in sparse_selected]
        return selected_list, dict(sparse_selected), {
            "total_tokens": n_tokens,
            "blocks_scanned": n_blocks,
            "selected_anchors": len(selected_list),
        }
