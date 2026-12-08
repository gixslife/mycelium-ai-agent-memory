"""Mycelium AI Agent Memory Engine (`mycelium-ai-agent-memory`).

Replaces expensive vector embedding + LLM-extraction memory stacks with a
bio-inspired Mycelium Graph:
- Instant zero-LLM memory writes (< 2 ms on CPU)
- Multi-hop Spreading Activation + Anastomosis (connects separate chats)
- Phase-Resonant + RC-Impedance damped retrieval (prevents hub hijack)
- Natural reinforcement on recall & Physarum decay/pruning
- Multi-tenant isolation (`user_id`, `agent_id`) + temporal recency
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .attention import SparseLongContextAttention
from .phase import resonance_gain, sequence_phase
from .reasoning import MyceliumReasoner
from .storage import MyceliumStorage
from .synonyms import SemanticBridge
from .tokenizer import DEFAULT_STOPWORDS, extract_subwords, tokenize

_NEG_CUES = frozenset({
    "tidak", "bukan", "nggak", "gak", "ga", "tak", "tiada",
    "no", "not", "dont", "never", "dislike", "hate", "unlike",
    "berhenti", "stop", "stopped", "quit",
})
_SHIFT_CUES = frozenset({
    "sekarang", "ganti", "pindah", "ubah", "berubah",
    "switched", "changed", "now", "anymore",
})
_GENERIC_VERBS = frozenset({
    "suka", "like", "love", "punya", "have", "has", "adalah",
    "is", "are", "want", "ingin", "mau", "jadi", "akan", "sudah", "telah",
})


class MyceliumMemoryEngine:
    """Persistent, adaptive Mycelium Graph Memory Engine for AI Agents."""

    def __init__(
        self,
        db_path: str | Path = "agent_memory.db",
        alpha: float = 0.35,
        gamma: float = 0.05,
        prune_threshold: float = 0.05,
        window_size: int = 3,
    ) -> None:
        self.storage = MyceliumStorage(db_path)
        self.reasoner = MyceliumReasoner(self.storage)
        self.long_ctx = SparseLongContextAttention(block_size=128, top_blocks=6, max_anchors=16)
        self.synonyms = SemanticBridge()
        self.synonyms.add_pairs(self.storage.load_synonym_edges())
        self.alpha = alpha
        self.gamma = gamma
        self.prune_threshold = prune_threshold
        self.window_size = window_size

    def add_synonym_group(self, terms: List[str], persist: bool = True) -> None:
        """Register a custom synonym/hypernym group for zero-LLM semantic bridging."""
        self.synonyms.add_group(terms)
        if persist:
            self.storage.save_synonym_group(terms)
            self.storage.commit()

    def _invalidate_superseded_memories(
        self,
        mem_id: int,
        tokens: List[str],
        user_id: str,
        now: float,
    ) -> List[int]:
        """Mark older active memories as superseded when a negation/update contradicts them."""
        new_toks = set(tokens)
        has_neg = bool(new_toks & _NEG_CUES)
        has_shift = bool(new_toks & _SHIFT_CUES)
        if not has_neg and not has_shift:
            return []

        excluded = DEFAULT_STOPWORDS | _NEG_CUES | _SHIFT_CUES | _GENERIC_VERBS
        new_subjects = {t for t in new_toks if t not in excluded and len(t) >= 3}
        if not new_subjects:
            return []

        recent = self.storage.list_memories(user_id=user_id, limit=25)
        candidate_ids = [m["id"] for m in recent if m["id"] != mem_id]
        if not candidate_ids:
            return []

        meta_map = self.storage.get_memories_by_ids(candidate_ids)
        new_syn_subjects = set(self.synonyms.expand(list(new_subjects), max_per_token=6))
        new_subs = {s for t in new_subjects if len(t) >= 5 for s in extract_subwords(t, n=4)}

        superseded_ids: List[int] = []
        for cid in candidate_ids:
            old = meta_map.get(cid)
            if not old or old.get("valid_until") is not None:
                continue
            old_toks = set(tokenize(old["content"]))
            old_has_neg = bool(old_toks & _NEG_CUES)
            old_subjects = {t for t in old_toks if t not in excluded and len(t) >= 3}
            if not old_subjects:
                continue

            direct_overlap = bool(new_subjects & old_subjects)
            syn_overlap = bool(new_syn_subjects & old_subjects)
            sub_overlap = False
            if not direct_overlap and not syn_overlap and new_subs:
                old_subs = {s for t in old_subjects if len(t) >= 5 for s in extract_subwords(t, n=4)}
                sub_overlap = len(new_subs & old_subs) >= 2

            if not (direct_overlap or syn_overlap or sub_overlap):
                continue

            if (has_neg != old_has_neg) or (has_shift and (direct_overlap or syn_overlap)):
                self.storage.mark_superseded(cid, mem_id, valid_until=now)
                superseded_ids.append(cid)

        return superseded_ids

    def remember(
        self,
        content: str,
        user_id: str = "default",
        agent_id: str = "default",
        importance: float = 1.0,
        source_tag: str = "episodic",
        synonyms: Optional[List[str]] = None,
    ) -> dict:
        """Store an episodic memory and grow adaptive hyphae in the graph."""
        t0 = time.perf_counter()
        text = content.strip()
        if not text:
            return {"memory_id": None, "latency_ms": 0.0, **self.storage.stats()}

        tokens = tokenize(text)
        if not tokens:
            return {"memory_id": None, "latency_ms": 0.0, **self.storage.stats()}

        mem_id = self.storage.add_context(
            text=text,
            source_tag=source_tag,
            user_id=user_id,
            agent_id=agent_id,
            importance=importance,
        )

        node_specs: List[Tuple[str, int]] = [(t, 0) for t in tokens]
        subword_map: Dict[str, List[str]] = {}
        for t in set(tokens):
            if t not in DEFAULT_STOPWORDS and len(t) >= 5:
                subs = extract_subwords(t, n=4)
                subword_map[t] = subs
                for s in subs:
                    node_specs.append((s, 1))

        id_map = self.storage.get_or_create_nodes(node_specs)

        edges: List[Tuple[int, int, float, int]] = []
        for i, tok in enumerate(tokens):
            src_id = id_map[tok]
            for step in range(1, self.window_size + 1):
                if i + step < len(tokens):
                    dst_id = id_map[tokens[i + step]]
                    htype = 0 if step == 1 else 1
                    edges.append((src_id, dst_id, (1.0 / step) * importance, htype))
            for sub in subword_map.get(tok, []):
                sub_id = id_map[sub]
                edges.append((src_id, sub_id, 0.4, 1))
                edges.append((sub_id, src_id, 0.4, 1))

        p_vec = sequence_phase([t for t in tokens if t not in DEFAULT_STOPWORDS] or tokens)
        self.storage.reinforce_hyphae_batch(edges, alpha=self.alpha, phase_vec=p_vec)

        ctx_links = [
            (id_map[t], mem_id, (1.8 if t not in DEFAULT_STOPWORDS else 0.2) * importance)
            for t in set(tokens)
        ]
        self.storage.link_nodes_context_batch(ctx_links)
        clean_syns = [t.lower().strip() for t in (synonyms or []) if t and t.strip()]
        if len(clean_syns) >= 2:
            self.synonyms.add_group(clean_syns)
            self.storage.save_synonym_group(clean_syns)
        superseded_ids = self._invalidate_superseded_memories(
            mem_id=mem_id,
            tokens=tokens,
            user_id=user_id,
            now=time.time(),
        )
        self.storage.commit()

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "memory_id": mem_id,
            "superseded_ids": superseded_ids,
            "synonyms_added": len(clean_syns) if len(clean_syns) >= 2 else 0,
            "latency_ms": latency_ms,
            **self.storage.stats(),
        }

    def recall(
        self,
        query: str,
        user_id: str = "default",
        top_k: int = 5,
        hops: int = 3,
        recency_weight: float = 0.5,
        reinforce_recalled: bool = True,
    ) -> dict:
        """Recall top-k relevant memories via Spreading Activation & Anastomosis."""
        t0 = time.perf_counter()
        q_tokens = tokenize(query)
        salient_tokens, sparse_weights, ctx_telemetry = self.long_ctx.extract_sparse_attention(query)

        if ctx_telemetry["total_tokens"] > 40 and salient_tokens:
            content_tokens = salient_tokens
        else:
            content_tokens = [t for t in q_tokens if t not in DEFAULT_STOPWORDS] or q_tokens

        existing = self.storage.get_nodes_by_tokens(content_tokens)
        synonym_tokens = [
            t for t in self.synonyms.expand(content_tokens, max_per_token=5) if t not in existing
        ]
        existing_syns = self.storage.get_nodes_by_tokens(synonym_tokens)

        subword_tokens: List[str] = []
        if not existing and not existing_syns:
            for t in content_tokens:
                if len(t) >= 5:
                    subword_tokens.extend(extract_subwords(t, n=4))
        existing_subs = self.storage.get_nodes_by_tokens(subword_tokens)

        if not existing and not existing_syns and len(existing_subs) < 3:
            return {
                "memories": [],
                "context_prompt": "",
                "matched_nodes": [],
                "bridge_hub": "",
                "bridge_chain": [],
                "logic_check": "NO_MATCH",
                "tokens_scanned": ctx_telemetry["total_tokens"],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        constraints = self.reasoner.parse_logic_constraints(query, content_tokens)
        negated_set = set(constraints["negated"])

        potentials: Dict[int, float] = defaultdict(float)
        id_to_token: Dict[int, str] = {}
        for tok, (nid, nutrients) in existing.items():
            if tok in negated_set:
                continue
            attn_w = sparse_weights.get(tok, 1.0)
            potentials[nid] += (1.5 + (1.0 / math.log1p(max(nutrients, 1.0)))) * (0.7 + 0.6 * attn_w)
            id_to_token[nid] = tok
        for tok, (nid, nutrients) in existing_syns.items():
            if tok in negated_set or nid in potentials:
                continue
            potentials[nid] += 0.95 + (0.65 / math.log1p(max(nutrients, 1.0)))
            id_to_token[nid] = tok
        for tok, (nid, nutrients) in existing_subs.items():
            potentials[nid] += 0.6 + (0.5 / math.log1p(max(nutrients, 1.0)))
            id_to_token[nid] = tok

        # Multi-directional Anastomosis Reasoning
        bridge_chain: List[str] = []
        bridge_hub: str = ""
        pos_existing = [(existing[t][0], t) for t in constraints["positives"] if t in existing]
        if len(pos_existing) >= 2:
            multi = self.reasoner.find_multi_anastomosis(pos_existing, max_depth=2)
            if multi["chains"]:
                bridge_hub = multi["hub"]
                bridge_chain = [" → ".join(ch) for ch in multi["chains"]]
                for bid, btok in multi["boost_nodes"]:
                    potentials[bid] += 1.2
                    id_to_token[bid] = btok

        # Phase-Resonant + RC-Impedance Spreading Activation
        query_phase = sequence_phase(content_tokens)
        for _hop in range(hops):
            active_sorted = sorted(potentials.items(), key=lambda x: x[1], reverse=True)[:24]
            deltas: Dict[int, float] = defaultdict(float)
            for src_id, pot in active_sorted:
                if pot < 0.05:
                    continue
                outgoing = self.storage.get_outgoing_with_impedance(src_id, limit=32)
                total_c = sum(c for _, _, c, _, _ in outgoing) or 1.0
                for dst_id, dst_tok, cond, dst_nutr, phase_blob in outgoing:
                    id_to_token[dst_id] = dst_tok
                    rc_damping = 1.0 / (1.0 + 0.35 * math.log1p(max(dst_nutr, 1.0)))
                    res_gain = resonance_gain(query_phase, phase_blob)
                    deltas[dst_id] += (cond / total_c) * pot * 0.70 * rc_damping * res_gain
            for nid, d in deltas.items():
                potentials[nid] += d

        top_nodes = sorted(potentials.items(), key=lambda x: x[1], reverse=True)[:48]
        top_node_ids = [nid for nid, _ in top_nodes]
        node_ctx_links = self.storage.get_node_contexts(top_node_ids)

        ctx_scores: Dict[int, float] = defaultdict(float)
        for nid, cid, weight in node_ctx_links:
            ctx_scores[cid] += potentials[nid] * weight

        if not ctx_scores:
            return {
                "memories": [],
                "context_prompt": "",
                "matched_nodes": list(existing.keys()),
                "bridge_hub": bridge_hub,
                "bridge_chain": bridge_chain,
                "logic_check": "NO_MEMORY",
                "tokens_scanned": ctx_telemetry["total_tokens"],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        ranked = sorted(ctx_scores.items(), key=lambda x: x[1], reverse=True)[:24]
        mem_meta = self.storage.get_memories_by_ids([cid for cid, _ in ranked])

        pos_id_map = {t: existing[t][0] for t in constraints["positives"] if t in existing}
        neg_nodes = self.storage.get_nodes_by_tokens(constraints["negated"])
        neg_id_map = {t: neg_nodes[t][0] for t in constraints["negated"] if t in neg_nodes}

        now = time.time()
        scored_memories: List[Tuple[float, dict, str]] = []
        for cid, base_sc in ranked:
            m = mem_meta.get(cid)
            if not m or not m["content"]:
                continue
            # Multi-tenant user isolation
            if user_id and m["user_id"] != user_id:
                continue

            c_node_ids = self.storage.get_colony_node_ids([cid])
            mult, gate_label = self.reasoner.verify_context_nodes(
                c_node_ids, pos_id_map, neg_id_map, constraints
            )
            age_hours = max((now - (m["created_at"] or now)) / 3600.0, 0.0)
            recency_boost = 1.0 + recency_weight * math.exp(-age_hours / 168.0)  # 7-day half-life
            validity_mult = 0.45 if m.get("valid_until") is not None else 1.0
            final_sc = base_sc * mult * recency_boost * validity_mult * max(m["importance"], 0.1)
            scored_memories.append((final_sc, m, gate_label))

        scored_memories.sort(key=lambda x: x[0], reverse=True)
        # Filter out weak noise when no exact or synonym content word matched
        min_score = 0.5 if (existing or existing_syns) else 8.0
        top_results = [item for item in scored_memories if item[0] >= min_score][:top_k]

        # Biological reinforcement: recalled memories strengthen their pathways
        if reinforce_recalled and top_results:
            re_edges: List[Tuple[int, int, float, int]] = []
            for _sc, m, _lbl in top_results[:2]:
                mtoks = tokenize(m["content"])
                m_map = self.storage.get_nodes_by_tokens(mtoks)
                for i in range(len(mtoks) - 1):
                    if mtoks[i] in m_map and mtoks[i + 1] in m_map:
                        re_edges.append((m_map[mtoks[i]][0], m_map[mtoks[i + 1]][0], 0.25, 0))
            if re_edges:
                self.storage.reinforce_hyphae_batch(re_edges, alpha=0.15)
                self.storage.commit()

        from datetime import datetime

        memories_out = [
            {
                "id": m["id"],
                "content": m["content"],
                "score": round(sc, 3),
                "source_tag": m["source_tag"],
                "importance": m["importance"],
                "created_at": m["created_at"],
                "valid_until": m.get("valid_until"),
                "superseded_by": m.get("superseded_by"),
            }
            for sc, m, _lbl in top_results
        ]
        context_lines = []
        for m in memories_out:
            ts_str = (
                datetime.fromtimestamp(m["created_at"]).strftime("%Y-%m-%d %H:%M")
                if m["created_at"]
                else "unknown"
            )
            if m.get("valid_until"):
                sup_ts = datetime.fromtimestamp(m["valid_until"]).strftime("%Y-%m-%d %H:%M")
                context_lines.append(f"- [#{m['id']} | {ts_str} | SUPERSEDED at {sup_ts}] {m['content']}")
            else:
                context_lines.append(f"- [#{m['id']} | {ts_str}] {m['content']}")
        context_prompt = "\n".join(context_lines)
        logic_check = top_results[0][2] if top_results else "NO_USER_MATCH"

        return {
            "memories": memories_out,
            "context_prompt": context_prompt,
            "matched_nodes": (
                list(existing.keys())
                + [f"~{k}" for k in existing_syns.keys()][:4]
                + list(existing_subs.keys())[:4]
            ),
            "bridge_hub": bridge_hub,
            "bridge_chain": bridge_chain,
            "logic_check": logic_check,
            "tokens_scanned": ctx_telemetry["total_tokens"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def consolidate(self, gamma: Optional[float] = None, prune_threshold: Optional[float] = None) -> dict:
        """Run Physarum sleep/forgetting cycle to prune weak unused hyphae."""
        g = self.gamma if gamma is None else gamma
        pt = self.prune_threshold if prune_threshold is None else prune_threshold
        pruned = self.storage.consolidate_and_prune(g, pt)
        return {"pruned_hyphae": pruned, **self.storage.stats()}

    def list_memories(self, user_id: Optional[str] = None, limit: int = 50) -> List[dict]:
        return self.storage.list_memories(user_id=user_id, limit=limit)

    def stats(self) -> dict:
        return self.storage.stats()

    def close(self) -> None:
        self.storage.close()
