"""Mycelium Reasoning Module: Bi-Directional Anastomosis & Logic Gates (AND/OR/NOT).

1. Bi-Directional Pathfinding: Fires wavefronts from two anchor concepts (A and B)
   and finds where they meet in the middle (anastomosis bridge: A -> ... -> M -> ... -> B).
2. Logic Gate Verifier: Evaluates AND, OR, and NOT constraints in the user query
   against the activated colony and contexts before finalizing the answer.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from .storage import MyceliumStorage

STOP_BRIDGE = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "juga", "sebagai", "oleh", "dalam", "akan", "bisa",
    "dapat", "saya", "aku", "kamu", "anda", "kita", "kami", "mereka", "dia",
    "ia", "tidak", "memiliki", "ada", "menjadi", "seperti", "lebih", "namun",
    "the", "of", "and", "to", "in", "is", "are", "for", "with", "a",
}


class MyceliumReasoner:
    """Bi-directional graph pathfinder and lightweight logic-gate verifier."""

    def __init__(self, storage: MyceliumStorage) -> None:
        self.storage = storage

    def find_bridge(
        self,
        src_id: int,
        src_tok: str,
        dst_id: int,
        dst_tok: str,
        max_depth: int = 3,
    ) -> List[Tuple[int, str]]:
        """Meet-in-the-middle search between src_id and dst_id along strong hyphae."""
        if src_id == dst_id:
            return [(src_id, src_tok)]

        # Forward parents: node_id -> (prev_id, token)
        fwd_parent: Dict[int, Optional[Tuple[int, str]]] = {src_id: None}
        fwd_toks: Dict[int, str] = {src_id: src_tok}
        fwd_frontier: List[int] = [src_id]

        # Backward parents: node_id -> (next_id, token)
        bwd_parent: Dict[int, Optional[Tuple[int, str]]] = {dst_id: None}
        bwd_toks: Dict[int, str] = {dst_id: dst_tok}
        bwd_frontier: List[int] = [dst_id]

        meeting_node: Optional[int] = None

        for _depth in range(max_depth):
            # Expand forward
            next_fwd: List[int] = []
            for nid in fwd_frontier:
                for nxt_id, nxt_tok, _cond in self.storage.get_outgoing(nid, limit=18):
                    if nxt_tok.startswith("~") or nxt_tok in STOP_BRIDGE:
                        continue
                    if nxt_id not in fwd_parent:
                        fwd_parent[nxt_id] = (nid, fwd_toks[nid])
                        fwd_toks[nxt_id] = nxt_tok
                        next_fwd.append(nxt_id)
                    if nxt_id in bwd_parent:
                        meeting_node = nxt_id
                        break
                if meeting_node is not None:
                    break
            if meeting_node is not None:
                break
            fwd_frontier = next_fwd[:24]

            # Expand backward
            next_bwd: List[int] = []
            for nid in bwd_frontier:
                for prev_id, prev_tok, _cond in self.storage.get_incoming(nid, limit=18):
                    if prev_tok.startswith("~") or prev_tok in STOP_BRIDGE:
                        continue
                    if prev_id not in bwd_parent:
                        bwd_parent[prev_id] = (nid, bwd_toks[nid])
                        bwd_toks[prev_id] = prev_tok
                        next_bwd.append(prev_id)
                    if prev_id in fwd_parent:
                        meeting_node = prev_id
                        break
                if meeting_node is not None:
                    break
            if meeting_node is not None:
                break
            bwd_frontier = next_bwd[:24]

            if not fwd_frontier and not bwd_frontier:
                break

        if meeting_node is None:
            return []

        # Reconstruct path src -> ... -> meeting_node -> ... -> dst
        left: List[Tuple[int, str]] = []
        cur: Optional[int] = meeting_node
        while cur is not None:
            left.append((cur, fwd_toks[cur]))
            parent = fwd_parent.get(cur)
            cur = parent[0] if parent is not None else None
        left.reverse()

        right: List[Tuple[int, str]] = []
        nxt_info = bwd_parent.get(meeting_node)
        while nxt_info is not None:
            nxt_id, _ = nxt_info
            right.append((nxt_id, bwd_toks[nxt_id]))
            nxt_info = bwd_parent.get(nxt_id)

        return left + right

    def find_multi_anastomosis(
        self,
        anchors: List[Tuple[int, str]],
        max_depth: int = 2,
    ) -> dict:
        """Launch simultaneous wavefronts from N anchors to find a central Anastomosis Hub.

        Returns {"hub": token, "chains": [[tok, ...], ...], "boost_nodes": [(id, tok), ...]}.
        """
        if len(anchors) < 2:
            return {"hub": "", "chains": [], "boost_nodes": []}

        selected = anchors[:5]
        # For each anchor idx: node_id -> parent_id (None for root)
        parents: List[Dict[int, Optional[int]]] = [{aid: None} for aid, _ in selected]
        tok_map: Dict[int, str] = {aid: atok for aid, atok in selected}
        frontiers: List[List[int]] = [[aid] for aid, _ in selected]
        depths: List[Dict[int, int]] = [{aid: 0} for aid, _ in selected]

        for d in range(1, max_depth + 1):
            for idx in range(len(selected)):
                next_front: List[int] = []
                for nid in frontiers[idx]:
                    # Expand both outgoing and incoming hyphae so signals flow in all directions
                    neighbors = self.storage.get_outgoing(nid, limit=12) + self.storage.get_incoming(nid, limit=8)
                    for nb_id, nb_tok, _cond in neighbors:
                        if nb_tok.startswith("~") or nb_tok in STOP_BRIDGE:
                            continue
                        if nb_id not in parents[idx]:
                            parents[idx][nb_id] = nid
                            depths[idx][nb_id] = d
                            tok_map[nb_id] = nb_tok
                            next_front.append(nb_id)
                frontiers[idx] = next_front[:18]

        # Score candidate hub nodes by how many distinct anchor wavefronts reached them
        anchor_ids = {aid for aid, _ in selected}
        all_reached: Set[int] = set()
        for p in parents:
            all_reached.update(p.keys())

        best_hub: Optional[int] = None
        best_score = (-1, 0)  # (num_anchors_reached, -total_depth)

        for nid in all_reached:
            reached_indices = [i for i, p in enumerate(parents) if nid in p]
            if len(reached_indices) < 2:
                continue
            total_d = sum(depths[i][nid] for i in reached_indices)
            # Slightly prefer non-anchor intermediate hubs when possible
            non_anchor_bonus = 0 if nid in anchor_ids else 1
            cand = (len(reached_indices), non_anchor_bonus, -total_d)
            if cand > best_score:
                best_score = cand
                best_hub = nid

        if best_hub is None:
            return {"hub": "", "chains": [], "boost_nodes": []}

        chains: List[List[str]] = []
        boost_nodes: List[Tuple[int, str]] = []
        seen_boost: Set[int] = set()

        for i, (aid, _atok) in enumerate(selected):
            if best_hub not in parents[i]:
                continue
            path_ids: List[int] = []
            cur: Optional[int] = best_hub
            while cur is not None:
                path_ids.append(cur)
                cur = parents[i].get(cur)
            path_ids.reverse()
            chains.append([tok_map[pid] for pid in path_ids])
            for pid in path_ids:
                if pid not in seen_boost:
                    seen_boost.add(pid)
                    boost_nodes.append((pid, tok_map[pid]))

        return {
            "hub": tok_map.get(best_hub, ""),
            "chains": chains,
            "boost_nodes": boost_nodes,
        }

    def parse_logic_constraints(
        self,
        question: str,
        content_tokens: List[str],
    ) -> dict:
        """Detect AND / OR / NOT intent in the user's question."""
        q_lower = question.lower()
        negated: Set[str] = set()

        # Detect "bukan X", "tanpa X", "kecuali X", "not X"
        for m in re.finditer(r"\b(?:bukan|tanpa|kecuali|not)\s+([a-zA-Z0-9-]+)", q_lower):
            negated.add(m.group(1))

        logic_noise = {"hubungan", "antara", "bukan", "tanpa", "kecuali", "not", "serta"}
        positives = [
            t for t in content_tokens if t not in negated and t not in logic_noise
        ]
        if " atau " in q_lower or " or " in q_lower:
            gate = "OR"
        elif len(positives) >= 2 and (
            " dan " in q_lower
            or " serta " in q_lower
            or " hubungan " in q_lower
            or " antara " in q_lower
            or " and " in q_lower
        ):
            gate = "AND"
        else:
            gate = "OR"

        return {"gate": gate, "positives": positives, "negated": sorted(negated)}

    def verify_context_nodes(
        self,
        context_node_ids: Set[int],
        pos_ids: Dict[str, int],
        neg_ids: Dict[str, int],
        constraints: dict,
    ) -> Tuple[float, str]:
        """Score & verify a candidate colony purely via its node_ids (zero raw text)."""
        negated: List[str] = constraints["negated"]
        positives: List[str] = constraints["positives"]
        gate: str = constraints["gate"]

        for neg in negated:
            nid = neg_ids.get(neg)
            if nid is not None and nid in context_node_ids:
                return 0.15, f"NOT({neg}): DILANGGAR"

        pos_hits = [p for p in positives if pos_ids.get(p) in context_node_ids]
        if gate == "AND" and positives:
            ratio = len(pos_hits) / len(positives)
            if len(pos_hits) == len(positives):
                return 1.6, f"AND({', '.join(positives)}): TERPENUHI"
            return 0.6 + 0.5 * ratio, f"AND({', '.join(pos_hits)}/{len(positives)}): PARSIAL"

        if pos_hits:
            suffix = f" + NOT({', '.join(negated)})" if negated else ""
            return 1.2, f"OR({', '.join(pos_hits)}){suffix}: TERPENUHI"
        return 0.8, "MATCH: INFERENSI"
