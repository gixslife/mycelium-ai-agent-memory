"""8-channel Phase-Locked Resonance Vectors for Context-Gated Hyphae.

Inspired by spiking phase-oscillation in fungal mycelium (arXiv:2112.07236):
each hypha carries a compact 32-byte (8 x float32) phase signature so signals
naturally resonate along contextually aligned pathways without hardcoded rules.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import List, Optional

PHASE_DIM = 8
_STRUCT = struct.Struct("8f")


def token_phase(token: str) -> List[float]:
    """Deterministically project a token into an 8-dim unit phase vector."""
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    raw = [((digest[i] / 127.5) - 1.0) for i in range(PHASE_DIM)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


def sequence_phase(tokens: List[str]) -> List[float]:
    """Compute normalized 8-dim resonance vector for a sequence of tokens."""
    if not tokens:
        return [0.0] * PHASE_DIM
    acc = [0.0] * PHASE_DIM
    for tok in tokens:
        tp = token_phase(tok)
        for i in range(PHASE_DIM):
            acc[i] += tp[i]
    norm = math.sqrt(sum(x * x for x in acc)) or 1.0
    return [x / norm for x in acc]


def pack_phase(vec: List[float]) -> bytes:
    return _STRUCT.pack(*vec)


def unpack_phase(blob: Optional[bytes]) -> Optional[List[float]]:
    if not blob or len(blob) != _STRUCT.size:
        return None
    return list(_STRUCT.unpack(blob))


def blend_phase(old_blob: Optional[bytes], new_vec: List[float], lr: float = 0.35) -> bytes:
    """Exponential moving average update of a hypha's phase signature."""
    old_vec = unpack_phase(old_blob)
    if old_vec is None:
        return pack_phase(new_vec)
    blended = [(1.0 - lr) * old_vec[i] + lr * new_vec[i] for i in range(PHASE_DIM)]
    norm = math.sqrt(sum(x * x for x in blended)) or 1.0
    return pack_phase([x / norm for x in blended])


def resonance_gain(query_vec: List[float], edge_blob: Optional[bytes]) -> float:
    """Return sharp resonant gain in [0.05, 1.0] between query phase and hypha phase."""
    edge_vec = unpack_phase(edge_blob)
    if edge_vec is None:
        return 0.5
    dot = sum(query_vec[i] * edge_vec[i] for i in range(PHASE_DIM))
    # Map [-1, 1] -> [0, 1] and sharpen to suppress off-context hubs
    sim = max(0.0, min(1.0, 0.5 * (dot + 1.0)))
    return max(0.05, sim * sim)
