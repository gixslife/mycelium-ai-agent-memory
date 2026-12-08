"""Persistent, disk-backed Mycelium Graph Storage using SQLite (WAL mode).

Designed to scale from thousands to millions of nodes and tens of millions of
hyphae without loading the entire graph into RAM (unlike JSON).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .phase import blend_phase, pack_phase


class MyceliumStorage:
    """Disk-backed sparse graph storage for large-scale Mycelium Networks."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._outgoing_cache: Dict[Tuple[int, int], List[Tuple[int, str, float]]] = {}
        self._cache_max = 4096
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA temp_store=MEMORY;")
        cur.execute("PRAGMA cache_size=-64000;")  # 64 MB page cache
        cur.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                token TEXT UNIQUE NOT NULL,
                nutrients REAL NOT NULL DEFAULT 1.0,
                is_subword INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_token ON nodes(token);

            CREATE TABLE IF NOT EXISTS hyphae (
                src_id INTEGER NOT NULL,
                dst_id INTEGER NOT NULL,
                conductance REAL NOT NULL DEFAULT 0.2,
                flow_count INTEGER NOT NULL DEFAULT 1,
                hypha_type INTEGER NOT NULL DEFAULT 0,
                phase BLOB,
                PRIMARY KEY (src_id, dst_id)
            );
            CREATE INDEX IF NOT EXISTS idx_hyphae_src ON hyphae(src_id, conductance DESC);
            CREATE INDEX IF NOT EXISTS idx_hyphae_dst ON hyphae(dst_id);

            CREATE TABLE IF NOT EXISTS contexts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                source_tag TEXT NOT NULL DEFAULT '',
                user_id TEXT NOT NULL DEFAULT 'default',
                agent_id TEXT NOT NULL DEFAULT 'default',
                importance REAL NOT NULL DEFAULT 1.0,
                created_at REAL NOT NULL DEFAULT 0.0,
                valid_until REAL DEFAULT NULL,
                superseded_by INTEGER DEFAULT NULL
            );

            CREATE TABLE IF NOT EXISTS node_contexts (
                node_id INTEGER NOT NULL,
                context_id INTEGER NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (node_id, context_id)
            );
            CREATE INDEX IF NOT EXISTS idx_nc_node ON node_contexts(node_id);
            CREATE INDEX IF NOT EXISTS idx_nc_ctx ON node_contexts(context_id);

            CREATE TABLE IF NOT EXISTS synonym_edges (
                term_a TEXT NOT NULL,
                term_b TEXT NOT NULL,
                PRIMARY KEY (term_a, term_b)
            );
            CREATE INDEX IF NOT EXISTS idx_syn_a ON synonym_edges(term_a);
            """
        )
        # Safe migration for existing databases lacking hypha_type
        cols = {r[1] for r in cur.execute("PRAGMA table_info(hyphae)").fetchall()}
        if "hypha_type" not in cols:
            cur.execute("ALTER TABLE hyphae ADD COLUMN hypha_type INTEGER NOT NULL DEFAULT 0")
        if "phase" not in cols:
            cur.execute("ALTER TABLE hyphae ADD COLUMN phase BLOB")
        ctx_cols = {r[1] for r in cur.execute("PRAGMA table_info(contexts)").fetchall()}
        if "user_id" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
        if "agent_id" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'default'")
        if "importance" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN importance REAL NOT NULL DEFAULT 1.0")
        if "created_at" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN created_at REAL NOT NULL DEFAULT 0.0")
        if "valid_until" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN valid_until REAL DEFAULT NULL")
        if "superseded_by" not in ctx_cols:
            cur.execute("ALTER TABLE contexts ADD COLUMN superseded_by INTEGER DEFAULT NULL")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ctx_user ON contexts(user_id, created_at DESC)")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_hyphae_src_type ON hyphae(src_id, hypha_type, conductance DESC)"
        )
        self.conn.commit()

    def get_or_create_nodes(
        self, tokens: Sequence[Tuple[str, int]]
    ) -> Dict[str, int]:
        """Batch upsert nodes (token, is_subword) and return {token: id}."""
        cur = self.conn.cursor()
        for tok, is_sub in tokens:
            cur.execute(
                """
                INSERT INTO nodes(token, nutrients, is_subword)
                VALUES (?, 1.0, ?)
                ON CONFLICT(token) DO UPDATE SET nutrients = nutrients + 1.0
                """,
                (tok, is_sub),
            )
        unique_toks = list({t for t, _ in tokens})
        if not unique_toks:
            return {}
        placeholders = ",".join("?" for _ in unique_toks)
        cur.execute(
            f"SELECT id, token FROM nodes WHERE token IN ({placeholders})",
            unique_toks,
        )
        return {row["token"]: row["id"] for row in cur.fetchall()}

    def get_nodes_by_tokens(self, tokens: Sequence[str]) -> Dict[str, Tuple[int, float]]:
        """Return {token: (id, nutrients)} for existing tokens."""
        if not tokens:
            return {}
        placeholders = ",".join("?" for _ in tokens)
        cur = self.conn.cursor()
        cur.execute(
            f"SELECT id, token, nutrients FROM nodes WHERE token IN ({placeholders})",
            list(tokens),
        )
        return {row["token"]: (row["id"], row["nutrients"]) for row in cur.fetchall()}

    def reinforce_hyphae_batch(
        self,
        edges: Iterable[Tuple[int, int, float]],
        alpha: float,
        phase_vec: Optional[List[float]] = None,
    ) -> None:
        """Batch insert/reinforce hyphae with optional 8-dim phase resonance signature."""
        cur = self.conn.cursor()
        phase_blob = pack_phase(phase_vec) if phase_vec is not None else None
        for item in edges:
            if len(item) == 4:
                src_id, dst_id, flow, htype = item  # type: ignore[misc]
            else:
                src_id, dst_id, flow = item
                htype = 0
            if phase_vec is not None:
                row = cur.execute(
                    "SELECT phase FROM hyphae WHERE src_id = ? AND dst_id = ?",
                    (src_id, dst_id),
                ).fetchone()
                updated_blob = blend_phase(row[0] if row else None, phase_vec)
            else:
                updated_blob = phase_blob
            cur.execute(
                """
                INSERT INTO hyphae(src_id, dst_id, conductance, flow_count, hypha_type, phase)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(src_id, dst_id) DO UPDATE SET
                    flow_count = flow_count + 1,
                    hypha_type = MIN(hyphae.hypha_type, excluded.hypha_type),
                    conductance = conductance + (? * ? / (1.0 + 0.2 * conductance)),
                    phase = COALESCE(excluded.phase, hyphae.phase)
                """,
                (src_id, dst_id, 0.2 + alpha * flow, htype, updated_blob, alpha, flow),
            )
        self._outgoing_cache.clear()

    def add_context(
        self,
        text: str,
        source_tag: str = "",
        user_id: str = "default",
        agent_id: str = "default",
        importance: float = 1.0,
        created_at: Optional[float] = None,
    ) -> int:
        import time as _time

        ts = created_at if created_at is not None else _time.time()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO contexts(text, source_tag, user_id, agent_id, importance, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (text, source_tag, user_id, agent_id, importance, ts),
        )
        return int(cur.lastrowid)

    def link_nodes_context_batch(
        self, links: Iterable[Tuple[int, int, float]]
    ) -> None:
        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT INTO node_contexts(node_id, context_id, weight)
            VALUES (?, ?, ?)
            ON CONFLICT(node_id, context_id) DO UPDATE SET weight = weight + excluded.weight
            """,
            links,
        )

    def get_outgoing(self, src_id: int, limit: int = 32) -> List[Tuple[int, str, float]]:
        """Fetch top-k strongest outgoing hyphae from a node (with hot-cache)."""
        cache_key = (src_id, limit)
        cached = self._outgoing_cache.get(cache_key)
        if cached is not None:
            return cached
        cur = self.conn.cursor()
        cur.execute(
            """
            SELECT h.dst_id, n.token, h.conductance
            FROM hyphae h
            JOIN nodes n ON n.id = h.dst_id
            WHERE h.src_id = ?
            ORDER BY h.conductance DESC
            LIMIT ?
            """,
            (src_id, limit),
        )
        rows = [(r["dst_id"], r["token"], r["conductance"]) for r in cur.fetchall()]
        if len(self._outgoing_cache) >= self._cache_max:
            self._outgoing_cache.clear()
        self._outgoing_cache[cache_key] = rows
        return rows

    def get_outgoing_with_impedance(
        self,
        src_id: int,
        limit: int = 32,
        hypha_type: Optional[int] = None,
    ) -> List[Tuple[int, str, float, float, Optional[bytes]]]:
        """Fetch outgoing hyphae with destination nutrients (RC impedance) and phase BLOB."""
        cur = self.conn.cursor()
        if hypha_type is not None:
            cur.execute(
                """
                SELECT h.dst_id, n.token, h.conductance, n.nutrients, h.phase
                FROM hyphae h
                JOIN nodes n ON n.id = h.dst_id
                WHERE h.src_id = ? AND h.hypha_type = ?
                ORDER BY h.conductance DESC
                LIMIT ?
                """,
                (src_id, hypha_type, limit),
            )
        else:
            cur.execute(
                """
                SELECT h.dst_id, n.token, h.conductance, n.nutrients, h.phase
                FROM hyphae h
                JOIN nodes n ON n.id = h.dst_id
                WHERE h.src_id = ?
                ORDER BY h.conductance DESC
                LIMIT ?
                """,
                (src_id, limit),
            )
        return [
            (r["dst_id"], r["token"], r["conductance"], r["nutrients"], r["phase"])
            for r in cur.fetchall()
        ]

    def get_incoming(self, dst_id: int, limit: int = 24) -> List[Tuple[int, str, float]]:
        """Fetch top-k strongest incoming hyphae into a node (for bi-directional reasoning)."""
        cur = self.conn.cursor()
        cur.execute(
            """
            SELECT h.src_id, n.token, h.conductance
            FROM hyphae h
            JOIN nodes n ON n.id = h.src_id
            WHERE h.dst_id = ?
            ORDER BY h.conductance DESC
            LIMIT ?
            """,
            (dst_id, limit),
        )
        return [(r["src_id"], r["token"], r["conductance"]) for r in cur.fetchall()]

    def get_node_contexts(self, node_ids: Sequence[int]) -> List[Tuple[int, int, float]]:
        if not node_ids:
            return []
        placeholders = ",".join("?" for _ in node_ids)
        cur = self.conn.cursor()
        cur.execute(
            f"""
            SELECT node_id, context_id, weight
            FROM node_contexts
            WHERE node_id IN ({placeholders})
            """,
            list(node_ids),
        )
        return [(r["node_id"], r["context_id"], r["weight"]) for r in cur.fetchall()]

    def get_contexts_by_ids(self, ctx_ids: Sequence[int]) -> Dict[int, Tuple[str, str]]:
        if not ctx_ids:
            return {}
        placeholders = ",".join("?" for _ in ctx_ids)
        cur = self.conn.cursor()
        cur.execute(
            f"SELECT id, text, source_tag FROM contexts WHERE id IN ({placeholders})",
            list(ctx_ids),
        )
        return {r["id"]: (r["text"], r["source_tag"]) for r in cur.fetchall()}

    def get_memories_by_ids(self, ctx_ids: Sequence[int]) -> Dict[int, dict]:
        if not ctx_ids:
            return {}
        placeholders = ",".join("?" for _ in ctx_ids)
        cur = self.conn.cursor()
        cur.execute(
            f"""
            SELECT id, text, source_tag, user_id, agent_id, importance, created_at,
                   valid_until, superseded_by
            FROM contexts WHERE id IN ({placeholders})
            """,
            list(ctx_ids),
        )
        return {
            r["id"]: {
                "id": r["id"],
                "content": r["text"],
                "source_tag": r["source_tag"],
                "user_id": r["user_id"],
                "agent_id": r["agent_id"],
                "importance": r["importance"],
                "created_at": r["created_at"],
                "valid_until": r["valid_until"],
                "superseded_by": r["superseded_by"],
            }
            for r in cur.fetchall()
        }

    def mark_superseded(self, old_id: int, new_id: int, valid_until: float) -> None:
        """Bi-temporal invalidation: mark an older fact as superseded without deleting history."""
        cur = self.conn.cursor()
        cur.execute(
            "UPDATE contexts SET valid_until = ?, superseded_by = ? WHERE id = ? AND valid_until IS NULL",
            (valid_until, new_id, old_id),
        )

    def list_memories(self, user_id: Optional[str] = None, limit: int = 50) -> List[dict]:
        cur = self.conn.cursor()
        if user_id:
            cur.execute(
                """
                SELECT id, text, source_tag, user_id, agent_id, importance, created_at
                FROM contexts WHERE user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, limit),
            )
        else:
            cur.execute(
                """
                SELECT id, text, source_tag, user_id, agent_id, importance, created_at
                FROM contexts ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )
        return [
            {
                "id": r["id"],
                "content": r["text"],
                "source_tag": r["source_tag"],
                "user_id": r["user_id"],
                "agent_id": r["agent_id"],
                "importance": r["importance"],
                "created_at": r["created_at"],
            }
            for r in cur.fetchall()
        ]

    def get_colony_node_ids(self, ctx_ids: Sequence[int]) -> Set[int]:
        """Return all node_ids belonging to the given episodic colony IDs (pure graph)."""
        if not ctx_ids:
            return set()
        placeholders = ",".join("?" for _ in ctx_ids)
        cur = self.conn.cursor()
        cur.execute(
            f"SELECT DISTINCT node_id FROM node_contexts WHERE context_id IN ({placeholders})",
            list(ctx_ids),
        )
        return {int(r[0]) for r in cur.fetchall()}

    def consolidate_and_prune(self, gamma: float, prune_threshold: float) -> int:
        """Sleep/consolidation phase: decay all hyphae and prune dead pathways."""
        cur = self.conn.cursor()
        cur.execute("UPDATE hyphae SET conductance = conductance * ?", (1.0 - gamma,))
        cur.execute("DELETE FROM hyphae WHERE conductance < ?", (prune_threshold,))
        pruned = cur.rowcount
        self.conn.commit()
        self._outgoing_cache.clear()
        return max(pruned, 0)

    def stats(self) -> dict:
        cur = self.conn.cursor()
        n_nodes = cur.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        n_hyphae = cur.execute("SELECT COUNT(*) FROM hyphae").fetchone()[0]
        n_contexts = cur.execute("SELECT COUNT(*) FROM contexts").fetchone()[0]
        avg_c = cur.execute("SELECT COALESCE(AVG(conductance), 0) FROM hyphae").fetchone()[0]
        return {
            "nodes": n_nodes,
            "active_hyphae": n_hyphae,
            "contexts": n_contexts,
            "avg_conductance": round(float(avg_c), 4),
            "db_path": self.db_path,
        }

    def save_synonym_group(self, terms: Iterable[str]) -> int:
        """Persist bidirectional synonym pairs so LLM-injected synonyms survive restarts."""
        clean = sorted({t.lower().strip() for t in terms if t and t.strip()})
        if len(clean) < 2:
            return 0
        pairs = [(a, b) for i, a in enumerate(clean) for b in clean[i + 1 :]]
        cur = self.conn.cursor()
        cur.executemany(
            "INSERT OR IGNORE INTO synonym_edges(term_a, term_b) VALUES (?, ?)",
            pairs,
        )
        return len(pairs)

    def load_synonym_edges(self) -> List[Tuple[str, str]]:
        """Load all persisted synonym pairs from SQLite."""
        cur = self.conn.cursor()
        cur.execute("SELECT term_a, term_b FROM synonym_edges")
        return [(r[0], r[1]) for r in cur.fetchall()]

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
