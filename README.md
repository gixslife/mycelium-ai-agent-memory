# mycelium-ai-agent-memory

**Bio-inspired, zero-LLM, CPU-native Graph Memory Engine for AI Agents** — modeled after biological *Mycelium Networks* and *Physarum polycephalum* adaptive transport equations.

Instead of paying LLM/embedding API costs on every memory write or missing multi-hop connections in flat vector databases, `mycelium-ai-agent-memory` grows a sparse, phase-resonant associative graph in SQLite (WAL mode) with sub-5ms writes and multi-hop recall.

---

## Why Mycelium Instead of Flat Vector Embeddings?

| Feature | Vector DB (Qdrant / Pinecone) | `mycelium-ai-agent-memory` |
| :--- | :--- | :--- |
| **Write Latency & Cost** | Requires embedding model or LLM extraction | **< 2 ms on CPU** (zero LLM/GPU required) |
| **Multi-Hop Reasoning** | Misses indirect links across separate chats | **Spreading Activation + Multi-Anchor Anastomosis** |
| **Hub & Noise Control** | Flat cosine similarity | **RC Impedance Damping + 8-dim Phase Resonance** |
| **Memory Lifecycle** | Static vectors accumulate forever | **Reinforces on recall + Physarum decay/pruning** |
| **Long Queries (100k+ tokens)** | Truncates or slows down | **O(N) Block-Sparse Attention** |
| **Multi-Tenant Isolation** | Metadata filtering | **Native `user_id` & `agent_id` isolation** |

---

## Core Features

- **Zero-LLM Episodic Writes (`remember`):** Converts raw conversation turns or facts into nodes (words + 4-gram morphological subwords) and weighted directed hyphae (`type=0` sequential grammar, `type=1` associative/subword bridges) in milliseconds on standard CPU.
- **Multi-Hop Spreading Activation (`recall`):** Injects electrical/chemical potential into matched query anchors and propagates energy across high-conductance hyphae (`hops=3`) to surface indirectly connected memories.
- **Multi-Anchor Anastomosis:** Fires simultaneous wavefronts from multiple query concepts (`A`, `B`, `C`, ...) to discover central meeting hubs (`bridge_hub` and `bridge_chain`) that bridge separate conversations.
- **RC Impedance & 8-Dim Phase Resonance:** High-frequency hub words are damped by destination node impedance ($\frac{1}{1 + 0.35 \ln(1 + \text{nutrients})}$), while each hypha carries a 32-byte 8-dimensional phase signature so signals resonate along contextually aligned pathways.
- **O(N) 100k+ Token Sparse Attention:** Handles massive prompts by scanning 128-token blocks in linear time, selecting high-signal blocks, and zeroing out noise before graph activation.
- **AND / OR / NOT Logic Gates:** Evaluates explicit logical constraints (`"Project Atlas not CORS"`) against each candidate memory colony before ranking.
- **Zero-LLM SemanticBridge & Persisted Synonyms (`synonyms.py`):** Expands recall queries using built-in + persisted SQLite synonym/hypernym/cross-lingual groups (`SemanticBridge`) so category queries (e.g., *"hewan peliharaan"*) still recall *"kucing"*.
- **Bi-Temporal Invalidation (`valid_until` / `superseded_by`):** Automatically marks older contradicted/updated facts as `SUPERSEDED` when preferences change—ranking active facts first while preserving full history without amnesia.
- **Physarum Self-Reinforcement & Pruning (`consolidate`):** Recalled memories strengthen their pathways; unused pathways naturally decay and get pruned when conductance falls below threshold.

---

## How the Mycelium Memory Logic Works

```mermaid
flowchart LR
    U["User / AI Agent"] -->|"1. remember(text, user_id)"| W["Tokenizer & 4-gram Subwords"]
    W -->|"Grow type=0/1 hyphae + 8-dim Phase"| DB[("SQLite WAL Graph")]
    U -->|"2. recall(query, user_id)"| ATT["O(N) Block-Sparse Attention"]
    ATT -->|"Seed Potentials"| SA["Phase-Resonant Spreading Activation"]
    SA <-->|"Multi-Hop + RC Impedance"| DB
    SA -->|"2+ Concepts"| ANA["Multi-Anchor Anastomosis Hub"]
    SA -->|"Verify Constraints"| LG["AND / OR / NOT Logic Gates"]
    ANA --> LG
    LG -->|"Top-k Memories + Recency Boost"| OUT["context_prompt -> LLM"]
    OUT -.->|"Reinforce Active Hyphae"| DB
```

### 1. Memory Ingestion (`remember`)
1. **Tokenization & Morphological Subwords:** Extracts word tokens and 4-gram subword markers (`~...`) so inflected or related words share associative bridges.
2. **Hyphal Growth:** Creates or reinforces directed edges (`src_id -> dst_id`) using saturating conductivity growth ($\Delta D = \alpha \cdot \text{flow} \cdot \frac{1}{1 + 0.2 D}$).
3. **Phase Locking:** Computes an 8-dimensional unit phase vector for the memory and blends it into each traversed hypha.
4. **Episodic Grounding:** Stores the raw memory text, `user_id`, `agent_id`, `importance`, and `created_at` timestamp in `contexts`, linked via `node_contexts`.

### 2. Memory Retrieval & Reasoning (`recall`)
1. **O(N) Sparse Attention:** For long queries (> 40 tokens), splits text into 128-token blocks, scores blocks by query-tail overlap + recency + concept density, and extracts top salient anchors.
2. **Multi-Anchor Anastomosis:** When 2+ concepts are present, launches simultaneous forward/backward wavefronts to find the central `bridge_hub` connecting separate memories (e.g., *Project Atlas* $\rightarrow$ *FastAPI* $\rightarrow$ *CORS*).
3. **Spreading Activation:** Propagates node potentials across `hyphae`, modulated by **RC Impedance Damping** and **Phase Resonance**.
4. **Logic Gates & Temporal Ranking:** Scores candidate memories by `activation * logic_gate_multiplier * recency_boost * importance`, filtered strictly by `user_id`.
5. **Biological Reinforcement:** Automatically strengthens the hyphae of the top recalled memories so frequently used knowledge stays sharp.

---

## Project Structure

```text
mycelium-ai-agent-memory/
├── src/mycelium_memory/
│   ├── __init__.py       # Public SDK exports
│   ├── engine.py         # MyceliumMemoryEngine (remember, recall, consolidate)
│   ├── storage.py        # SQLite WAL persistent sparse graph
│   ├── reasoning.py      # Multi-anchor anastomosis & AND/OR/NOT logic gates
│   ├── attention.py      # O(N) 100k-token block-sparse attention
│   ├── phase.py          # 8-dim phase resonance vectors
│   ├── tokenizer.py      # Tokenizer & morphological subword extractor
│   ├── synonyms.py       # SemanticBridge (zero-LLM synonym/hypernym expansion)
│   └── server.py         # REST API & Web Explorer
├── examples/
│   ├── quickstart.py
│   └── agent/
│       └── agent_server.py  # Reference LLM Agent (Recall -> LLM -> <memory>+<synonyms>)
├── tests/
│   └── test_memory_engine.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Integration Guide

### Option 1: Dedicated Container / Separate Server (REST API — Any Language)
Ideal when your native AI agent is written in Node.js, Go, Rust, Swift, or Python and runs in its own service.

#### Run with Docker Compose
```bash
docker compose up -d --build
```

Supported environment variables (`src/mycelium_memory/server.py`):
- `MYCELIUM_HOST` (default `127.0.0.1`, set to `0.0.0.0` in Docker)
- `MYCELIUM_PORT` (default `8765`)
- `MYCELIUM_DB_PATH` (default `./agent_memory.db`, `/data/agent_memory.db` in Docker)

#### Agent Loop Integration
1. **Recall before calling your LLM:**
   ```bash
   curl -X POST http://127.0.0.1:8765/api/memory/recall \
     -H "Content-Type: application/json" \
     -d '{"query": "Why did Project Atlas have an error?", "user_id": "alice", "top_k": 5}'
   ```
   Inject `context_prompt` from the JSON response into your LLM system prompt.

2. **Remember after the conversation turn:**
   ```bash
   curl -X POST http://127.0.0.1:8765/api/memory/remember \
     -H "Content-Type: application/json" \
     -d '{
       "content": "The FastAPI backend encountered a CORS error from the React dashboard.",
       "user_id": "alice",
       "synonyms": ["fastapi", "backend", "server", "api", "cors", "error", "bug"]
     }'
   ```

3. **Additional Endpoints:**
   - `GET /api/memory/list?user_id=alice&limit=50`
   - `POST /api/memory/synonyms` (`{"terms": ["apartemen", "hunian", "residence"]}`)
   - `POST /api/memory/consolidate` (prune weak unused hyphae)
   - `GET /api/stats`
   - Web Explorer UI: `http://127.0.0.1:8765`

---

### Option 2: Python SDK via GitHub (`pip install`)
Ideal when your native AI agent is built in Python and you want zero-latency embedded memory.

1. Add to your agent's `requirements.txt`:
   ```txt
   mycelium-ai-agent-memory @ git+https://github.com/gixslife/mycelium-ai-agent-memory.git
   ```
   *(Or install locally: `pip install -e .`)*

2. Use inside your agent loop:
   ```python
   from mycelium_memory import MyceliumMemoryEngine

   mem = MyceliumMemoryEngine("agent_memory.db")

   # 1. Recall relevant memories before calling your LLM
   recalled = mem.recall(user_message, user_id=user_id, top_k=5)
   system_context = recalled["context_prompt"]

   # 2. Send system_context + user_message to your LLM
   # reply = llm.chat(system_context, user_message)

   # 3. Store new memory (zero LLM cost)
   mem.remember(
       f"User: {user_message} | Agent: {reply}",
       user_id=user_id,
       synonyms=["project", "proyek", "fastapi", "backend"],  # optional
   )
   ```

---

### Option 3: Best Practice — Single-Pass LLM Memory & Synonym Injection

Instead of making a second LLM call just to extract memories (like traditional memory frameworks), have your LLM **answer the user, extract a clean fact, and inject synonyms in ONE single response** (see the full working reference in [`examples/agent/agent_server.py`](examples/agent/agent_server.py)):

1. **Inject `context_prompt` into your System Prompt** and instruct the LLM to append `<memory>...</memory>` + `<synonyms>...</synonyms>`:
   ```text
   You are a helpful AI assistant with long-term Mycelium Graph Memory.
   If memories have conflicting facts, ALWAYS trust the newer timestamp/#ID and treat [SUPERSEDED] entries as historical.

   MEMORY EXTRACTION RULE (any language):
   At the very end of your response, ALWAYS append <memory>...</memory>.
   - If the user stated a new personal fact, preference, project detail, or choice, write ONE concise, self-contained factual sentence inside <memory>...</memory> in the user's language.
   - Whenever <memory> is NOT NONE, also append <synonyms>word1, word2, ...</synonyms> with 4-8 single-word synonyms, category/hypernym words, or cross-lingual equivalents (e.g., <synonyms>kucing, persia, hewan, peliharaan, pet, cat, berbulu</synonyms>).
   - If the message is just a greeting, general question, or recall query with no new user fact, write <memory>NONE</memory>.

   Recalled Memories:
   {context_prompt}
   ```
2. **Parse & strip tags before showing the reply to the user:**
   - Remove `<memory>...</memory>` and `<synonyms>...</synonyms>` from the visible chat response.
   - If `<memory>` is not `NONE`, call `POST /api/memory/remember` (or `mem.remember(content=..., synonyms=...)`).
   - Mycelium stores the clean fact in `contexts` and persists the `<synonyms>` group into SQLite (`synonym_edges`) so future zero-LLM `recall()` queries immediately bridge synonyms & categories across restarts.

---

## Run Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Scientific References

- *Logics in Fungal Mycelium Networks* (`arXiv:2112.07236`) — RC network modeling, hyphal differentiation, spiking thresholds.
- *Propagation of Electrical Signals by Fungi* (`arXiv:2304.10675`) — Memristive & NARX history-dependent signal propagation.
- *The Effect of Architecture During Continual Learning* (`arXiv:2601.19766`) — Jointly adapting topology and weights to mitigate catastrophic forgetting.
