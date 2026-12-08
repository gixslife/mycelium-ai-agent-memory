"""REST API & Web Explorer for Mycelium AI Agent Memory (`mycelium-ai-agent-memory`)."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import MyceliumMemoryEngine

HOST = os.environ.get("MYCELIUM_HOST", "127.0.0.1")
PORT = int(os.environ.get("MYCELIUM_PORT", "8765"))
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("MYCELIUM_DB_PATH", str(BASE_DIR / "agent_memory.db")))

HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mycelium AI Agent Memory</title>
  <style>
    :root {
      --bg: #0b0f14; --panel: #121821; --border: #1e293b;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #34d399;
      --accent-dim: rgba(52, 211, 153, 0.14);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #0f2922 0%, var(--bg) 55%);
      color: var(--text); min-height: 100vh; display: flex; flex-direction: column;
    }
    header {
      padding: 14px 24px; border-bottom: 1px solid var(--border);
      background: rgba(18, 24, 33, 0.88); display: flex;
      justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 12px var(--accent); }
    .brand h1 { font-size: 1.05rem; }
    .brand span { font-size: 0.78rem; color: var(--muted); }
    .stats { display: flex; gap: 8px; flex-wrap: wrap; }
    .pill {
      font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
      background: var(--accent-dim); color: var(--accent); border: 1px solid rgba(52,211,153,0.25);
    }
    main {
      flex: 1; display: grid; grid-template-columns: 1fr 380px; gap: 0; min-height: 0;
    }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
    .col { padding: 20px 24px; display: flex; flex-direction: column; gap: 14px; }
    .col-left { border-right: 1px solid var(--border); }
    h2 { font-size: 0.95rem; color: var(--accent); }
    label { font-size: 0.8rem; color: var(--muted); }
    input, textarea {
      width: 100%; background: var(--bg); color: var(--text);
      border: 1px solid var(--border); border-radius: 10px;
      padding: 10px 12px; font-size: 0.92rem; font-family: inherit; outline: none;
    }
    input:focus, textarea:focus { border-color: var(--accent); }
    textarea { min-height: 90px; resize: vertical; }
    .row { display: flex; gap: 10px; align-items: center; }
    button {
      background: var(--accent); color: #052e16; border: none; border-radius: 10px;
      padding: 10px 16px; font-weight: 600; cursor: pointer;
    }
    button.sec {
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
    }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px; font-size: 0.9rem; line-height: 1.5;
    }
    .meta { font-size: 0.78rem; color: var(--muted); margin-top: 8px; }
    code { color: var(--accent); background: rgba(52,211,153,0.08); padding: 1px 5px; border-radius: 4px; }
    .mem-item {
      background: var(--bg); border: 1px solid var(--border);
      border-radius: 8px; padding: 10px 12px; margin-top: 8px; font-size: 0.86rem;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="dot"></div>
      <div>
        <h1>Mycelium AI Agent Memory</h1>
        <span>Zero-LLM • Graph Spreading Activation &amp; Multi-Hop Anastomosis</span>
      </div>
    </div>
    <div class="stats" id="stats">
      <span class="pill">Nodes: ...</span>
      <span class="pill">Hyphae: ...</span>
      <span class="pill">Memories: ...</span>
    </div>
  </header>

  <main>
    <section class="col col-left">
      <h2>Recall Memory (Panggil Ingatan untuk Konteks AI Agent)</h2>
      <div class="row">
        <input id="user-id" type="text" value="alice" style="max-width: 160px;" placeholder="user_id" />
        <input id="recall-query" type="text" placeholder="Ask something (e.g., Why did Project Atlas error?)" />
        <button id="recall-btn" type="button">Recall</button>
      </div>
      <div id="recall-result" class="card">
        Hasil <code>recall()</code> akan menampilkan ingatan paling relevan, <strong>Anastomosis Hub</strong>, dan <code>context_prompt</code> siap pakai untuk LLM/Agent.
      </div>
    </section>

    <section class="col">
      <h2>Remember (Tanam Ingatan Baru)</h2>
      <textarea id="mem-text" placeholder="Example: Project Atlas is built with FastAPI and PostgreSQL."></textarea>
      <div class="row">
        <button id="remember-btn" type="button">Simpan Ingatan</button>
        <button id="consolidate-btn" type="button" class="sec">Consolidate (Prune)</button>
      </div>
      <div id="remember-status" class="meta"></div>

      <h2 style="margin-top: 6px;">Ingatan Tersimpan Terbaru</h2>
      <div id="mem-list" style="overflow-y: auto; max-height: 360px;"></div>
    </section>
  </main>

  <script>
    const statsEl = document.getElementById('stats');
    const userIdEl = document.getElementById('user-id');
    const recallInput = document.getElementById('recall-query');
    const recallResult = document.getElementById('recall-result');
    const memText = document.getElementById('mem-text');
    const memStatus = document.getElementById('remember-status');
    const memList = document.getElementById('mem-list');

    function esc(s) {
      return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    async function refreshStats() {
      const r = await fetch('/api/stats');
      const s = await r.json();
      statsEl.innerHTML = `
        <span class="pill">Nodes: ${s.nodes}</span>
        <span class="pill">Hyphae: ${s.active_hyphae}</span>
        <span class="pill">Memories: ${s.contexts}</span>
      `;
    }

    async function refreshList() {
      const uid = encodeURIComponent(userIdEl.value.trim() || 'default');
      const r = await fetch(`/api/memory/list?user_id=${uid}&limit=20`);
      const data = await r.json();
      memList.innerHTML = (data.memories || []).map(m => `
        <div class="mem-item">
          <div>${esc(m.content)}</div>
          <div class="meta">#${m.id} • user: <code>${esc(m.user_id)}</code></div>
        </div>
      `).join('') || '<div class="meta">Belum ada ingatan untuk user ini.</div>';
    }

    async function doRecall() {
      const q = recallInput.value.trim();
      if (!q) return;
      const r = await fetch('/api/memory/recall', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ query: q, user_id: userIdEl.value.trim() || 'default', top_k: 5 })
      });
      const d = await r.json();
      const mems = (d.memories || []).map(m =>
        `<div class="mem-item"><strong>[Score ${m.score}]</strong> ${esc(m.content)}</div>`
      ).join('') || '<div class="meta">Tidak ada ingatan yang cocok.</div>';
      const chains = (d.bridge_chain && d.bridge_chain.length)
        ? d.bridge_chain.join(' | ') : '-';
      recallResult.innerHTML = `
        <div><strong>Ingatan Terpanggil:</strong>${mems}</div>
        <div class="meta">
          <strong>Waktu:</strong> <code>${d.latency_ms} ms</code> •
          <strong>Logika:</strong> <code>${esc(d.logic_check || '-')}</code><br/>
          <strong>Anastomosis (Hub: ${esc(d.bridge_hub || '-')}):</strong> ${esc(chains)}
        </div>
      `;
    }

    document.getElementById('recall-btn').onclick = doRecall;
    recallInput.addEventListener('keydown', e => { if (e.key === 'Enter') doRecall(); });

    document.getElementById('remember-btn').onclick = async () => {
      const txt = memText.value.trim();
      if (!txt) return;
      const r = await fetch('/api/memory/remember', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ content: txt, user_id: userIdEl.value.trim() || 'default' })
      });
      const d = await r.json();
      memText.value = '';
      memStatus.textContent = `Tersimpan #${d.memory_id} dalam ${d.latency_ms} ms`;
      refreshStats();
      refreshList();
    };

    document.getElementById('consolidate-btn').onclick = async () => {
      const r = await fetch('/api/memory/consolidate', { method: 'POST', body: '{}' });
      const d = await r.json();
      memStatus.textContent = `Consolidate selesai: ${d.pruned_hyphae} hifa lemah dipangkas.`;
      refreshStats();
    };

    userIdEl.addEventListener('change', refreshList);
    refreshStats();
    refreshList();
  </script>
</body>
</html>
"""


class MemoryApp:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.engine = MyceliumMemoryEngine(db_path=DB_PATH)


app = MemoryApp()


class MemoryHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/stats":
            with app.lock:
                st = app.engine.stats()
            self._send_json(st)
        elif parsed.path == "/api/memory/list":
            qs = parse_qs(parsed.query)
            uid = qs.get("user_id", [None])[0]
            limit = int(qs.get("limit", ["50"])[0])
            with app.lock:
                items = app.engine.list_memories(user_id=uid, limit=limit)
            self._send_json({"memories": items})
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        data = json.loads(raw)

        if self.path == "/api/memory/remember":
            raw_syns = data.get("synonyms")
            synonyms = [str(s) for s in raw_syns] if isinstance(raw_syns, list) else None
            with app.lock:
                res = app.engine.remember(
                    content=str(data.get("content", "")),
                    user_id=str(data.get("user_id", "default")),
                    agent_id=str(data.get("agent_id", "default")),
                    importance=float(data.get("importance", 1.0)),
                    source_tag=str(data.get("source_tag", "episodic")),
                    synonyms=synonyms,
                )
            self._send_json(res)
        elif self.path == "/api/memory/synonyms":
            raw_terms = data.get("terms")
            terms = [str(t) for t in raw_terms] if isinstance(raw_terms, list) else []
            with app.lock:
                app.engine.add_synonym_group(terms, persist=True)
            self._send_json({"ok": True, "terms_count": len(terms)})
        elif self.path == "/api/memory/recall":
            with app.lock:
                res = app.engine.recall(
                    query=str(data.get("query", "")),
                    user_id=str(data.get("user_id", "default")),
                    top_k=int(data.get("top_k", 5)),
                    hops=int(data.get("hops", 3)),
                )
            self._send_json(res)
        elif self.path == "/api/memory/consolidate":
            with app.lock:
                res = app.engine.consolidate()
            self._send_json(res)
        else:
            self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), MemoryHandler)
    print(f"Mycelium AI Agent Memory aktif di http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
