"""Minimalist LLM AI Agent Chatbot integrated with Mycelium AI Agent Memory.

Demonstrates the full agent loop:
  1. Recall relevant memories from Mycelium Memory API (http://127.0.0.1:8765)
  2. Inject recalled `context_prompt` into the LLM system prompt
  3. Call any OpenAI-compatible LLM (OpenAI, OpenRouter, Ollama, etc.)
  4. Remember the new conversation turn back into Mycelium Memory
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from project root .env without external dependencies."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

HOST = os.environ.get("AGENT_HOST", "127.0.0.1")
PORT = int(os.environ.get("AGENT_PORT", "8766"))
MYCELIUM_API_URL = os.environ.get("MYCELIUM_API_URL", "http://127.0.0.1:8765").rstrip("/")
DEFAULT_LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")
DEFAULT_LLM_KEY = (
    os.environ.get("LLM_API_KEY")
    or os.environ.get("OPENROUTER_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
)

# Short-term working memory per user_id (last 6 messages = 3 turns)
SESSION_HISTORY: dict[str, list[dict[str, str]]] = {}
HISTORY_LOCK = threading.Lock()


def _extract_memory_tag(raw_reply: str) -> tuple[str, str, list[str]]:
    """Extract optional <memory>...</memory> and <synonyms>...</synonyms> from LLM reply."""
    syn_match = re.search(r"<synonyms>(.*?)</synonyms>", raw_reply, flags=re.DOTALL | re.IGNORECASE)
    synonyms: list[str] = []
    if syn_match:
        raw_syn = syn_match.group(1).strip()
        if raw_syn.upper() != "NONE":
            synonyms = [s.strip().lower() for s in re.split(r"[,;\n]+", raw_syn) if s.strip()]

    cleaned = re.sub(
        r"\s*<synonyms>.*?</synonyms>\s*", "", raw_reply, flags=re.DOTALL | re.IGNORECASE
    ).strip()

    m = re.search(r"<memory>(.*?)</memory>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return cleaned, "", []
    mem_fact = m.group(1).strip()
    clean_reply = re.sub(
        r"\s*<memory>.*?</memory>\s*", "", cleaned, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    if mem_fact.upper() == "NONE":
        return clean_reply, "", []
    if not clean_reply:
        clean_reply = f"Noted: {mem_fact}"
    return clean_reply, mem_fact, synonyms

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Example AI Agent + Mycelium Memory</title>
  <style>
    :root {
      --bg: #0b0f14; --panel: #121821; --border: #1e293b;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #34d399;
      --user-bg: #1e293b; --bot-bg: #141d29;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); height: 100vh;
      display: flex; flex-direction: column;
    }
    header {
      padding: 12px 22px; border-bottom: 1px solid var(--border);
      background: var(--panel); display: flex; justify-content: space-between;
      align-items: center; gap: 12px; flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
    .brand h1 { font-size: 1rem; font-weight: 600; }
    .brand span { font-size: 0.76rem; color: var(--muted); }
    .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    input, button {
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 11px; font-size: 0.84rem; outline: none;
    }
    input:focus { border-color: var(--accent); }
    button.primary {
      background: var(--accent); color: #052e16; border: none; font-weight: 600; cursor: pointer;
      padding: 9px 18px;
    }
    button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
    #chat-box {
      flex: 1; overflow-y: auto; padding: 20px 24px;
      display: flex; flex-direction: column; gap: 14px; max-width: 920px; width: 100%; margin: 0 auto;
    }
    .msg {
      max-width: 80%; padding: 12px 16px; border-radius: 14px;
      font-size: 0.93rem; line-height: 1.5; white-space: pre-wrap;
    }
    .msg.user { align-self: flex-end; background: var(--user-bg); border-bottom-right-radius: 4px; }
    .msg.bot { align-self: flex-start; background: var(--bot-bg); border: 1px solid var(--border); border-bottom-left-radius: 4px; }
    details.mem-trace {
      margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.07);
      font-size: 0.76rem; color: var(--muted);
    }
    details.mem-trace summary { cursor: pointer; color: var(--accent); }
    .mem-pre { margin-top: 6px; white-space: pre-wrap; color: var(--muted); }
    footer {
      border-top: 1px solid var(--border); background: var(--panel); padding: 12px 20px;
    }
    .input-row {
      max-width: 920px; margin: 0 auto; display: flex; gap: 10px;
    }
    .input-row input { flex: 1; padding: 10px 14px; font-size: 0.93rem; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="dot"></div>
      <div>
        <h1>AI Agent + Mycelium Memory</h1>
        <span>Minimalist LLM Agent Demo (Recall &rarr; LLM &rarr; Remember)</span>
      </div>
    </div>
    <div class="controls">
      <input id="user-id" type="text" value="alice" style="width: 110px;" title="User ID" placeholder="user_id" />
      <input id="llm-model" type="text" value="__DEFAULT_MODEL__" style="width: 185px;" title="LLM Model" placeholder="model" />
      <input id="llm-key" type="password" value="" style="width: 195px;" title="Optional API Key override" placeholder="__KEY_PLACEHOLDER__" />
    </div>
  </header>

  <main id="chat-box">
    <div class="msg bot">Hello! I am an example AI Agent powered by <strong>mycelium-ai-agent-memory</strong>. Tell me facts about your projects or preferences, and ask about them later—even across separate topics!</div>
  </main>

  <footer>
    <form class="input-row" id="chat-form">
      <input id="msg-input" type="text" placeholder="Type a message..." autocomplete="off" required />
      <button class="primary" id="send-btn" type="submit">Send</button>
    </form>
  </footer>

  <script>
    const chatBox = document.getElementById('chat-box');
    const form = document.getElementById('chat-form');
    const input = document.getElementById('msg-input');
    const sendBtn = document.getElementById('send-btn');

    function esc(s) {
      return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function append(role, html) {
      const div = document.createElement('div');
      div.className = `msg ${role}`;
      div.innerHTML = html;
      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
    }

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text) return;
      append('user', esc(text));
      input.value = '';
      sendBtn.disabled = true;

      try {
        const res = await fetch('/api/agent/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            message: text,
            user_id: document.getElementById('user-id').value.trim() || 'alice',
            model: document.getElementById('llm-model').value.trim(),
            api_key: document.getElementById('llm-key').value.trim(),
          })
        });
        const d = await res.json();
        const memCount = (d.recalled_memories || []).length;
        const hub = d.bridge_hub ? ` | Hub: ${esc(d.bridge_hub)}` : '';
        const remId = d.remembered_id ? `#${d.remembered_id}` : '';
        const trace = `
          <details class="mem-trace" open>
            <summary>Mycelium Trace &bull; Recalled: ${memCount} (${d.recall_ms} ms)${hub} &bull; Remembered: ${remId} (${d.remember_ms} ms) &bull; ${esc(d.llm_mode)}</summary>
            <div class="mem-pre"><strong>[RECALL]</strong>\n${esc(d.context_prompt || '(No prior memories recalled)')}\n\n<strong>[REMEMBER ${remId}]</strong>\n${esc(d.remembered_content || '')}</div>
          </details>
        `;
        append('bot', `${esc(d.reply)}${trace}`);
      } catch (err) {
        append('bot', `Error: ${esc(err.message)}`);
      } finally {
        sendBtn.disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>
"""


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 25) -> dict:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llm(
    user_message: str,
    context_prompt: str,
    history: list[dict[str, str]],
    api_key: str,
    model: str,
) -> tuple[str, str, list[str], str]:
    """Call OpenAI-compatible LLM and return (clean_reply, extracted_memory, synonyms, mode)."""
    key = api_key or DEFAULT_LLM_KEY
    if not key:
        mem_fact = "" if user_message.strip().endswith("?") else user_message.strip()
        if context_prompt:
            return (
                "Based on what I recall from Mycelium Memory:\n"
                f"{context_prompt}\n\n"
                "(Set an API key in .env or the top bar for full LLM generation.)",
                mem_fact,
                [],
                "local-memory-fallback",
            )
        return (
            "Got it! I have stored that in Mycelium Memory. "
            "(Set an API key in .env or the top bar for full LLM generation.)",
            mem_fact,
            [],
            "local-memory-fallback",
        )

    sys_prompt = (
        "You are a helpful, concise AI assistant with long-term Mycelium Graph Memory.\n"
        "Use the recalled memories below and recent conversation history to answer accurately.\n"
        "If memories have conflicting preferences or facts, ALWAYS trust the newer timestamp/#ID.\n\n"
        "MEMORY EXTRACTION RULE (works in any language):\n"
        "At the very end of your response, ALWAYS append <memory>...</memory>.\n"
        "- If the user stated a new personal fact, preference, project detail, or choice (e.g., choosing option 2 from earlier options), "
        "write ONE concise, self-contained factual sentence inside <memory>...</memory> in the user's language.\n"
        "- Whenever <memory> is NOT NONE, also append <synonyms>word1, word2, ...</synonyms> with 4-8 single-word synonyms, "
        "category/hypernym words, or cross-lingual equivalents (ID/EN) for the key subject(s) in <memory> "
        "(e.g., <synonyms>kucing, persia, hewan, peliharaan, pet, cat, berbulu</synonyms>).\n"
        "- If the message is just a greeting, general knowledge question, or recall query with no new user fact, write <memory>NONE</memory>.\n\n"
        f"Recalled Memories:\n{context_prompt or '(none yet)'}"
    )
    messages = [{"role": "system", "content": sys_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": model or DEFAULT_LLM_MODEL,
        "messages": messages,
        "temperature": 0.4,
    }
    data = _post_json(
        f"{DEFAULT_LLM_BASE_URL}/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {key}"},
        timeout=30,
    )
    raw_reply = data["choices"][0]["message"]["content"].strip()
    clean_reply, mem_fact, mem_synonyms = _extract_memory_tag(raw_reply)
    return clean_reply, mem_fact, mem_synonyms, f"llm:{model or DEFAULT_LLM_MODEL}"


class AgentHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            key_hint = "Loaded from .env (override optional)" if DEFAULT_LLM_KEY else "API Key (optional)"
            page = (
                HTML_PAGE.replace("__DEFAULT_MODEL__", DEFAULT_LLM_MODEL)
                .replace("__KEY_PLACEHOLDER__", key_hint)
                .encode("utf-8")
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/api/agent/chat":
            self._send_json({"error": "Not found"}, status=404)
            return

        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length).decode("utf-8") if length else "{}")
        user_msg = str(data.get("message", "")).strip()
        user_id = str(data.get("user_id", "alice")).strip() or "alice"
        model = str(data.get("model", "")).strip() or DEFAULT_LLM_MODEL
        api_key = str(data.get("api_key", "")).strip()

        # 1. Recall from Mycelium AI Agent Memory
        t0 = time.perf_counter()
        recall_res = _post_json(
            f"{MYCELIUM_API_URL}/api/memory/recall",
            {"query": user_msg, "user_id": user_id, "top_k": 5},
        )
        recall_ms = round((time.perf_counter() - t0) * 1000, 2)
        context_prompt = recall_res.get("context_prompt", "")

        # 2. Generate reply + extract language-agnostic memory fact in 1 LLM call
        with HISTORY_LOCK:
            recent_history = list(SESSION_HISTORY.get(user_id, []))
        reply, mem_fact, mem_synonyms, llm_mode = call_llm(
            user_msg, context_prompt, history=recent_history, api_key=api_key, model=model
        )
        with HISTORY_LOCK:
            hist = SESSION_HISTORY.setdefault(user_id, [])
            hist.append({"role": "user", "content": user_msg})
            hist.append({"role": "assistant", "content": reply})
            if len(hist) > 6:
                SESSION_HISTORY[user_id] = hist[-6:]

        # 3. Remember only if a new fact/preference/decision was extracted
        if mem_fact:
            t1 = time.perf_counter()
            remember_res = _post_json(
                f"{MYCELIUM_API_URL}/api/memory/remember",
                {
                    "content": mem_fact,
                    "user_id": user_id,
                    "source_tag": "agent_fact",
                    "synonyms": mem_synonyms,
                },
            )
            remember_ms = round((time.perf_counter() - t1) * 1000, 2)
            rem_id = remember_res.get("memory_id")
            rem_content = mem_fact
        else:
            remember_ms = 0.0
            rem_id = None
            rem_content = "(No new personal fact to store)"

        self._send_json(
            {
                "reply": reply,
                "llm_mode": llm_mode,
                "recall_ms": recall_ms,
                "recalled_memories": recall_res.get("memories", []),
                "context_prompt": context_prompt,
                "bridge_hub": recall_res.get("bridge_hub", ""),
                "remembered_id": rem_id,
                "remembered_content": rem_content,
                "remembered_synonyms": mem_synonyms,
                "remember_ms": remember_ms,
            }
        )

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AgentHandler)
    print(f"Example AI Agent Chatbot aktif di http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
