# Example AI Agent Chatbot + Mycelium Memory

A minimalist, zero-dependency chatbot demonstrating how to connect an OpenAI-compatible LLM agent to `mycelium-ai-agent-memory` via REST API.

## Run

1. Make sure the Mycelium Memory server is running on port `8765`:
   ```bash
   PYTHONPATH=src python3 -m mycelium_memory.server
   ```
2. Start the example agent chatbot on port `8766`:
   ```bash
   export LLM_API_KEY="your-openrouter-or-openai-key"   # optional (works in local fallback mode without a key)
   python3 examples/agent/agent_server.py
   ```
3. Open `http://127.0.0.1:8766` in your browser.
