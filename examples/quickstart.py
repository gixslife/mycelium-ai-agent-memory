"""Quickstart example for mycelium-ai-agent-memory."""

from mycelium_memory import MyceliumMemoryEngine


def main() -> None:
    mem = MyceliumMemoryEngine("example_memory.db")

    mem.remember("Project Atlas uses FastAPI and PostgreSQL.", user_id="alice")
    mem.remember("FastAPI backend hit a CORS error on the React dashboard.", user_id="alice")

    res = mem.recall("Why did Project Atlas have an error?", user_id="alice", top_k=3)
    print("Recalled Context:\n" + res["context_prompt"])
    print("Anastomosis Hub:", res["bridge_hub"])
    print("Bridge Chain:", res["bridge_chain"])
    print("Latency:", res["latency_ms"], "ms")

    mem.close()


if __name__ == "__main__":
    main()
