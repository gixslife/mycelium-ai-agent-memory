FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir .

ENV MYCELIUM_HOST=0.0.0.0
ENV MYCELIUM_PORT=8765
ENV MYCELIUM_DB_PATH=/data/agent_memory.db

VOLUME ["/data"]
EXPOSE 8765

CMD ["mycelium-memory-server"]
