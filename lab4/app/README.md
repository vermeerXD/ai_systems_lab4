```bash
docker rm -f ollama 2>/dev/null
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
```

http://localhost:8000