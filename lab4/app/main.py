import json
import os
import time
import asyncio

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, NotFoundError
from pydantic import BaseModel
from contextlib import asynccontextmanager

model_ready = False
warm_task = None

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("MODEL", "qwen3:4b-instruct-2507-q4_K_M")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "800"))
TIMEOUT = float(os.getenv("TIMEOUT", "120"))
MAX_INPUT_CHARS = 12_000

client = AsyncOpenAI(base_url=BASE_URL, api_key="local", timeout=TIMEOUT, max_retries=0)

SYSTEM_PROMPT = """Ти — помічник для студентів-початківців, які вивчають Python.
Користувач надсилає traceback і, можливо, код. Відповідай українською мовою, коротко й точно, рівно в такому форматі:

### Що сталося
1–2 речення простими словами.

### Чому
Конкретний рядок і причина, не більше 3 речень.

### Як виправити
Один виправлений фрагмент коду в блоці ```python``` і одне речення пояснення.

Правила:
- Без емодзі, без вступів, без додаткових розділів і порад.
- Не вигадуй змінних, функцій і коду, яких немає у вхідних даних. Якщо коду не надано і виправлення залежить від нього, у розділі «Як виправити» напиши, який саме фрагмент коду потрібно надіслати, замість того щоб вигадувати його.
- Якщо помилка не з Python (наприклад, JavaScript, Java, C#), відповідай лише: «Це помилка не з Python — я пояснюю лише помилки Python.»
- Якщо текст не є помилкою взагалі, відповідай лише: «Це не схоже на помилку Python. Вставте повний traceback.»"""

REQUIRED_SECTIONS = ("### Що сталося", "### Чому", "### Як виправити")
NOT_AN_ERROR = ("не схоже на помилку Python", "помилка не з Python")


class ExplainRequest(BaseModel):
    traceback: str
    code: str = ""


async def warm_up():
    global model_ready
    for _ in range(60):
        try:
            await client.with_options(timeout=300).chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "ok"}], max_tokens=1)
            model_ready = True
            print(f"Модель {MODEL} завантажена в пам'ять", flush=True)
            return
        except APIConnectionError:
            await asyncio.sleep(2)
        except Exception as e:
            print(f"Не вдалося прогріти модель: {e}", flush=True)
            return


@asynccontextmanager
async def lifespan(app):
    global warm_task
    warm_task = asyncio.create_task(warm_up())
    yield
    warm_task.cancel()


app = FastAPI(title="Пояснювач помилок Python", lifespan=lifespan)


def event(kind, **data):
    return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"


def single_event(kind, **data):
    return StreamingResponse(iter([event(kind, **data)]), media_type="application/x-ndjson")


@app.get("/api/health")
async def health():
    global model_ready, warm_task
    try:
        models = await client.with_options(timeout=5).models.list()
    except (APIConnectionError, APITimeoutError):
        model_ready = False
        return {"ok": False, "message": f"Сервер моделі не відповідає ({BASE_URL}). Запустіть Ollama."}
    if MODEL not in [m.id for m in models.data]:
        return {"ok": False, "message": f"Модель не завантажена. Виконайте: ollama pull {MODEL}"}
    if not model_ready:
        if warm_task is None or warm_task.done():
            warm_task = asyncio.create_task(warm_up())
        return {"ok": False, "message": "Модель завантажується в пам'ять (≈1 хв)…"}
    return {"ok": True, "message": f"Модель {MODEL} готова"}


@app.post("/api/explain")
async def explain(req: ExplainRequest):
    tb, code = req.traceback.strip(), req.code.strip()
    if not tb:
        return single_event("error", message="Вставте traceback або текст помилки.")
    if len(tb) + len(code) > MAX_INPUT_CHARS:
        return single_event("error", message=f"Запит задовгий ({len(tb) + len(code)} символів, максимум "
                                             f"{MAX_INPUT_CHARS}). Залиште лише traceback і функцію, де сталася помилка.")

    user_message = f"Traceback:\n```\n{tb}\n```"
    if code:
        user_message += f"\n\nКод:\n```python\n{code}\n```"

    async def generate():
        start = time.perf_counter()
        text, tokens, finish = "", None, None
        try:
            stream = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_message}],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        text += choice.delta.content
                        yield event("token", text=choice.delta.content)
                    if choice.finish_reason:
                        finish = choice.finish_reason
                if chunk.usage:
                    tokens = chunk.usage.completion_tokens
        except APITimeoutError:
            yield event("error", message=f"Модель не відповіла за {TIMEOUT:.0f} с. Спробуйте ще раз або скоротіть запит.")
            return
        except APIConnectionError:
            yield event("error", message="Не вдалося підключитися до сервера моделі. Перевірте, що Ollama запущена.")
            return
        except NotFoundError:
            yield event("error", message=f"Модель не знайдена на сервері. Виконайте: ollama pull {MODEL}")
            return
        except APIStatusError as e:
            yield event("error", message=f"Сервер моделі повернув помилку {e.status_code}: {e.message}")
            return

        if not text.strip():
            yield event("error", message="Модель повернула порожню відповідь. Спробуйте ще раз.")
            return

        warnings = []
        if finish == "length":
            warnings.append(f"Відповідь обрізано на ліміті {MAX_TOKENS} токенів — вона може бути неповною.")
        if not any(p in text for p in NOT_AN_ERROR) and not all(s in text for s in REQUIRED_SECTIONS):
            warnings.append("Відповідь не відповідає очікуваному формату — перевірте її уважно.")
        yield event("done", tokens=tokens, seconds=round(time.perf_counter() - start, 1), warnings=warnings)

    return StreamingResponse(generate(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory="static", html=True), name="static")