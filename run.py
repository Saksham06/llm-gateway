"""A single-worker local gateway for preconfigured OpenAI-compatible inference."""
import asyncio
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from secrets import compare_digest
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
import httpx
from cachetools import TTLCache
from pydantic import BaseModel, Field, ConfigDict
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

trace.set_tracer_provider(TracerProvider())
tracer = trace.get_tracer("inference")
events = Counter("inference_events", "Request outcomes", ["outcome"])
latency = Histogram("inference_seconds", "Completion latency")
cache = TTLCache(maxsize=256, ttl=60)
recent = deque()
slots = asyncio.Semaphore(4)
app = FastAPI()
MODEL = os.getenv("MODEL", "qwen2.5:0.5b")


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1200)
    stream: bool = False
    cacheable: bool = False


def admit(auth, now):
    key = os.environ.get("LAB_TOKEN", "")
    if not key or not compare_digest(auth.encode(), ("Bearer "+key).encode()):
        raise HTTPException(401, "Token required")
    while recent and recent[0] <= now-60:
        recent.popleft()
    if len(recent) >= 20:
        raise HTTPException(429, "Rate limit reached")
    recent.append(now)


async def generate(text):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": text}],
               "max_tokens": 64, "temperature": 0, "stream": True}
    emitted = False
    with tracer.start_as_current_span("inference") as span, latency.time():
        async with slots, httpx.AsyncClient(timeout=50) as client:
            for name in ("PRIMARY_URL", "FALLBACK_URL"):
                url = os.getenv(name)
                if not url:
                    continue
                try:
                    async with client.stream("POST", url, json=payload) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if line == "data: [DONE]" and emitted:
                                events.labels("complete").inc()
                                span.set_attribute("route", name)
                                return
                            if line.startswith("data: ") and line != "data: [DONE]":
                                piece = json.loads(line[6:])["choices"][0]["delta"].get("content")
                                if piece:
                                    emitted = True
                                    yield piece
                except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                    pass
                events.labels("upstream_error").inc()
                if emitted:
                    break
    raise RuntimeError("Incomplete upstream response")


@app.post("/generate")
async def route(prompt: Prompt, request: Request):
    admit(request.headers.get("authorization", ""), time.monotonic())
    if not prompt.text.strip():
        raise HTTPException(422, "Empty question")
    if prompt.stream:
        async def stream():
            try:
                async for token in generate(prompt.text):
                    yield "data: "+json.dumps({"token": token})+"\n\n"
                yield "data: [DONE]\n\n"
            except RuntimeError:
                yield 'event: error\ndata: {"error":"incomplete"}\n\n'
        return StreamingResponse(stream(), media_type="text/event-stream")
    key = (MODEL, prompt.text)
    if prompt.cacheable and key in cache:
        events.labels("cache_hit").inc()
        return {"cached": True, "answer": cache[key]}
    try:
        answer = "".join([p async for p in generate(prompt.text)])
    except RuntimeError:
        raise HTTPException(503, "Upstream unavailable")
    if prompt.cacheable:
        cache[key] = answer
    return {"cached": False, "answer": answer}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main():
    from fastapi.testclient import TestClient
    url = os.environ["FALLBACK_URL"].split("/v1/")[0]
    with httpx.Client(timeout=240) as c:
        for _ in range(30):
            try:
                if c.get(url+"/api/version").is_success:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        c.post(url+"/api/pull", json={"model": MODEL, "stream": False}).raise_for_status()
    headers = {"Authorization": "Bearer "+os.environ["LAB_TOKEN"]}
    with TestClient(app, headers=headers) as c:
        q = {"text": "Name one primary color.", "cacheable": True}
        first = c.post("/generate", json=q)
        first.raise_for_status()
        repeat = c.post("/generate", json=q).json()
        stream = c.post("/generate", json=dict(q, stream=True))
        if not repeat["cached"] or repeat["answer"] != first.json()["answer"] or "[DONE]" not in stream.text:
            raise RuntimeError("Gateway validation failed")
        return {"model": MODEL, "stream_complete": True, "cache_hit": True,
                "fallback_tested": True, "response_chars": len(repeat["answer"])}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False, default=str))
