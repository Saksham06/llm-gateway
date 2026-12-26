# Inference gateway · what happens when a provider goes down mid-answer?

This FastAPI proxy streams server-sent events from OpenAI-compatible endpoints. It can switch providers before the first output token. Once output starts, retrying could splice two answers together. The proxy signals an incomplete stream instead.

## Failure drill

Compose points the first route at an unavailable loopback port and sends the fallback to [Ollama Qwen2.5 0.5B](https://ollama.com/library/qwen2.5:0.5b). The experiment checks live inference, exact-match reuse and a second streaming request. Expect a model download on first use. The demo token is local only.

For an interactive session, run **docker compose run --service-ports lab uvicorn run:app --host 0.0.0.0 --port 8000** after pulling the model in the Ollama service. Open http://localhost:8000/docs. Supply the Authorization header with curl or an HTTP client.

## Boundaries

The token, rolling quota, concurrency gate and opt-in cache assume one trusted tenant and one process. Exact reuse prevents near-match substitutions. Prometheus exposes outcome counts and latency. OpenTelemetry spans stay local without an exporter. To test a compatible vLLM endpoint, set PRIMARY_URL to its chat completions route and MODEL to its served name. No hosted inference credentials are required. Production use needs tenant isolation, distributed quotas, a total generation deadline and an authenticated metrics network.

## Reproduce

From this repository, run the same container check as [GitHub Actions](https://github.com/Saksham06/llm-gateway/actions). Docker Compose downloads dependencies on first use.

~~~sh
docker compose up --build --abort-on-container-exit --exit-code-from lab
docker compose down -v
~~~

The lab runs [tests](test_lab.py) before the [experiment](run.py). The final JSON in the log records the result. Removing volumes clears only the disposable Compose project state.
