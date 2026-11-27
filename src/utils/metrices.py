from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
import time

# LLM-backed endpoints take seconds, the default buckets stop at 10 s
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60)

REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests',
                        ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'HTTP Request Latency',
                            ['method', 'endpoint'], buckets=LATENCY_BUCKETS)

# where the time goes inside one answer: retrieval vs generation (vs router, cache, ...)
RAG_STAGE_LATENCY = Histogram('rag_stage_duration_seconds', 'Latency of one RAG pipeline stage',
                            ['stage'], buckets=LATENCY_BUCKETS)
RAG_ANSWERS = Counter('rag_answers_total', 'Answers by origin',
                    ['answer_source', 'route'])


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        duration = time.time() - start_time

        # route template ("/api/v1/rag/index/answer/{project_id}"), not the raw path
        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "unmatched"

        REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint,
                            status=response.status_code).inc()
        return response


def setup_metrics(app: FastAPI):
    """Setup Prometheus metrics middleware and endpoint"""
    app.add_middleware(PrometheusMiddleware)

    @app.get("/TrhBVe_m5gg2002_E5VVqS", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)