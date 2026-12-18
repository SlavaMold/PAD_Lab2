import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.common.logging import get_logger, request_id_context

logger = get_logger("gateway")
ROUTES = {"auth": "identity", "users": "identity", "recipes": "recipes", "imports": "recipes",
          "collections": "collections", "plans": "planning", "shopping-lists": "shopping", "assistant": "assistant"}
PORTS = {"identity": 8101, "recipes": 8102, "collections": 8103, "planning": 8104, "shopping": 8105, "assistant": 8106}


def create_app(transport=None):
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=10, trust_env=False, transport=transport,
                                     limits=httpx.Limits(max_keepalive_connections=int(os.environ.get("UPSTREAM_KEEPALIVE", "20")))) as client:
            app.state.client = client
            yield

    app = FastAPI(title="Cooking Gateway", lifespan=lifespan)
    buckets = defaultdict(deque)

    @app.get("/health")
    def health():
        return {"service": "gateway", "status": "alive"}

    @app.get("/ready")
    async def ready():
        checks = {}
        for name in PORTS:
            try:
                response = await app.state.client.get(service_url(name) + "/ready")
                checks[name] = response.status_code == 200
            except httpx.HTTPError:
                checks[name] = False
        return JSONResponse({"services": checks}, status_code=200 if all(checks.values()) else 503)

    @app.get("/api-docs")
    def docs():
        return {name: f"/service-docs/{name}/docs" for name in PORTS}

    def service_url(name):
        return os.environ.get(f"{name.upper()}_URL", f"http://127.0.0.1:{PORTS[name]}")

    @app.api_route("/service-docs/{name}/{path:path}", methods=["GET"])
    async def service_docs(name: str, path: str):
        if name not in PORTS or path not in {"docs", "openapi.json"}:
            return JSONResponse({"error": "Не найдено"}, status_code=404)
        response = await app.state.client.get(service_url(name) + "/" + path)
        if path == "docs":
            html = response.text.replace("url: '/openapi.json'", f"url: '/service-docs/{name}/openapi.json'")
            return Response(html, media_type="text/html")
        schema = response.json()
        schema["servers"] = [{"url": "/api"}]
        # Internal endpoints are never reachable through the gateway.
        schema["paths"] = {p: v for p, v in schema["paths"].items() if not p.startswith("/internal/")}
        return JSONResponse(schema)

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request):
        rid = request.headers.get("x-request-id", "")
        rid = rid if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", rid) else uuid4().hex
        token = request_id_context.set(rid)
        started = time.perf_counter()
        try:
            prefix = path.split("/", 1)[0]
            if prefix not in ROUTES or ".." in path.split("/"):
                return JSONResponse({"error": "Маршрут не найден", "request_id": rid}, status_code=404)
            if request.method not in {"GET", "HEAD"}:
                origin = request.headers.get("origin")
                if origin and origin != str(request.base_url).rstrip("/"):
                    return JSONResponse({"error": "Недопустимый источник запроса"}, status_code=403)
            address = request.client.host if request.client else "unknown"
            key = (address, "login" if prefix == "auth" else "api")
            now = time.monotonic()
            for oldkey in list(buckets):
                while buckets[oldkey] and buckets[oldkey][0] < now - 60:
                    buckets[oldkey].popleft()
                if not buckets[oldkey]:
                    del buckets[oldkey]
            bucket = buckets[key]
            if len(bucket) >= (15 if prefix == "auth" else 300):
                return JSONResponse({"error": "Слишком много запросов", "request_id": rid}, status_code=429,
                                    headers={"Retry-After": "60"})
            bucket.append(now)
            body = await request.body()
            if len(body) > 2_000_000:
                return JSONResponse({"error": "Слишком большой запрос"}, status_code=413)
            headers = {"x-request-id": rid}
            for header in ("authorization", "content-type"):
                if header in request.headers:
                    headers[header] = request.headers[header]
            # Never forward client X-Service-Key or arbitrary proxy headers.
            response = await app.state.client.request(request.method, service_url(ROUTES[prefix]) + "/" + path,
                                                      params=request.query_params.multi_items(), headers=headers, content=body)
            return Response(response.content, status_code=response.status_code,
                            headers={"X-Request-ID": rid, "Content-Type": response.headers.get("content-type", "application/json"),
                                     "X-Service-Instance": response.headers.get("x-service-instance", "unknown"),
                                     **({"WWW-Authenticate": response.headers["www-authenticate"]} if "www-authenticate" in response.headers else {})})
        except httpx.TimeoutException:
            return JSONResponse({"error": "Сервис не ответил вовремя", "request_id": rid}, status_code=504)
        except httpx.HTTPError:
            return JSONResponse({"error": "Сервис временно недоступен", "request_id": rid}, status_code=503)
        finally:
            polling = request.method == "GET" and (path.startswith(("assistant/queries/", "imports/")) or path == "assistant/status")
            if not polling:
                logger.info("%s | %s | %.3f с", request.method, ROUTES.get(path.split("/", 1)[0], "unknown"), time.perf_counter() - started)
            request_id_context.reset(token)

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    return app


app = create_app()
