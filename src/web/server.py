"""Небольшой HTTP-сервер только на loopback; без истории на диске и внешних CDN."""
import argparse
import errno
import json
import re
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.logging import get_logger, log_error
from src.web.engine import WebError, load_config
from src.web.service import ApiError, ChatService

logger = get_logger("web")
STATIC = Path(__file__).parent / "static"
SESSION_ROUTE = re.compile(r"/api/session/([a-f0-9]{32})(?:/(ask|close))?$")


class LocalHTTPServer(ThreadingHTTPServer):
    # На Windows SO_REUSEADDR позволяет двум UI занять один порт, и браузер
    # продолжает получать ответы старого процесса с прежними настройками .env.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RecipeRAG"

        def log_message(self, *args):
            pass  # Один компактный лог на запрос RAG вместо каждого poll/assets.

        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def body(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError()
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError()
                return data
            except (ValueError, UnicodeError):
                raise ApiError(400, "Неверный формат запроса")

        def dispatch(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host", "") not in hosts:
                raise ApiError(421, "Используйте локальный адрес сервера")
            origin = self.headers.get("Origin")
            if origin and origin not in {"http://" + host for host in hosts}:
                raise ApiError(403, "Запрос с другого сайта запрещён")
            path = urlsplit(self.path).path
            route = SESSION_ROUTE.fullmatch(path)
            if self.command == "GET":
                assets = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                          "/style.css": ("style.css", "text/css; charset=utf-8"),
                          "/favicon.svg": ("favicon.svg", "image/svg+xml")}
                if path in assets:
                    name, mime = assets[path]
                    return self.reply(200, (STATIC / name).read_bytes(), mime)
                if path == "/api/status":
                    return self.reply(200, service.status())
                if route and route[2] is None:
                    return self.reply(200, service.poll(route[1]))
            if self.command == "POST":
                if path == "/api/session":
                    self.body()
                    return self.reply(201, service.create_session())
                if route:
                    if route[2] == "ask":
                        return self.reply(202, service.submit(route[1], self.body().get("query")))
                    if route[2] == "close":
                        service.delete(route[1])
                        return self.reply(200, {"closed": True})
            raise ApiError(404, "Страница не найдена")

        def handle_request(self):
            self.connection.settimeout(10)
            try:
                self.dispatch()
            except ApiError as error:
                self.reply(error.status, {"error": error.message})
            except Exception as error:
                log_error(logger, "HTTP | ошибок: 1", error)
                self.reply(500, {"error": "Ошибка сервера; подробности в logs/pipeline.log"})

        do_GET = handle_request
        do_POST = handle_request

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальный кулинарный веб-чат + Langfuse")
    parser.add_argument("--config", default="config/web.yaml")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-start-services", action="store_true", help="Qdrant и Ollama уже запущены вручную")
    args = parser.parse_args(argv)
    service = None
    try:
        config = load_config(args.config, port=args.port, start_services=False if args.no_start_services else None)
        service = ChatService(config)
        try:
            server = LocalHTTPServer(("127.0.0.1", config["port"]), make_handler(service))
        except OSError as error:
            if error.errno == errno.EADDRINUSE or getattr(error, "winerror", None) in {10048, 10013}:
                raise WebError(f"порт {config['port']} занят; остановите старый UI или укажите другой --port") from error
            raise
        with server:
            server.daemon_threads = True
            service.start()
            logger.info("Откройте http://127.0.0.1:%d | остановка: Ctrl+C", config["port"])
            try:
                server.serve_forever(poll_interval=0.3)
            except KeyboardInterrupt:
                logger.info("Остановка UI | временные сессии очищены")
        return int(service.state == "error")
    except Exception as error:
        log_error(logger, "Запуск UI | ошибок: 1", error)
        return 1
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    raise SystemExit(main())
